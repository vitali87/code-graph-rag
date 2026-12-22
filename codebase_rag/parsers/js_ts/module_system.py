from __future__ import annotations

import textwrap
from abc import abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger
from tree_sitter import Language, QueryCursor

from ... import constants as cs
from ... import logs as ls
from ...types_defs import ASTNode
from ..utils import (
    function_span_key,
    get_cached_query,
    ingest_exported_function,
    safe_decode_text,
    safe_decode_with_fallback,
    sorted_captures,
)
from .utils import get_js_ts_language_obj

if TYPE_CHECKING:
    from ...services import IngestorProtocol
    from ...types_defs import (
        FunctionLocation,
        FunctionLocations,
        FunctionRegistryTrieProtocol,
        LanguageQueries,
        SimpleNameLookup,
    )
    from ..import_processor import ImportProcessor


def _es6_declaration_name(export_function: ASTNode | None) -> str | None:
    # `export function f() {}` captures the declaration itself; its name is
    # its own `name` field.
    if not export_function:
        return None
    name_node = export_function.child_by_field_name(cs.FIELD_NAME)
    if not name_node or not name_node.text:
        return None
    return safe_decode_text(name_node)


def _direct_export_entry(export_function: ASTNode) -> tuple[ASTNode, bool] | None:
    # A function is the export itself; a call exports what an invoked
    # function or arrow returns, and runs it at load.
    if export_function.type != cs.TS_CALL_EXPRESSION:
        return export_function, False
    callee: ASTNode | None = export_function.child_by_field_name(cs.FIELD_FUNCTION)
    while callee is not None and callee.type == cs.TS_PARENTHESIZED_EXPRESSION:
        callee = callee.named_children[0] if callee.named_children else None
    if callee is None or callee.type not in (
        cs.TS_FUNCTION_EXPRESSION,
        cs.TS_ARROW_FUNCTION,
    ):
        # Any other call expression is not a function export.
        return None
    return callee, True


def _default_alias_spec(statement: ASTNode) -> ASTNode | None:
    # The `pad as default` specifier of an `export { ... }` clause, if any.
    for clause in statement.named_children:
        if clause.type != cs.TS_EXPORT_CLAUSE:
            continue
        for spec in clause.named_children:
            alias = safe_decode_text(spec.child_by_field_name(cs.FIELD_ALIAS))
            if alias == cs.TS_EXPORT_DEFAULT:
                return spec
    return None


_LEADING_VALUE_WRAPPERS = cs.TS_CAST_WRAPPER_TYPES | {cs.TS_PARENTHESIZED_EXPRESSION}


def _exported_value(node: ASTNode) -> ASTNode:
    # `export default (() => 1)`, `... as Fn`, `... satisfies Fn`, `<Fn>...`
    # and `f!` export the value they wrap, but only the inner node is a
    # registered definition's span or a name.
    while True:
        values = [c for c in node.named_children if c.type != cs.TS_COMMENT]
        if node.type in _LEADING_VALUE_WRAPPERS and values:
            node = values[0]
        elif node.type == cs.TS_TYPE_ASSERTION and values:
            node = values[-1]
        else:
            return node


class JsTsModuleSystemMixin:
    __slots__ = ("_processed_imports", "_pending_direct_module_exports")
    ingestor: IngestorProtocol
    repo_path: Path
    project_name: str
    function_registry: FunctionRegistryTrieProtocol
    simple_name_lookup: SimpleNameLookup
    module_qn_to_file_path: dict[str, Path]
    import_processor: ImportProcessor
    function_locations: FunctionLocations
    _processed_imports: set[str]

    @abstractmethod
    def _get_docstring(
        self, node: ASTNode, language: cs.SupportedLanguage
    ) -> str | None: ...

    @abstractmethod
    def _is_export_inside_function(self, node: ASTNode) -> bool: ...

    # Span-claim protocol (implemented by FunctionIngestMixin): one source
    # function must mint exactly one node PER NAME, so every JS/TS registration
    # path checks the claim before registering and claims after (deliberate
    # different-name twins still register).
    @abstractmethod
    def _span_claimed_for_qn(
        self, module_qn: str, func_node: ASTNode, candidate_qn: str
    ) -> bool: ...

    @abstractmethod
    def _claim_function_span(
        self, module_qn: str, func_node: ASTNode, label: str, qualified_name: str
    ) -> None: ...

    def __init__(self) -> None:
        self._processed_imports = set()
        self._pending_direct_module_exports: list[tuple[ASTNode, bool]] = []

    def _ingest_missing_import_patterns(
        self,
        root_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> None:
        # The pairs only keep one parse of this module from queuing an edge
        # twice, and every key names the module. A held updater (the watcher,
        # the MCP server) re-parses the file on a sync after the old edges
        # went with its rows, so a pair kept from an earlier parse would stop
        # the edge from being queued again.
        self._processed_imports.clear()
        language_obj = get_js_ts_language_obj(language, queries)
        if not language_obj:
            return

        try:
            try:
                query = get_cached_query(
                    language_obj,
                    '\n(lexical_declaration\n  (variable_declarator\n    name: (object_pattern)\n    value: (call_expression\n      function: (identifier) @func (#eq? @func "require")\n    )\n  ) @variable_declarator\n)\n',
                )
                cursor = QueryCursor(query)
                captures = sorted_captures(cursor, root_node)

                variable_declarators = captures.get("variable_declarator", [])

                for declarator in variable_declarators:
                    self._process_variable_declarator_for_commonjs(
                        declarator, module_qn, language
                    )

            except Exception as e:
                logger.debug(
                    "Failed to process CommonJS destructuring pattern: {error}", error=e
                )

        except Exception as e:
            logger.debug("Failed to detect missing import patterns: {error}", error=e)

    def _extract_require_module_name(self, declarator: ASTNode) -> str | None:
        name_node = declarator.child_by_field_name(cs.FIELD_NAME)
        if not name_node or name_node.type != cs.TS_OBJECT_PATTERN:
            return None

        value_node = declarator.child_by_field_name(cs.FIELD_VALUE)
        if not value_node or value_node.type != cs.TS_CALL_EXPRESSION:
            return None

        function_node = value_node.child_by_field_name(cs.FIELD_FUNCTION)
        if not function_node or function_node.type != cs.TS_IDENTIFIER:
            return None

        if (
            function_node.text is None
            or safe_decode_text(function_node) != cs.JS_REQUIRE_KEYWORD
        ):
            return None

        arguments_node = value_node.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
        if not arguments_node or not arguments_node.children:
            return None

        module_string_node = next(
            (c for c in arguments_node.children if c.type == cs.TS_STRING),
            None,
        )
        if not module_string_node or module_string_node.text is None:
            return None

        return safe_decode_with_fallback(module_string_node).strip("'\"")

    def _process_destructured_child(
        self,
        child: ASTNode,
        module_name: str,
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> None:
        if child.type == cs.TS_SHORTHAND_PROPERTY_IDENTIFIER_PATTERN:
            if child.text is not None and (name := safe_decode_text(child)):
                self._process_commonjs_import(name, module_name, module_qn, language)
            return

        if child.type != cs.TS_PAIR_PATTERN:
            return

        key_node = child.child_by_field_name(cs.FIELD_KEY)
        value_node = child.child_by_field_name(cs.FIELD_VALUE)

        if not (key_node and key_node.type == cs.TS_PROPERTY_IDENTIFIER):
            return
        if not (value_node and value_node.type == cs.TS_IDENTIFIER):
            return
        if value_node.text is None:
            return

        if alias_name := safe_decode_text(value_node):
            self._process_commonjs_import(alias_name, module_name, module_qn, language)

    def _process_variable_declarator_for_commonjs(
        self, declarator: ASTNode, module_qn: str, language: cs.SupportedLanguage
    ) -> None:
        try:
            module_name = self._extract_require_module_name(declarator)
            if not module_name:
                return

            name_node = declarator.child_by_field_name(cs.FIELD_NAME)
            if not name_node:
                return

            for child in name_node.children:
                self._process_destructured_child(
                    child, module_name, module_qn, language
                )

        except Exception as e:
            logger.debug(
                "Failed to process variable declarator for CommonJS: {error}", error=e
            )

    def _bound_by_parse_imports(
        self, local_name: str, module_qn: str, source_module: str
    ) -> bool:
        # `parse_imports` ran first and bound the name to the module at its
        # statement, so the pair's IMPORTS edge is queued with that site. A
        # second row without one would keep a site-less edge of its own
        # (issue #2879), which `importers` reads as an import of the whole
        # module.
        bound = self.import_processor.import_mapping.get(module_qn, {}).get(local_name)
        return isinstance(bound, str) and (
            bound == source_module
            or bound.startswith(f"{source_module}{cs.SEPARATOR_DOT}")
        )

    def _process_commonjs_import(
        self,
        imported_name: str,
        module_name: str,
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> None:
        try:
            # A destructured `require()` reads a dual-package exports map from
            # the require side, so the CommonJS condition, not the ESM one,
            # names the source module.
            resolved_source_module = self.import_processor._resolve_js_module_path(
                module_name, module_qn, require=True
            )
            if self._bound_by_parse_imports(
                imported_name, module_qn, resolved_source_module
            ):
                return

            import_key = f"{module_qn}->{resolved_source_module}"
            if import_key not in self._processed_imports:
                # Route through the same deferred verification as every
                # other IMPORTS edge: an internal target must be a real
                # module, an external one gets its ExternalModule node at
                # flush (issue #652: this path emitted directly and was the
                # last source of phantom import targets).
                self.import_processor.defer_import_edge(
                    module_qn, resolved_source_module, language
                )

                logger.debug(
                    "Missing pattern: {module_qn} IMPORTS {imported_name} from {resolved_source_module}",
                    module_qn=module_qn,
                    imported_name=imported_name,
                    resolved_source_module=resolved_source_module,
                )

                self._processed_imports.add(import_key)

        except Exception as e:
            logger.debug(
                "Failed to process CommonJS import {imported_name}: {error}",
                imported_name=imported_name,
                error=e,
            )

    def _ingest_export_function(
        self,
        export_function: ASTNode,
        function_name: str,
        module_qn: str,
        export_type: str,
        language: cs.SupportedLanguage,
    ) -> None:
        if self._span_claimed_for_qn(
            module_qn,
            export_function,
            f"{module_qn}{cs.SEPARATOR_DOT}{function_name}",
        ):
            return
        function_qn = ingest_exported_function(
            export_function,
            function_name,
            module_qn,
            export_type,
            self.ingestor,
            self.function_registry,
            self.simple_name_lookup,
            self._get_docstring,
            language,
            self._is_export_inside_function,
            self.module_qn_to_file_path.get(module_qn),
            self.repo_path,
        )
        if function_qn is not None:
            self._claim_function_span(
                module_qn,
                export_function,
                cs.NodeLabel.FUNCTION.value,
                function_qn,
            )

    def _process_exports_pattern(
        self,
        exports_objs: list[ASTNode],
        export_names: list[ASTNode],
        export_functions: list[ASTNode],
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> None:
        for exports_obj, export_name, export_function in zip(
            exports_objs, export_names, export_functions
        ):
            if not (exports_obj.text and export_name.text):
                continue
            if safe_decode_text(exports_obj) != cs.JS_EXPORTS_KEYWORD:
                continue
            if function_name := safe_decode_text(export_name):
                self._ingest_export_function(
                    export_function,
                    function_name,
                    module_qn,
                    "CommonJS Export",
                    language,
                )

    def _process_module_exports_pattern(
        self,
        module_objs: list[ASTNode],
        exports_props: list[ASTNode],
        export_names: list[ASTNode],
        export_functions: list[ASTNode],
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> None:
        for module_obj, exports_prop, export_name, export_function in zip(
            module_objs, exports_props, export_names, export_functions
        ):
            if not (module_obj.text and exports_prop.text and export_name.text):
                continue
            if safe_decode_text(module_obj) != cs.JS_MODULE_KEYWORD:
                continue
            if safe_decode_text(exports_prop) != cs.JS_EXPORTS_KEYWORD:
                continue
            if function_name := safe_decode_text(export_name):
                self._ingest_export_function(
                    export_function,
                    function_name,
                    module_qn,
                    cs.JS_EXPORT_TYPE_COMMONJS_MODULE,
                    language,
                )

    def _ingest_direct_module_export(
        self,
        root_node: ASTNode,
        module_qn: str,
        language_obj: Language,
        language: cs.SupportedLanguage,
    ) -> list[tuple[ASTNode, bool]]:
        # `module.exports = function (...) {...}` makes the WHOLE module one
        # function; `module.exports = function (...) {...}(args)` (with or
        # without parens, fastify's generated error-serializer) exports the
        # IIFE's RETURN value and runs the wrapper at module load. Collect
        # the function nodes now; the caller finalises AFTER the deferred
        # anonymous flush, resolving each node's qn by its own SOURCE SPAN so
        # a name collision or refused registration can never point the edge
        # or the alias map at an unrelated namesake.
        pending = self._direct_module_export_nodes(root_node, language_obj)
        for export_function, invoked in pending:
            if not invoked:
                self._register_direct_export_function(
                    export_function, module_qn, language
                )
        return pending

    def _direct_module_export_nodes(
        self, root_node: ASTNode, language_obj: Language
    ) -> list[tuple[ASTNode, bool]]:
        # Each load-time `module.exports = <function>` in order, with whether
        # it is invoked on the spot; nothing is registered, so a reader
        # beside the run (the hand-off's) can ask too.
        pending: list[tuple[ASTNode, bool]] = []
        try:
            cursor = QueryCursor(
                get_cached_query(
                    language_obj,
                    "\n(assignment_expression\n  left: (member_expression\n    object: (identifier) @module_obj\n    property: (property_identifier) @exports_prop)\n  right: [(function_expression) (arrow_function) (call_expression)] @export_function)\n",
                )
            )
            captures = sorted_captures(cursor, root_node)
        except Exception as e:
            logger.debug(ls.JS_COMMONJS_EXPORTS_QUERY_FAILED, error=e)
            return pending
        for module_obj, exports_prop, export_function in zip(
            captures.get(cs.CAPTURE_MODULE_OBJ, []),
            captures.get(cs.CAPTURE_EXPORTS_PROP, []),
            captures.get(cs.CAPTURE_EXPORT_FUNCTION, []),
        ):
            if safe_decode_text(module_obj) != cs.JS_MODULE_KEYWORD:
                continue
            if safe_decode_text(exports_prop) != cs.JS_EXPORTS_KEYWORD:
                continue
            if self._is_export_inside_function(export_function):
                continue
            entry = _direct_export_entry(export_function)
            if entry is not None:
                pending.append(entry)
        return pending

    def _register_direct_export_function(
        self,
        export_function: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> None:
        # The function IS the export: register it (own name, or its position
        # when anonymous) marked exported. A refusal (span already claimed by
        # the node's earlier registration) is fine: finalisation reads the
        # claimed span either way.
        name_node = export_function.child_by_field_name(cs.FIELD_NAME)
        function_name = safe_decode_text(name_node) if name_node is not None else None
        if not function_name:
            row, col = export_function.start_point
            function_name = f"{cs.PREFIX_ANONYMOUS}{row}_{col}"
        self._ingest_export_function(
            export_function,
            function_name,
            module_qn,
            cs.JS_EXPORT_TYPE_COMMONJS_MODULE,
            language,
        )

    def _registered_span_location(
        self, module_qn: str, node: ASTNode
    ) -> FunctionLocation | None:
        # An unregistered span means the node was refused everywhere; a
        # registry without its qn holds a STALE claim from before a
        # watch-mode removal purged it. Either names nothing.
        loc = self.function_locations.get(function_span_key(module_qn, node))
        if loc is None or loc.qualified_name not in self.function_registry:
            return None
        return loc

    def commonjs_direct_export_target(
        self,
        root_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> str | None:
        """The function the module's last direct `module.exports = function`
        exports, as `_finalise_direct_module_exports` records it, read
        without registering or writing anything: an incremental run's
        hand-off asks it of a module the run did not parse."""
        language_obj = get_js_ts_language_obj(language, queries)
        if not language_obj:
            return None
        target = None
        for node, invoked in self._direct_module_export_nodes(root_node, language_obj):
            loc = self._registered_span_location(module_qn, node)
            if not invoked and loc is not None:
                target = loc.qualified_name
        return target

    def _finalise_direct_module_exports(
        self, module_qn: str, pending: list[tuple[ASTNode, bool]]
    ) -> None:
        # Runs AFTER the deferred anonymous flush: every function node's
        # minted qn is now in the span registry. A node naming nothing
        # emits nothing rather than guess: writing anything would resurrect
        # a sparse node for a function that no longer exists.
        for node, invoked in pending:
            loc = self._registered_span_location(module_qn, node)
            if loc is None:
                continue
            if invoked:
                self.ingestor.ensure_relationship_batch(
                    (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn),
                    cs.RelationshipType.CALLS,
                    (loc.label, cs.KEY_QUALIFIED_NAME, loc.qualified_name),
                )
            else:
                self.ingestor.ensure_node_batch(
                    loc.label,
                    {
                        cs.KEY_QUALIFIED_NAME: loc.qualified_name,
                        cs.KEY_IS_EXPORTED: True,
                    },
                )
                self.import_processor.commonjs_direct_exports[module_qn] = (
                    loc.qualified_name
                )

    def record_commonjs_direct_export(
        self,
        root_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> None:
        """Remember the function `module.exports = function ...` makes an
        unchanged module, without registering it or writing it again.

        Pass 2 records it as it ingests the module. An incremental run parses
        only the changed files and reads the others' definitions back from
        the graph, so it calls this for each unchanged module a re-parsed file
        imports from: `const f = require("./m"); f()` resolves through it.
        """
        target = self.commonjs_direct_export_target(
            root_node, module_qn, language, queries
        )
        if target is not None:
            self.import_processor.commonjs_direct_exports[module_qn] = target

    def record_esm_default_export(self, root_node: ASTNode, module_qn: str) -> None:
        """Remember which definition the module's `export default` names.

        Runs after every definition's qn is registered (an anonymous default
        function is known only by its span). A default import is mapped to
        `<module>.default`, which nothing is registered under, so without this
        a call through it reached nothing (issue #2724). An incremental run
        also calls it for each unchanged module a re-parsed file imports from,
        since it parses only the changed files.
        """
        target = self.esm_default_export_target(root_node, module_qn)
        if target is not None:
            self.import_processor.esm_default_exports[module_qn] = target

    def esm_default_export_target(
        self, root_node: ASTNode, module_qn: str
    ) -> str | None:
        """What `record_esm_default_export` records, read without recording
        it."""
        for statement in root_node.named_children:
            if statement.type != cs.TS_EXPORT_STATEMENT:
                continue
            if any(child.type == cs.TS_EXPORT_DEFAULT for child in statement.children):
                exported = statement.child_by_field_name(
                    cs.FIELD_DECLARATION
                ) or statement.child_by_field_name(cs.FIELD_VALUE)
                if exported is not None:
                    return self._esm_exported_qn(exported, module_qn)
                continue
            # `export { pad as default }`; a re-export with a `from` names
            # another module's binding and is left alone.
            if statement.child_by_field_name(cs.FIELD_SOURCE) is not None:
                continue
            spec = _default_alias_spec(statement)
            if spec is not None:
                return self._esm_named_qn(
                    safe_decode_text(spec.child_by_field_name(cs.FIELD_NAME)),
                    module_qn,
                )
        return None

    def _esm_exported_qn(self, exported: ASTNode, module_qn: str) -> str | None:
        exported = _exported_value(exported)
        if exported.type == cs.TS_IDENTIFIER:
            return self._esm_named_qn(safe_decode_text(exported), module_qn)
        loc = self.function_locations.get(function_span_key(module_qn, exported))
        if loc is not None and loc.qualified_name in self.function_registry:
            return loc.qualified_name
        return self._esm_named_qn(
            safe_decode_text(exported.child_by_field_name(cs.FIELD_NAME)), module_qn
        )

    def _esm_named_qn(self, name: str | None, module_qn: str) -> str | None:
        if not name:
            return None
        qn = f"{module_qn}{cs.SEPARATOR_DOT}{name}"
        return qn if qn in self.function_registry else None

    def _ingest_commonjs_exports(
        self,
        root_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> None:
        language_obj = get_js_ts_language_obj(language, queries)
        if not language_obj:
            return

        # Reset first: an exception in a later pass must not leak a stale
        # pending list into the next file's finalisation.
        self._pending_direct_module_exports = []
        query_texts = [
            "\n(assignment_expression\n  left: (member_expression\n    object: (identifier) @exports_obj\n    property: (property_identifier) @export_name)\n  right: [(function_expression) (arrow_function)] @export_function)\n",
            "\n(assignment_expression\n  left: (member_expression\n    object: (member_expression\n      object: (identifier) @module_obj\n      property: (property_identifier) @exports_prop)\n    property: (property_identifier) @export_name)\n  right: [(function_expression) (arrow_function)] @export_function)\n",
        ]
        self._pending_direct_module_exports = self._ingest_direct_module_export(
            root_node, module_qn, language_obj, language
        )

        for query_text in query_texts:
            try:
                cursor = QueryCursor(get_cached_query(language_obj, query_text))
                captures = sorted_captures(cursor, root_node)

                self._process_exports_pattern(
                    captures.get("exports_obj", []),
                    captures.get(cs.CAPTURE_EXPORT_NAME, []),
                    captures.get(cs.CAPTURE_EXPORT_FUNCTION, []),
                    module_qn,
                    language,
                )

                self._process_module_exports_pattern(
                    captures.get(cs.CAPTURE_MODULE_OBJ, []),
                    captures.get(cs.CAPTURE_EXPORTS_PROP, []),
                    captures.get(cs.CAPTURE_EXPORT_NAME, []),
                    captures.get(cs.CAPTURE_EXPORT_FUNCTION, []),
                    module_qn,
                    language,
                )

            except Exception as e:
                logger.debug(ls.JS_COMMONJS_EXPORTS_QUERY_FAILED, error=e)

    def _ingest_es6_export_query(
        self,
        root_node: ASTNode,
        lang_query: Language,
        query_text: str,
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> None:
        try:
            cleaned_query = textwrap.dedent(query_text).strip()
            query = get_cached_query(lang_query, cleaned_query)
            captures = sorted_captures(QueryCursor(query), root_node)
            export_names = captures.get(cs.CAPTURE_EXPORT_NAME, [])
            export_functions = captures.get(cs.CAPTURE_EXPORT_FUNCTION, [])

            for export_name, export_function in zip(export_names, export_functions):
                if export_name.text and (
                    function_name := safe_decode_text(export_name)
                ):
                    self._ingest_export_function(
                        export_function,
                        function_name,
                        module_qn,
                        "ES6 Export Function",
                        language,
                    )

            if export_names:
                return
            for export_function in export_functions:
                if function_name := _es6_declaration_name(export_function):
                    self._ingest_export_function(
                        export_function,
                        function_name,
                        module_qn,
                        "ES6 Export Function Declaration",
                        language,
                    )
        except Exception as e:
            logger.debug("Failed to process ES6 exports query: {error}", error=e)

    def _ingest_es6_exports(
        self,
        root_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> None:
        try:
            lang_query = queries[language][cs.QUERY_LANGUAGE]

            for query_text in [
                "\n(export_statement\n  (lexical_declaration\n    (variable_declarator\n      name: (identifier) @export_name\n      value: [(function_expression) (arrow_function)] @export_function)))\n",
                "\n(export_statement\n  [(function_declaration) (generator_function_declaration)] @export_function)\n",
            ]:
                self._ingest_es6_export_query(
                    root_node, lang_query, query_text, module_qn, language
                )

        except Exception as e:
            logger.debug("Failed to detect ES6 exports: {error}", error=e)
