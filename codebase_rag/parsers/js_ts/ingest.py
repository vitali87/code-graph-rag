from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger
from tree_sitter import Language, QueryCursor

from ... import constants as cs
from ...types_defs import (
    ASTNode,
    DeferredInherit,
    FunctionRegistryTrieProtocol,
    NodeType,
    PropertyDict,
    SimpleNameLookup,
)
from ..utils import (
    get_cached_query,
    mark_js_ts_module_private,
    module_function_props,
    safe_decode_text,
    safe_decode_with_fallback,
    sorted_captures,
)
from . import prototypes
from .module_system import JsTsModuleSystemMixin
from .utils import (
    arrow_binding_name,
    get_js_ts_language_obj,
    mark_js_ts_object_binding,
    named_expression_binding,
)

if TYPE_CHECKING:
    from ...language_spec import LanguageSpec
    from ...services import IngestorProtocol
    from ...types_defs import LanguageQueries
    from ..handlers import LanguageHandler
    from ..import_processor import ImportProcessor


class JsTsIngestMixin(JsTsModuleSystemMixin):
    __slots__ = ()
    ingestor: IngestorProtocol
    repo_path: Path
    project_name: str
    function_registry: FunctionRegistryTrieProtocol
    simple_name_lookup: SimpleNameLookup
    module_qn_to_file_path: dict[str, Path]
    import_processor: ImportProcessor
    class_inheritance: dict[str, list[str]]
    class_owner_module: dict[str, str]
    _deferred_inherits: list[DeferredInherit]
    _handler: LanguageHandler

    @abstractmethod
    def _get_docstring(
        self, node: ASTNode, language: cs.SupportedLanguage
    ) -> str | None: ...

    @abstractmethod
    def _emit_or_defer_defines(
        self,
        parent_label: str,
        parent_qn: str,
        child_label: str,
        child_qn: str,
        module_qn: str,
        fallback_label: str | None = None,
        fallback_qn: str | None = None,
        parent_span: tuple[str, int, int] | None = None,
    ) -> None: ...

    @abstractmethod
    def _build_nested_qualified_name(
        self,
        func_node: ASTNode,
        module_qn: str,
        func_name: str,
        lang_config: LanguageSpec,
        skip_classes: bool = False,
    ) -> str | None: ...

    @abstractmethod
    def _determine_function_parent(
        self,
        func_node: ASTNode,
        func_qn: str,
        module_qn: str,
        lang_config: LanguageSpec,
        language: cs.SupportedLanguage | None = None,
    ) -> tuple[str, str, tuple[str, int, int] | None]: ...

    def _ingest_prototype_inheritance(
        self,
        root_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> None:
        if language not in cs.JS_TS_LANGUAGES:
            return

        self._ingest_prototype_inheritance_links(
            root_node, module_qn, language, queries
        )

        self._ingest_prototype_method_assignments(
            root_node, module_qn, language, queries
        )

    def _ingest_prototype_inheritance_links(
        self,
        root_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> None:
        language_obj = get_js_ts_language_obj(language, queries)
        if not language_obj:
            return

        try:
            self._process_prototype_inheritance_captures(
                language_obj, root_node, module_qn, language
            )
        except Exception as e:
            logger.debug("Failed to detect prototype inheritance: {error}", error=e)

    def _process_prototype_inheritance_captures(
        self,
        language_obj: Language,
        root_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> None:
        from ..class_ingest.parent_extraction import (
            _node_site,
            js_ts_namespace_member_qn,
        )

        query = get_cached_query(language_obj, cs.JS_PROTOTYPE_INHERITANCE_QUERY)
        cursor = QueryCursor(query)
        captures = sorted_captures(cursor, root_node)

        imports = self.import_processor.import_mapping.get(module_qn, {})
        for expression in captures.get("prototype_link", []):
            link = prototypes.prototype_link(expression, imports)
            if not link:
                continue
            child_node, parent_node = link
            child_name = safe_decode_text(child_node)
            parent_name = safe_decode_text(parent_node)
            if not child_name or not parent_name:
                continue
            child_qn = f"{module_qn}{cs.SEPARATOR_DOT}{child_name}"
            parent_qn = (
                imports.get(parent_name)
                or js_ts_namespace_member_qn(parent_name, imports)
                or f"{module_qn}{cs.SEPARATOR_DOT}{parent_name}"
            )
            if child_qn == parent_qn:
                continue
            bases = self.class_inheritance.setdefault(child_qn, [])
            # The class sweep must prune the entry on a file deletion (#1772).
            self.class_owner_module[child_qn] = module_qn
            if parent_qn in bases:
                continue
            bases.append(parent_qn)
            # A require can name a module whose exported function is not
            # registered yet. Resolve it with the class bases after pass 2.
            self._deferred_inherits.append(
                DeferredInherit(
                    cs.RelationshipType.INHERITS,
                    child_qn,
                    parent_qn,
                    module_qn,
                    len(bases) - 1,
                    language,
                    child_label=cs.NodeLabel.FUNCTION,
                    site=_node_site(parent_node),
                )
            )
            logger.debug(
                "Prototype inheritance: {child_qn} INHERITS {parent_qn}",
                child_qn=child_qn,
                parent_qn=parent_qn,
            )

    def _ingest_prototype_method_assignments(
        self,
        root_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> None:
        language_obj = get_js_ts_language_obj(language, queries)
        if not language_obj:
            return

        try:
            self._process_prototype_method_captures(
                language_obj,
                root_node,
                module_qn,
                queries[language].get(cs.QUERY_CONFIG),
                language,
            )
        except Exception as e:
            logger.debug("Failed to detect prototype methods: {error}", error=e)

    def _lexical_defines_fallback(
        self,
        func_node: ASTNode,
        child_qn: str,
        module_qn: str,
        lang_config: LanguageSpec | None,
        language: cs.SupportedLanguage,
    ) -> tuple[str | None, str | None]:
        # The lexical enclosing function of a specially-ingested function
        # (prototype assignment, object-literal property): the true parent when
        # nested, None at top level where module parenting is already correct.
        if lang_config is None:
            return None, None
        parent_label, parent_qn, _ = self._determine_function_parent(
            func_node, child_qn, module_qn, lang_config, language
        )
        if str(parent_label) == cs.NodeLabel.MODULE.value:
            return None, None
        return str(parent_label), parent_qn

    def _process_prototype_method_captures(
        self,
        language_obj,
        root_node,
        module_qn,
        lang_config: LanguageSpec | None = None,
        language: cs.SupportedLanguage = cs.SupportedLanguage.JS,
    ):
        method_query = get_cached_query(
            language_obj,
            '\n(assignment_expression\n  left: (member_expression\n    object: (member_expression\n      object: (identifier) @constructor_name\n      property: (property_identifier) @prototype_keyword (#eq? @prototype_keyword "prototype"))\n    property: (property_identifier) @method_name)\n  right: [(function_expression) (generator_function)] @method_function)\n',
        )
        method_cursor = QueryCursor(method_query)
        method_captures = sorted_captures(method_cursor, root_node)

        constructor_names = method_captures.get("constructor_name", [])
        method_names = method_captures.get(cs.CAPTURE_METHOD_NAME, [])
        method_functions = method_captures.get(cs.CAPTURE_METHOD_FUNCTION, [])

        for constructor_node, method_node, func_node in zip(
            constructor_names, method_names, method_functions
        ):
            constructor_name = (
                safe_decode_text(constructor_node) if constructor_node.text else None
            )
            method_name = safe_decode_text(method_node) if method_node.text else None

            if constructor_name and method_name:
                constructor_qn = f"{module_qn}{cs.SEPARATOR_DOT}{constructor_name}"
                method_qn = f"{constructor_qn}{cs.SEPARATOR_DOT}{method_name}"
                if self._span_claimed_for_qn(module_qn, func_node, method_qn):
                    continue
                method_qn = self.function_registry.register_unique_qn(
                    method_qn, func_node.start_point[0] + 1, func_node.start_point[1]
                )

                method_props = module_function_props(
                    method_qn,
                    method_name,
                    func_node,
                    self._get_docstring(func_node, language),
                    self.module_qn_to_file_path.get(module_qn),
                    self.repo_path,
                )
                logger.debug(
                    "  Found Prototype Method: {method_name} (qn: {method_qn})",
                    method_name=method_name,
                    method_qn=method_qn,
                )
                self.ingestor.ensure_node_batch(cs.NodeLabel.FUNCTION, method_props)

                self.function_registry[method_qn] = NodeType.FUNCTION
                self.simple_name_lookup[method_name].add(method_qn)
                self._claim_function_span(
                    module_qn, func_node, cs.NodeLabel.FUNCTION.value, method_qn
                )

                # The assignment target is not always a registered constructor:
                # `target.prototype.render = ...` inside a decorator names a
                # parameter, so the parent qn would be a phantom the database drops.
                # Defer so it verifies against the registry, and prefer the lexical
                # enclosing function over the module when the guess never registers.
                fallback_label, fallback_qn = self._lexical_defines_fallback(
                    func_node, method_qn, module_qn, lang_config, language
                )
                self._emit_or_defer_defines(
                    cs.NodeLabel.FUNCTION,
                    constructor_qn,
                    cs.NodeLabel.FUNCTION,
                    method_qn,
                    module_qn,
                    fallback_label=fallback_label,
                    fallback_qn=fallback_qn,
                )

                logger.debug(
                    "Prototype method: {constructor_qn} DEFINES {method_qn}",
                    constructor_qn=constructor_qn,
                    method_qn=method_qn,
                )

    def _ingest_object_literal_methods(
        self,
        root_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> None:
        language_obj = get_js_ts_language_obj(language, queries)
        if not language_obj:
            return

        lang_config = queries[language].get(cs.QUERY_CONFIG)
        # Only a pair's function value (`{ get: function () {} }`) is left to
        # this pass: a method written in the object (`{ get() {} }`) is a
        # method_definition, which the function pass already registered under
        # its key and marked an object member (`_mark_js_ts_name_scope`).
        try:
            self._process_object_method_query(
                language_obj, root_node, module_qn, lang_config, language
            )
        except Exception as e:
            logger.debug("Failed to detect object literal methods: {error}", error=e)

    def _process_object_method_query(
        self,
        language_obj,
        root_node: ASTNode,
        module_qn: str,
        lang_config,
        language: cs.SupportedLanguage,
    ) -> None:
        try:
            query = get_cached_query(
                language_obj,
                "\n(pair\n  key: (property_identifier) @method_name\n  value: [(function_expression) (generator_function)] @method_function)\n",
            )
            cursor = QueryCursor(query)
            captures = sorted_captures(cursor, root_node)

            method_names = captures.get(cs.CAPTURE_METHOD_NAME, [])
            method_functions = captures.get(cs.CAPTURE_METHOD_FUNCTION, [])

            func_by_parent_pos: dict[tuple, ASTNode] = {
                (func.parent.start_point, func.parent.end_point): func
                for func in method_functions
                if func.parent
            }
            for method_name_node in method_names:
                if not method_name_node.parent:
                    continue
                pair_pos = (
                    method_name_node.parent.start_point,
                    method_name_node.parent.end_point,
                )
                method_func_node = func_by_parent_pos.get(pair_pos)
                if not method_func_node:
                    continue
                self._process_single_object_method(
                    method_name_node, method_func_node, module_qn, lang_config, language
                )
        except Exception as e:
            logger.debug("Failed to process object literal methods: {error}", error=e)

    def _process_single_object_method(
        self,
        method_name_node: ASTNode,
        method_func_node: ASTNode,
        module_qn: str,
        lang_config,
        language: cs.SupportedLanguage,
    ) -> None:
        if not method_name_node.text or prototypes.literal_member(method_func_node):
            return

        method_name = safe_decode_text(method_name_node)
        if not method_name:
            return

        if self._handler.is_class_method(
            method_func_node
        ) and not self._handler.is_inside_method_with_object_literals(method_func_node):
            return

        method_qn = self._resolve_object_method_qn(
            method_name_node, module_qn, method_name, lang_config
        )

        self._register_object_method(
            method_name, method_qn, method_func_node, module_qn, lang_config, language
        )

    def _resolve_object_method_qn(
        self,
        method_name_node: ASTNode,
        module_qn: str,
        method_name: str,
        lang_config,
    ) -> str:
        if lang_config:
            method_qn = self._build_object_member_qualified_name(
                method_name_node, module_qn, method_name, lang_config
            )
            if method_qn is not None:
                return method_qn

        object_name = self._find_object_name_for_method(method_name_node)
        if object_name:
            return f"{module_qn}{cs.SEPARATOR_DOT}{object_name}{cs.SEPARATOR_DOT}{method_name}"
        return f"{module_qn}{cs.SEPARATOR_DOT}{method_name}"

    def _register_object_method(
        self,
        method_name: str,
        method_qn: str,
        method_func_node: ASTNode,
        module_qn: str,
        lang_config: LanguageSpec | None,
        language: cs.SupportedLanguage,
    ) -> None:
        if self._span_claimed_for_qn(module_qn, method_func_node, method_qn):
            return
        method_qn = self.function_registry.register_unique_qn(
            method_qn,
            method_func_node.start_point[0] + 1,
            method_func_node.start_point[1],
        )
        method_props = module_function_props(
            method_qn,
            method_name,
            method_func_node,
            self._get_docstring(method_func_node, language),
            self.module_qn_to_file_path.get(module_qn),
            self.repo_path,
        )
        self._mark_object_member(method_props, method_qn, method_func_node)
        logger.debug(
            "  Found Object Method: {method_name} (qn: {method_qn})",
            method_name=method_name,
            method_qn=method_qn,
        )
        self.ingestor.ensure_node_batch(cs.NodeLabel.FUNCTION, method_props)

        self.function_registry[method_qn] = NodeType.FUNCTION
        self.simple_name_lookup[method_name].add(method_qn)
        self._claim_function_span(
            module_qn, method_func_node, cs.NodeLabel.FUNCTION.value, method_qn
        )

        # An object-literal function nested inside another function takes its
        # lexical parent, not the module (else module-parented duplicates of
        # correctly-parented nodes on thrift lib/js).
        fallback_label, fallback_qn = self._lexical_defines_fallback(
            method_func_node, method_qn, module_qn, lang_config, language
        )
        if fallback_label is not None and fallback_qn is not None:
            self._emit_or_defer_defines(
                fallback_label,
                fallback_qn,
                cs.NodeLabel.FUNCTION,
                method_qn,
                module_qn,
            )
        else:
            self.ingestor.ensure_relationship_batch(
                (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn),
                cs.RelationshipType.DEFINES,
                (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, method_qn),
            )

    def _ingest_assignment_arrow_functions(
        self,
        root_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> None:
        if language not in cs.JS_TS_LANGUAGES:
            return

        try:
            lang_query = queries[language][cs.QUERY_LANGUAGE]
            lang_config = queries[language].get(cs.QUERY_CONFIG)

            for query_text in [
                "\n(object\n  (pair\n    (property_identifier) @method_name\n    (arrow_function) @arrow_function))\n",
                "\n(assignment_expression\n  (member_expression) @member_expr\n  (arrow_function) @arrow_function)\n",
                "\n(assignment_expression\n  (member_expression) @member_expr\n  [(function_expression) (generator_function)] @function_expr)\n",
            ]:
                self._process_arrow_query(
                    lang_query, query_text, root_node, module_qn, lang_config, language
                )
        except Exception as e:
            logger.debug(
                "Failed to detect assignment arrow functions: {error}", error=e
            )

    def _process_arrow_query(
        self,
        lang_query,
        query_text: str,
        root_node: ASTNode,
        module_qn: str,
        lang_config,
        language: cs.SupportedLanguage,
    ) -> None:
        try:
            query = get_cached_query(lang_query, query_text)
            cursor = QueryCursor(query)
            captures = sorted_captures(cursor, root_node)

            method_names = captures.get(cs.CAPTURE_METHOD_NAME, [])
            member_exprs = captures.get("member_expr", [])
            arrow_functions = captures.get("arrow_function", [])
            function_exprs = captures.get("function_expr", [])

            self._process_direct_arrow_functions(
                method_names, arrow_functions, module_qn, lang_config, language
            )
            self._process_member_expr_functions(
                member_exprs,
                arrow_functions,
                module_qn,
                lang_config,
                "  Found Assignment Arrow Function: {function_name} (qn: {function_qn})",
                language,
            )
            self._process_member_expr_functions(
                member_exprs,
                function_exprs,
                module_qn,
                lang_config,
                "  Found Assignment Function Expression: {function_name} (qn: {function_qn})",
                language,
            )
        except Exception as e:
            logger.debug(
                "Failed to process assignment arrow functions query: {error}", error=e
            )

    def _process_direct_arrow_functions(
        self,
        method_names: list[ASTNode],
        arrow_functions: list[ASTNode],
        module_qn: str,
        lang_config,
        language: cs.SupportedLanguage,
    ) -> None:
        for method_name, arrow_function in zip(method_names, arrow_functions):
            if not method_name.text or prototypes.literal_member(arrow_function):
                continue

            function_name = safe_decode_text(method_name)
            if not function_name:
                continue

            function_qn = self._resolve_direct_arrow_qn(
                method_name, arrow_function, module_qn, function_name, lang_config
            )

            self._register_arrow_function(
                function_name,
                function_qn,
                arrow_function,
                module_qn,
                "  Found Object Arrow Function: {function_name} (qn: {function_qn})",
                lang_config,
                language,
                object_member=True,
            )

    def _resolve_direct_arrow_qn(
        self,
        method_name_node: ASTNode,
        _arrow_function: ASTNode,
        module_qn: str,
        function_name: str,
        lang_config,
    ) -> str:
        if lang_config:
            function_qn = self._build_object_member_qualified_name(
                method_name_node, module_qn, function_name, lang_config
            )
            if function_qn is not None:
                return function_qn
        return f"{module_qn}{cs.SEPARATOR_DOT}{function_name}"

    def _build_object_member_qualified_name(
        self,
        method_name_node: ASTNode,
        module_qn: str,
        member_name: str,
        lang_config: LanguageSpec,
    ) -> str | None:
        skip_types = (
            cs.TS_OBJECT,
            cs.TS_VARIABLE_DECLARATOR,
            cs.TS_LEXICAL_DECLARATION,
            cs.TS_ASSIGNMENT_EXPRESSION,
            cs.TS_PAIR,
        )
        path_parts = self._js_collect_ancestor_path_parts(
            method_name_node.parent, lang_config, skip_types
        )
        return self._js_format_qualified_name(module_qn, path_parts, member_name)

    def _process_member_expr_functions(
        self,
        member_exprs: list[ASTNode],
        function_nodes: list[ASTNode],
        module_qn: str,
        lang_config,
        log_message: str,
        language: cs.SupportedLanguage,
    ) -> None:
        for member_expr, function_node in zip(member_exprs, function_nodes):
            if not member_expr.text:
                continue

            member_text = safe_decode_with_fallback(member_expr)
            if cs.SEPARATOR_DOT not in member_text:
                continue

            # `X.prototype.y = function` is handled by the dedicated prototype-method
            # path (constructor-parented qn `X.y`); registering it here too minted a
            # SECOND node under a module-anchored qn for the same function.
            if cs.SEPARATOR_PROTOTYPE in member_text:
                continue
            # The whole-module export pass owns this expression. 'exports'
            # is not an additional property of the exported function.
            if member_text == f"{cs.JS_MODULE_KEYWORD}.{cs.JS_EXPORTS_KEYWORD}":
                continue

            function_name = member_text.split(cs.SEPARATOR_DOT)[-1]
            function_qn = self._resolve_member_expr_qn(
                member_expr, function_node, module_qn, function_name, lang_config
            )

            self._register_arrow_function(
                function_name,
                function_qn,
                function_node,
                module_qn,
                log_message,
                lang_config,
                language,
            )

    def _resolve_member_expr_qn(
        self,
        member_expr: ASTNode,
        function_node: ASTNode,
        module_qn: str,
        function_name: str,
        lang_config,
    ) -> str:
        if lang_config:
            function_qn = self._build_assignment_arrow_function_qualified_name(
                member_expr, function_node, module_qn, function_name, lang_config
            )
            if function_qn is not None:
                return function_qn
        return f"{module_qn}{cs.SEPARATOR_DOT}{function_name}"

    def _register_arrow_function(
        self,
        function_name: str,
        function_qn: str,
        function_node: ASTNode,
        module_qn: str,
        log_message: str,
        lang_config: LanguageSpec | None,
        language: cs.SupportedLanguage,
        object_member: bool = False,
    ) -> None:
        if self._span_claimed_for_qn(module_qn, function_node, function_qn):
            return
        # This pass runs after the class pass, so a same-named TS `type` or
        # `interface` is already registered; the function still takes the
        # plain name beside it (issue #2520).
        function_qn = self.function_registry.register_unique_qn(
            function_qn,
            function_node.start_point[0] + 1,
            function_node.start_point[1],
            kind=NodeType.FUNCTION,
        )
        function_props = module_function_props(
            function_qn,
            function_name,
            function_node,
            self._get_docstring(function_node, language),
            self.module_qn_to_file_path.get(module_qn),
            self.repo_path,
        )
        if object_member:
            self._mark_object_member(function_props, function_qn, function_node)

        logger.debug(log_message, function_name=function_name, function_qn=function_qn)
        self.ingestor.ensure_node_batch(cs.NodeLabel.FUNCTION, function_props)
        self.function_registry[function_qn] = NodeType.FUNCTION
        mark_js_ts_module_private(
            self.function_registry,
            function_qn,
            function_props.get(cs.KEY_IS_EXPORTED) is not False,
            language,
        )
        self.simple_name_lookup[function_name].add(function_qn)
        self._claim_function_span(
            module_qn, function_node, cs.NodeLabel.FUNCTION.value, function_qn
        )
        # An assignment function nested inside another function takes its lexical
        # parent, not the module (else module-parented duplicates of
        # correctly-parented nodes on thrift lib/js).
        fallback_label, fallback_qn = self._lexical_defines_fallback(
            function_node, function_qn, module_qn, lang_config, language
        )
        if fallback_label is not None and fallback_qn is not None:
            self._emit_or_defer_defines(
                fallback_label,
                fallback_qn,
                cs.NodeLabel.FUNCTION,
                function_qn,
                module_qn,
            )
        else:
            self.ingestor.ensure_relationship_batch(
                (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn),
                cs.RelationshipType.DEFINES,
                (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, function_qn),
            )

    def _mark_object_member(
        self, props: PropertyDict, qualified_name: str, func_node: ASTNode
    ) -> None:
        # The qn drops the object's own path (`{retry: {delay: () => 0}}` is
        # `<scope>.delay`), so by name alone it looks like a function the
        # scope declares. It is reached only through its object
        # (`options.retry.delay()`), so bare-name lookups must skip it (issue
        # #2435); the node property carries that to an incremental run's
        # rehydrated registry.
        props[cs.KEY_IS_OBJECT_MEMBER] = True
        self.function_registry.mark_object_member(qualified_name)
        mark_js_ts_object_binding(
            self.function_registry, props, qualified_name, func_node
        )

    def _is_export_inside_function(self, node: ASTNode) -> bool:
        return self._handler.is_export_inside_function(node)

    def _find_object_name_for_method(self, method_name_node: ASTNode) -> str | None:
        current = method_name_node.parent
        while current:
            if current.type == cs.TS_VARIABLE_DECLARATOR:
                name_node = current.child_by_field_name(cs.FIELD_NAME)
                if name_node and name_node.type == cs.TS_IDENTIFIER and name_node.text:
                    return str(safe_decode_text(name_node))
            elif current.type == cs.TS_ASSIGNMENT_EXPRESSION:
                left_child = current.child_by_field_name(cs.FIELD_LEFT)
                if (
                    left_child
                    and left_child.type == cs.TS_IDENTIFIER
                    and left_child.text
                ):
                    return str(safe_decode_text(left_child))
            current = current.parent
        return None

    def _build_assignment_arrow_function_qualified_name(
        self,
        member_expr: ASTNode,
        _arrow_function: ASTNode,
        module_qn: str,
        function_name: str,
        lang_config: LanguageSpec,
    ) -> str | None:
        current = member_expr.parent
        if current and current.type == cs.TS_ASSIGNMENT_EXPRESSION:
            current = current.parent

        skip_types = (cs.TS_EXPRESSION_STATEMENT, cs.TS_STATEMENT_BLOCK)
        path_parts = self._js_collect_ancestor_path_parts(
            current, lang_config, skip_types
        )
        return self._js_format_qualified_name(module_qn, path_parts, function_name)

    def _js_collect_ancestor_path_parts(
        self,
        start_node: ASTNode | None,
        lang_config: LanguageSpec,
        skip_types: tuple[str, ...],
    ) -> list[str]:
        path_parts: list[str] = []
        current = start_node

        while current and current.type not in lang_config.module_node_types:
            if current.type in skip_types:
                current = current.parent
                continue

            if name := self._js_extract_ancestor_name(current, lang_config):
                path_parts.append(name)

            current = current.parent

        path_parts.reverse()
        return path_parts

    def _js_extract_ancestor_name(
        self, node: ASTNode, lang_config: LanguageSpec
    ) -> str | None:
        naming_types = (
            *lang_config.function_node_types,
            *lang_config.class_node_types,
            cs.TS_METHOD_DEFINITION,
        )
        if node.type not in naming_types:
            return None

        if bound := named_expression_binding(node):
            return bound
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        if name_node and name_node.text:
            return safe_decode_text(name_node)
        return self._js_nameless_binding_name(node)

    def _js_nameless_binding_name(self, node: ASTNode) -> str | None:
        # An arrow/function-expression has no `name` field; its effective name is
        # the binding it is assigned to (const Cmp = () => {}), the object key it is
        # a value of, or the lhs of an assignment. Recovering it keeps a callback
        # under its arrow-const component (module.Cmp.onSuccess), consistent with the
        # call pass, instead of collapsing to module.onSuccess and dangling.
        # The value-bound forms (`const f = () => ...` declarator and a class
        # field `create = (s) => ...`), including through paren/cast wrappers
        # (`create = ((s) => ...) as Create`), share the call pass's helper so a
        # callback in the arrow body attributes to `scope.create.cb` in lock-step
        # with the caller qn; without this a class arrow-property factory drops
        # the property scope and its callbacks report dead.
        if name := arrow_binding_name(node):
            return name
        parent = node.parent
        if parent is None:
            return None
        if parent.type == cs.TS_PAIR:
            binding = parent.child_by_field_name(cs.FIELD_KEY)
        elif parent.type == cs.TS_ASSIGNMENT_EXPRESSION:
            binding = parent.child_by_field_name(cs.FIELD_LEFT)
        else:
            return None
        if binding is None or binding.type not in (
            cs.TS_IDENTIFIER,
            cs.TS_PROPERTY_IDENTIFIER,
        ):
            return None
        return safe_decode_text(binding) if binding.text else None

    def _js_format_qualified_name(
        self, module_qn: str, path_parts: list[str], final_name: str
    ) -> str:
        if path_parts:
            return f"{module_qn}{cs.SEPARATOR_DOT}{cs.SEPARATOR_DOT.join(path_parts)}{cs.SEPARATOR_DOT}{final_name}"
        return f"{module_qn}{cs.SEPARATOR_DOT}{final_name}"
