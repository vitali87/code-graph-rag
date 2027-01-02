from __future__ import annotations

import re
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

from loguru import logger
from tree_sitter import Node

from ... import constants as cs
from ...types_defs import FunctionRegistryTrieProtocol, NodeType, SimpleNameLookup
from ...utils import qn_markers
from ..enum_variants import declared_variants, is_python_enum
from ..import_processor import ImportProcessor
from ..utils import follow_reexports, module_qn_for_entity, safe_decode_text
from .answers import Answers
from .utils import (
    assignment_scope,
    class_object_target,
    module_assigns_name,
    resolve_class_name,
    resolve_dotted_class,
)

# An inline receiver is handed to the expression rules only when its text can
# be one: an operator, `or`/`and`, or a conditional. Everything else keeps the
# cheaper string paths. The length cap keeps a generated one-liner from being
# parsed on every call it makes.
# Keywords are matched as tokens so a receiver split across lines
# (`(a\n    or b)`) is seen; operators come from the dunder table itself so
# none can be forgotten (`<<` and `>>` were).
_INLINE_KEYWORD_RE = re.compile(r"\b(?:or|and|if)\b")
_INLINE_OPERATOR_TOKENS = tuple(cs.PY_BINARY_OPERATOR_DUNDERS)
_INLINE_EXPRESSION_NODE_TYPES = frozenset(
    {
        cs.TS_PY_BOOLEAN_OPERATOR,
        cs.TS_PY_CONDITIONAL_EXPRESSION,
        cs.TS_PY_BINARY_OPERATOR,
    }
)
_MAX_INLINE_EXPRESSION_CHARS = 512
# The call resolver asks this engine to type a chained receiver whatever the
# caller's language; only a Python module's chain is typed by Python's rules.
_PY_MODULE_SUFFIXES = frozenset((*cs.PY_EXTENSIONS, cs.EXT_IPYNB))
_HOP_SEPARATOR = f"{cs.CHAR_PAREN_CLOSE}{cs.SEPARATOR_DOT}"
# A `yield` inside these belongs to another callable.
_OWN_SCOPE_BOUNDARIES = frozenset(
    {cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_LAMBDA, cs.TS_PY_CLASS_DEFINITION}
)

if TYPE_CHECKING:
    from pathlib import Path

    from ..factory import ASTCacheProtocol
    from .variable_analyzer import _Alias

    # A plain class, not a Protocol: a protocol's stub methods count as
    # abstract, and this base sits ahead of the mixins that implement them in
    # the engine's MRO. It exists for the checker only.
    class _ExpressionAnalyzerDeps:
        def _analyze_self_assignments(
            self, node: Node, local_var_types: dict[str, str], module_qn: str
        ) -> None: ...

        def build_local_variable_type_map(
            self, caller_node: Node, module_qn: str, class_context: str | None = None
        ) -> dict[str, str]: ...

        def _parameter_call_type(
            self, call: Node, callee: str, module_qn: str
        ) -> str | None: ...

        def _find_method_ast_node(self, method_qn: str) -> Node | None: ...

        def _inherited_return_type(self, requested: str) -> str | None: ...

        def _find_function_ast_node(self, fn_qn: str) -> Node | None: ...

        def shadowed_import_names(
            self, caller: Node, module_qn: str
        ) -> frozenset[str]: ...

        def shadowed_local_names(
            self, caller: Node, module_qn: str
        ) -> frozenset[str]: ...

        def own_class_rebinds_import(
            self, module_qn: str, name: str, scope: Node | None = None
        ) -> bool: ...

        def _analyze_method_return_statements(
            self, method_node: Node, method_qn: str, module_qn: str | None = None
        ) -> str | None: ...

        def locally_bound_names(
            self, caller: Node, module_qn: str
        ) -> frozenset[str]: ...

        def is_name_shadowed_at(
            self, node: Node, name: str, module_qn: str
        ) -> bool: ...

        def _get_mro(self, class_qn: str) -> list[str]: ...

        def _find_class_node(self, class_qn: str) -> Node | None: ...

        def _get_assignment_alias(self, right: Node) -> _Alias | None: ...

        def _get_alias_type(
            self, alias: _Alias, local_var_types: dict[str, str], module_qn: str
        ) -> str | None: ...

    _ExprBase: type = _ExpressionAnalyzerDeps
else:
    _ExprBase = object


class PythonExpressionAnalyzerMixin(_ExprBase):
    __slots__ = ()
    import_processor: ImportProcessor
    function_registry: FunctionRegistryTrieProtocol
    simple_name_lookup: SimpleNameLookup
    module_qn_to_file_path: dict[str, Path]
    ast_cache: ASTCacheProtocol

    _enum_members: dict[str, frozenset[str]]
    _answers: Answers

    def enum_class(self, owner: Node, module_qn: str) -> str | None:
        name = safe_decode_text(owner)
        if not name:
            return None
        if cs.SEPARATOR_DOT in name:
            qn = resolve_dotted_class(
                name, module_qn, self.import_processor, self.function_registry
            )
        else:
            if (
                name not in self.import_processor.import_mapping.get(module_qn, {})
                and self.function_registry.get(module_qn + cs.SEPARATOR_DOT + name)
                != NodeType.CLASS
            ):
                return None
            qn = self._resolve_class_name(name, module_qn)
        if not qn or not is_python_enum(self._get_mro(qn)):
            return None
        head = name.partition(cs.SEPARATOR_DOT)[0]
        if self.is_name_shadowed_at(owner, head, module_qn):
            return None
        return qn

    def enum_member(self, node: Node, module_qn: str) -> tuple[str, bool] | None:
        """The enum and whether this is a member. A known enum with an
        unknown member must not fall through to a project-wide method guess.
        """
        if node.type == cs.TS_PY_ATTRIBUTE:
            owner = node.child_by_field_name(cs.FIELD_OBJECT)
        elif node.type == cs.TS_PY_SUBSCRIPT:
            owner = node.child_by_field_name(cs.FIELD_VALUE)
        else:
            return None
        if owner is None or owner.type not in (cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE):
            return None
        if not (qn := self.enum_class(owner, module_qn)):
            return None
        if node.type == cs.TS_PY_SUBSCRIPT:
            return qn, True
        member = node.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)
        if member is None:
            return qn, False
        if (members := self._enum_members.get(qn)) is None:
            if (definition := self._find_class_node(qn)) is None:
                return qn, False
            origin = (
                module_qn_for_entity(qn, self.module_qn_to_file_path)
                or qn.rpartition(cs.SEPARATOR_DOT)[0]
            )
            members = self._enum_members[qn] = frozenset(
                v.name
                for v in declared_variants(
                    definition,
                    cs.SupportedLanguage.PYTHON,
                    self.import_processor.import_mapping.get(origin),
                )
            )
        return qn, safe_decode_text(member) in members

    def _infer_type_from_expression(
        self, node: Node, module_qn: str, scope: Node | None = None
    ) -> str | None:
        # `scope`: where the expression is read, whose enclosing defs decide
        # which names are locals rather than the module's imports.
        if enum := self.enum_member(node, module_qn):
            return enum[0] if enum[1] else None
        if node.type == cs.TS_PY_CALL:
            return self._infer_call_expression_type(node, module_qn, scope)
        if node.type == cs.TS_PY_CONDITIONAL_EXPRESSION:
            # Only the value arms contribute a type to a field assigned here.
            values = [
                child for child in node.named_children if child.type != cs.TS_COMMENT
            ]
            if len(values) == 3 and values[0].type == values[2].type == cs.TS_PY_CALL:
                first = self._infer_call_expression_type(values[0], module_qn, scope)
                if first and first == self._infer_call_expression_type(
                    values[2], module_qn, scope
                ):
                    return first
        if node.type == cs.TS_PY_LIST_COMPREHENSION and (
            body_node := node.child_by_field_name(cs.TS_FIELD_BODY)
        ):
            return self._infer_type_from_expression(body_node, module_qn, scope)
        return None

    def _infer_call_expression_type(
        self, node: Node, module_qn: str, scope: Node | None = None
    ) -> str | None:
        func_node = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if (
            func_node
            and func_node.type == cs.TS_PY_IDENTIFIER
            and func_node.text is not None
            and (callee := safe_decode_text(func_node))
        ):
            if scope is not None and callee in self.shadowed_local_names(
                scope, module_qn
            ):
                return None
            if self._names_a_lone_class(callee, module_qn):
                return callee
            # A lowercase callee is a free-function factory: type from its
            # return (annotation first), so `self.widgets = load_widgets()`
            # seeds the attribute for methods that only read it.
            return self._infer_free_function_return_type(callee, module_qn)

        if (
            func_node
            and func_node.type == cs.TS_PY_ATTRIBUTE
            and (method_call_text := self._extract_full_method_call(func_node))
        ):
            if inferred := self._infer_method_call_return_type(
                method_call_text, module_qn, None, scope or node
            ):
                return inferred
            return self._attribute_constructor_type(
                method_call_text, module_qn, scope=scope
            )
        return None

    def imported_call_type(
        self,
        receiver: Node,
        module_qn: str,
        local_var_types: dict[str, str],
        import_at: Callable[[str], str | None],
    ) -> str | None:
        """Type the intermediate value in pkg.Request(...).prepare().

        `import_at`: what an import binds a name to where the call stands.
        """
        callee = receiver.child_by_field_name(cs.FIELD_FUNCTION)
        if callee is None or callee.type != cs.TS_PY_ATTRIBUTE:
            return None
        # Walk the callee alone. Dots and parentheses inside arguments,
        # including URLs, are never path segments or method calls.
        head = callee
        parts: list[str] = []
        while head.type == cs.TS_PY_ATTRIBUTE:
            parent = head.child_by_field_name(cs.FIELD_OBJECT)
            attr = safe_decode_text(head.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE))
            if parent is None or not attr or len(parts) >= cs.MAX_RECEIVER_CHAIN_HOPS:
                return None
            parts.append(attr)
            head = parent
        if (
            head.type != cs.TS_PY_IDENTIFIER
            or not (name := safe_decode_text(head))
            or name in local_var_types
            or name in self.shadowed_import_names(receiver, module_qn)
            or self.own_class_rebinds_import(module_qn, name, receiver)
            or (imported := import_at(name)) is None
        ):
            return None
        owner = follow_reexports(
            cs.SEPARATOR_DOT.join((imported, *reversed(parts))),
            self.import_processor.import_mapping,
            self.function_registry,
            self.import_processor.python_star_rules,
        )
        if self.function_registry.get(owner) == NodeType.CLASS:
            return owner
        if imported != self.import_processor.import_mapping[module_qn].get(name):
            return None
        # An imported function can also return an instance. Keep its
        # return type in the defining module's namespace.
        path = cs.SEPARATOR_DOT.join((name, *reversed(parts)))
        inferred = self._infer_method_call_return_type(
            path, module_qn, local_var_types, receiver
        )
        if inferred and self.function_registry.get(inferred) == NodeType.CLASS:
            return inferred
        return None

    def _attribute_constructor_type(
        self,
        method_call_text: str,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
        scope: Node | None = None,
    ) -> str | None:
        # alias.ClassName(...) is an attribute CONSTRUCTOR (pd.DataFrame,
        # genai.Client), not a method call: the variable's type is the dotted class
        # itself. Without this the receiver stays untyped, known-external suppression
        # cannot fire, and a later member call (df.apply) rebinds by bare name to an
        # unrelated first-party method. Mirrors the bare `ClassName(...)` heuristic.
        simple_name = method_call_text.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        if not simple_name or not simple_name[0].isupper():
            return None
        # A first-party class is stored by its qn: the raw `pkg.Client` names
        # no registry entry, so the receiver read as external and its calls
        # got no edge, and `pkg._client.Client` lacked the project prefix and
        # fell to the name-only fallback (issue #2558). A head the body binds
        # itself is a local, not the import, and keeps the text as written.
        head = method_call_text.partition(cs.SEPARATOR_DOT)[0]
        if (local_var_types and head in local_var_types) or not (
            class_qn := resolve_dotted_class(
                method_call_text,
                module_qn,
                self.import_processor,
                self.function_registry,
                self.own_class_rebinds_import(module_qn, head, scope),
            )
        ):
            return method_call_text
        # A local the type map holds no type for (an untyped parameter, a
        # self-assignment read without the map) is still not the import: the
        # defs enclosing `scope` say which heads are locals. Asked only once a
        # class resolved: walking their bindings for every call is costly.
        if scope is not None and head in self.shadowed_import_names(scope, module_qn):
            return method_call_text
        return class_qn

    def _infer_type_from_expression_simple(
        self, node: Node, module_qn: str
    ) -> str | None:
        if enum := self.enum_member(node, module_qn):
            return enum[0] if enum[1] else None
        if node.type == cs.TS_PY_CALL:
            func_node = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
            if (
                func_node
                and func_node.type == cs.TS_PY_IDENTIFIER
                and func_node.text is not None
                and (class_name := safe_decode_text(func_node))
                and self._names_a_lone_class(class_name, module_qn)
            ):
                return class_name

        elif node.type == cs.TS_PY_LIST_COMPREHENSION:
            if body_node := node.child_by_field_name(cs.TS_FIELD_BODY):
                return self._infer_type_from_expression_simple(body_node, module_qn)

        return None

    def _infer_type_from_expression_complex(
        self, node: Node, module_qn: str, local_var_types: dict[str, str]
    ) -> str | None:
        if node.type == cs.TS_PY_CALL:
            func_node = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
            if (
                func_node
                and func_node.type == cs.TS_PY_ATTRIBUTE
                and (method_call_text := self._extract_full_method_call(func_node))
            ):
                if inferred := self._infer_method_call_return_type(
                    method_call_text, module_qn, local_var_types, node
                ):
                    return inferred
                return self._attribute_constructor_type(
                    method_call_text, module_qn, local_var_types, scope=node
                )

            if (
                func_node
                and func_node.type == cs.TS_PY_IDENTIFIER
                and func_node.text is not None
                and (callee := safe_decode_text(func_node))
            ):
                if callee in local_var_types and (
                    result := self._parameter_call_type(node, callee, module_qn)
                ):
                    return result
                # `r = make_widget()`: type the local from the free-function
                # factory's return so the later `r.run()` does not fall back to
                # the bare-name trie.
                return self._infer_free_function_return_type(callee, module_qn)

        return None

    def _extract_full_method_call(self, attr_node: Node) -> str | None:
        return safe_decode_text(attr_node) if attr_node.text else None

    def _infer_method_call_return_type(
        self,
        method_call: str,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
        scope: Node | None = None,
    ) -> str | None:
        # `x = x.next()` types `x` from a text that asks for `x` again.
        texts = self._answers.texts
        text = f"{module_qn}:{method_call}"
        if text in texts:
            return None
        texts.add(text)
        try:
            return self._called_return_type(
                method_call, module_qn, local_var_types, scope
            )
        finally:
            texts.discard(text)

    def _called_return_type(
        self,
        method_call: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        scope: Node | None,
    ) -> str | None:
        if cs.SEPARATOR_DOT in method_call and self._is_method_chain(method_call):
            return self._infer_chained_call_return_type_fixed(
                method_call, module_qn, local_var_types
            )

        if (hop := self._called_chain_hop(method_call, module_qn)) is not None:
            # `new_box().with_(1)`: the hop is called too, so the suffix test
            # above (`a().b`) missed it, and the single-receiver path below
            # read `new_box()` as a class name. Every hop after the first was
            # lost (issue #2468).
            return self._infer_chained_call_return_type_fixed(
                hop, module_qn, local_var_types
            )

        if cs.SEPARATOR_DOT not in method_call and cs.CHAR_PAREN_OPEN in method_call:
            # A bare call as chain receiver (`get_resolver()._is_callback()`,
            # django) is a free-function factory or a constructor; type it from
            # the callee's return.
            callee = method_call.split(cs.CHAR_PAREN_OPEN, 1)[0].strip()
            if callee.isidentifier():
                return self._infer_free_function_return_type(callee, module_qn)
            return None

        head = method_call.partition(cs.SEPARATOR_DOT)[0]
        if head not in (local_var_types or {}) and (
            function := self._imported_module_function(method_call, module_qn, scope)
        ):
            return self._get_function_return_type_from_ast(function)

        return self._infer_method_return_type(method_call, module_qn, local_var_types)

    def _imported_module_function(
        self, call: str, module_qn: str, scope: Node | None
    ) -> str | None:
        # An imported module's free function is declared in that module,
        # where its return annotation must also be read (#3136).
        head, _, member = call.partition(cs.SEPARATOR_DOT)
        imports = self.import_processor.import_mapping
        owner = imports.get(module_qn, {}).get(head)
        if (
            not owner
            or not member.isidentifier()
            or owner not in self.module_qn_to_file_path
            or self.own_class_rebinds_import(module_qn, head, scope)
            or (
                scope is not None
                and head in self.shadowed_import_names(scope, module_qn)
            )
        ):
            return None
        qn = follow_reexports(
            f"{owner}{cs.SEPARATOR_DOT}{member}",
            imports,
            self.function_registry,
            self.import_processor.python_star_rules,
        )
        return qn if self.function_registry.get(qn) == NodeType.FUNCTION else None

    def _infer_free_function_return_type(
        self, callee: str, module_qn: str
    ) -> str | None:
        # Resolve a bare callee in the caller's scope only (same module, then
        # imports); Python scoping admits nothing else for a bare name, and a global
        # simple-name fallback would rebind common names. A CLASS callee is a
        # constructor: the returned type is the class itself.
        local_qn = f"{module_qn}{cs.SEPARATOR_DOT}{callee}"
        candidates = [local_qn]
        if imported := self.import_processor.import_mapping.get(module_qn, {}).get(
            callee
        ):
            # The import may name a package re-export hop (django's
            # `from django.urls import get_resolver`), not the definition.
            candidates.append(
                follow_reexports(
                    imported,
                    self.import_processor.import_mapping,
                    self.function_registry,
                    self.import_processor.python_star_rules,
                )
            )
        for qn in candidates:
            if (kinds := self._class_and_def_twins(qn)) is not None:
                return self._live_binding_type(qn, kinds)
            match self.function_registry.get(qn):
                case NodeType.CLASS:
                    return qn
                case NodeType.FUNCTION:
                    return self._get_function_return_type_from_ast(qn)
                case _:
                    continue
        return None

    def _names_a_lone_class(self, callee: str, module_qn: str) -> bool:
        # A capitalised callee is taken for a class, unless a same-named def
        # may be what runs instead; the twin path then decides (issue #2621).
        return callee[0].isupper() and (
            self._class_and_def_twins(f"{module_qn}{cs.SEPARATOR_DOT}{callee}") is None
        )

    def _class_and_def_twins(self, qn: str) -> dict[str, NodeType | None] | None:
        """The kind of each variant when a class and a def share `qn`."""
        variants = self.function_registry.variants(qn)
        if len(variants) < 2:
            return None
        kinds = {variant: self.function_registry.get(variant) for variant in variants}
        if NodeType.CLASS in kinds.values() and NodeType.FUNCTION in kinds.values():
            return kinds
        return None

    def _live_binding_type(
        self, qn: str, kinds: dict[str, NodeType | None]
    ) -> str | None:
        """The one type `name()` has under every binding a caller may see.

        A caller runs whichever definition the module bound last: the last
        unconditional one, or a conditional one written after it. Those must
        agree. A shim that returns the class it wraps types as nothing and
        does not disagree (issue #2621), but a def returning another class
        does, and picking either side bound `factory().m()` to a method that
        never runs (PR #2789 review). Disagreement leaves the receiver
        untyped rather than exactly wrong.
        """
        module_qn, _, name = qn.rpartition(cs.SEPARATOR_DOT)
        definitions = self._module_level_definitions(module_qn, name)
        unconditional = [
            index
            for index, (_, conditional) in enumerate(definitions)
            if not conditional
        ]
        live = definitions[unconditional[-1] :] if unconditional else definitions
        types: set[str] = set()
        for node, _ in live:
            if (variant := _variant_at(node, kinds)) is None:
                continue
            if kinds[variant] == NodeType.CLASS:
                types.add(variant)
            elif kinds[variant] == NodeType.FUNCTION and (
                returned := self._get_function_return_type_from_ast(variant, node)
            ):
                types.add(returned)
        return types.pop() if len(types) == 1 else None

    def _module_level_definitions(
        self, module_qn: str, name: str
    ) -> list[tuple[Node, bool]]:
        """Module-scope `class name` / `def name` nodes in source order, each
        with whether a branch, loop, `try` or `with` encloses it."""
        file_path = self.module_qn_to_file_path.get(module_qn)
        if not file_path or not (entry := self.ast_cache.load(file_path)):
            return []
        root_node, language = entry
        if language != cs.SupportedLanguage.PYTHON:
            return []
        found: list[tuple[Node, bool]] = []
        stack = [(child, False) for child in reversed(root_node.children)]
        while stack:
            node, conditional = stack.pop()
            definition = (
                node.child_by_field_name(cs.FIELD_DEFINITION)
                if node.type == cs.TS_PY_DECORATED_DEFINITION
                else node
            )
            if definition is not None and definition.type in (
                cs.TS_PY_CLASS_DEFINITION,
                cs.TS_PY_FUNCTION_DEFINITION,
            ):
                # A body is another scope: its definitions bind no module name.
                if (
                    safe_decode_text(definition.child_by_field_name(cs.FIELD_NAME))
                    == name
                ):
                    found.append((definition, conditional))
                continue
            stack.extend((child, True) for child in reversed(node.children))
        return found

    def _get_function_return_type_from_ast(
        self, fn_qn: str, fn_node: Node | None = None
    ) -> str | None:
        # `fn_node` is passed for an `@line` variant, whose qn names no
        # definition the by-name lookup can find.
        return self._answers.type_of(
            (cs.PyTypeQuestion.FUNCTION, fn_qn),
            partial(self._read_function_return_type, fn_qn, fn_node),
        )

    def _read_function_return_type(
        self, fn_qn: str, fn_node: Node | None
    ) -> str | None:
        fn_module_qn = fn_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        if fn_node is None:
            fn_node = self._find_function_ast_node(fn_qn)
        result = (
            self._analyze_method_return_statements(fn_node, fn_qn, fn_module_qn)
            if fn_node and not _is_coroutine_function(fn_node)
            else None
        )
        if result and cs.SEPARATOR_DOT not in result:
            # Resolve a bare class name in the FACTORY's module scope before it
            # crosses into a caller module where the class is not imported.
            result = self._resolve_class_name(result, fn_module_qn) or result
        return result

    def _is_method_chain(self, call_name: str) -> bool:
        return (
            cs.CHAR_PAREN_OPEN in call_name
            and cs.CHAR_PAREN_CLOSE in call_name
            and bool(re.search("\\)\\.[^)]*$", call_name))
        )

    def _called_chain_hop(self, method_call: str, module_qn: str) -> str | None:
        """`a().b(x)` -> `a().b`, when the called method hangs off a call."""
        # Each hop is typed from the one before, one level of recursion per
        # hop, so a generated chain past the cap stays untyped as the call
        # processor leaves it (#2262) instead of overflowing the stack.
        if method_call.count(_HOP_SEPARATOR) >= cs.MAX_RECEIVER_CHAIN_HOPS:
            return None
        callee = _called_callee(method_call)
        if callee is None or not self._is_method_chain(callee):
            return None
        path = self.module_qn_to_file_path.get(module_qn)
        if path is None or path.suffix not in _PY_MODULE_SUFFIXES:
            return None
        return callee

    def _infer_chained_call_return_type_fixed(
        self,
        call_name: str,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
    ) -> str | None:
        match = re.search("\\.([^.()]+)$", call_name)
        if not match:
            return None

        final_method = match[1]

        object_expr = call_name[: match.start()]

        object_type = self._infer_object_type_for_chained_call(
            object_expr, module_qn, local_var_types
        )
        if not object_type:
            return None

        full_object_type = (
            self._resolve_class_name(object_type, module_qn)
            if cs.SEPARATOR_DOT not in object_type
            else None
        ) or object_type

        method_qn = f"{full_object_type}{cs.SEPARATOR_DOT}{final_method}"
        return self._get_method_return_type_from_ast(method_qn)

    def _infer_object_type_for_chained_call(
        self,
        object_expr: str,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
    ) -> str | None:
        if (
            cs.CHAR_PAREN_OPEN not in object_expr
            and local_var_types
            and (var_type := local_var_types.get(object_expr))
        ):
            return var_type

        if cs.CHAR_PAREN_OPEN in object_expr and cs.CHAR_PAREN_CLOSE in object_expr:
            return self._infer_method_call_return_type(
                object_expr, module_qn, local_var_types
            )

        return None

    def _infer_expression_return_type(
        self,
        expression: str,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
    ) -> str | None:
        if (
            cs.CHAR_PAREN_OPEN not in expression
            and local_var_types
            and (var_type := local_var_types.get(expression))
        ):
            import_map = self.import_processor.import_mapping.get(module_qn, {})
            if resolved := import_map.get(var_type):
                return resolved
            return self._resolve_class_name(var_type, module_qn)

        if (
            inline := self._get_inline_expression_type(
                expression, module_qn, local_var_types
            )
        ) is not None:
            return inline
        return self._infer_method_call_return_type(
            expression, module_qn, local_var_types
        )

    def _get_inline_expression_type(
        self,
        expression: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> str | None:
        """The type of a receiver written inline: `(a / b).m()`, `(x or y).m()`.

        A receiver that never becomes a variable reaches call resolution as
        text, so the expression is parsed back and handed to the same rules a
        variable assigned from it would get (issue #1893, the call-site half
        of #1868): the leaf operands, Python's operator dispatch, the union
        of a conditional's branches. Anything that is not an operator,
        boolean or conditional expression is left to the method-call path.
        """
        # No local map is not a reason to skip: `(Factory() / Config()).run()`
        # types from its constructor leaves alone.
        if len(expression) > _MAX_INLINE_EXPRESSION_CHARS:
            return None
        if not (
            _INLINE_KEYWORD_RE.search(expression)
            or any(token in expression for token in _INLINE_OPERATOR_TOKENS)
        ):
            return None
        # Local import: parser_loader pulls in the language grammars.
        from ...parser_loader import load_parsers

        parsers, _ = load_parsers()
        try:
            tree = parsers[cs.SupportedLanguage.PYTHON].parse(expression.encode())
        except (KeyError, ValueError):
            return None
        node: Node | None = next(iter(tree.root_node.named_children), None)
        if node is not None and node.type == cs.TS_PY_EXPRESSION_STATEMENT:
            node = next(iter(node.named_children), None)
        while node is not None and node.type == cs.TS_PY_PARENTHESIZED_EXPRESSION:
            node = next(iter(node.named_children), None)
        if node is None or node.type not in _INLINE_EXPRESSION_NODE_TYPES:
            return None
        alias = self._get_assignment_alias(node)
        if alias is None:
            return None
        inferred = self._get_alias_type(alias, local_var_types or {}, module_qn)
        if not inferred:
            return None
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        if resolved := import_map.get(inferred):
            return resolved
        return self._resolve_class_name(inferred, module_qn) or inferred

    def _get_method_return_type_from_ast(self, method_qn: str) -> str | None:
        return self._answers.type_of(
            (cs.PyTypeQuestion.METHOD, method_qn),
            partial(self._read_method_return_type, method_qn),
        )

    def _read_method_return_type(self, method_qn: str) -> str | None:
        method_node = self._find_method_ast_node(method_qn)
        result = (
            self._analyze_method_return_statements(method_node, method_qn)
            if method_node and not _is_coroutine_function(method_node)
            else None
        )
        if method_node is None:
            result = self._inherited_return_type(method_qn)
        if result and cs.SEPARATOR_DOT not in result:
            # A bare name is the one the method's own module sees. The next hop
            # reads it in the caller's, where it may not be imported and a
            # same-named class elsewhere can answer instead.
            declaring_module = method_qn.rsplit(cs.SEPARATOR_DOT, 2)[0]
            result = self._resolve_class_name(result, declaring_module) or result
        return result

    def _infer_method_return_type(
        self,
        method_call: str,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
    ) -> str | None:
        try:
            # Keep a known receiver even when its base declares the method.
            # The cache key then distinguishes sibling subclasses (#3099).
            obj, _, method = method_call.rpartition(cs.SEPARATOR_DOT)
            if obj.isidentifier():
                receiver = (local_var_types or {}).get(obj, obj)
                owner = self._class_called(receiver, module_qn)
                if self.function_registry.get(owner) == NodeType.CLASS:
                    leaf = method.partition(cs.CHAR_PAREN_OPEN)[0]
                    return self._get_method_return_type_from_ast(
                        f"{owner}{cs.SEPARATOR_DOT}{leaf}"
                    )
            method_qn = self._resolve_method_qualified_name(
                method_call, module_qn, local_var_types
            )
            return (
                self._get_method_return_type_from_ast(method_qn) if method_qn else None
            )
        except Exception as e:
            logger.debug(
                "Failed to infer return type for {method}: {error}",
                method=method_call,
                error=e,
            )
            return None

    def _class_called(self, name: str, module_qn: str) -> str:
        """The qualified name of the class `name` is in this module, whose own
        `class Query(Query)` replaces the `Query` it imported."""
        if cs.SEPARATOR_DOT in name:
            return name
        local = f"{module_qn}{cs.SEPARATOR_DOT}{name}"
        if self.function_registry.get(local) == NodeType.CLASS:
            return local
        return self.import_processor.import_mapping.get(module_qn, {}).get(name, local)

    def _resolve_method_qualified_name(
        self,
        method_call: str,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
    ) -> str | None:
        if cs.SEPARATOR_DOT not in method_call:
            return None

        parts = method_call.split(cs.SEPARATOR_DOT)
        if len(parts) < 2:
            return None

        if len(parts) == 2:
            class_name, method_name_with_args = parts

            method_name = (
                method_name_with_args.split(cs.CHAR_PAREN_OPEN)[0]
                if cs.CHAR_PAREN_OPEN in method_name_with_args
                else method_name_with_args
            )

            if local_var_types and (var_type := local_var_types.get(class_name)):
                return self._resolve_class_method(var_type, method_name, module_qn)

            return self._resolve_class_method(class_name, method_name, module_qn)

        if parts[0] == cs.PY_KEYWORD_SELF:
            attribute_name = parts[1]
            method_name = parts[-1]

            if attribute_type := self._infer_attribute_type(attribute_name, module_qn):
                return self._resolve_class_method(
                    attribute_type, method_name, module_qn
                )

        potential_class = parts[-2]
        method_name = parts[-1]
        return self._resolve_class_method(potential_class, method_name, module_qn)

    def _is_defined_in_module(self, name: str, module_qn: str) -> bool:
        if f"{module_qn}{cs.SEPARATOR_DOT}{name}" in self.function_registry:
            return True
        file_path = self.module_qn_to_file_path.get(module_qn)
        if not file_path or not (entry := self.ast_cache.load(file_path)):
            return False
        root_node, language = entry
        return language == cs.SupportedLanguage.PYTHON and module_assigns_name(
            root_node, name
        )

    def _resolve_class_method(
        self, class_name: str, method_name: str, module_qn: str
    ) -> str | None:
        if "[" in class_name:
            imports = self.import_processor.import_mapping.get(module_qn, {})
            if target := class_object_target(
                class_name,
                imports,
                is_defined=lambda name: self._is_defined_in_module(name, module_qn),
            ):
                class_name = target
        # A receiver typed with a full class qn (`self`, seeded from the
        # enclosing class, issue #1901) is looked up as it is; a bare name
        # goes through the module, the imports and the simple-name index.
        if cs.SEPARATOR_DOT in class_name and (
            result := self._try_resolve_method(class_name, method_name)
        ):
            return result
        local_class_qn = f"{module_qn}{cs.SEPARATOR_DOT}{class_name}"
        if result := self._try_resolve_method(local_class_qn, method_name):
            return result

        import_mapping = self.import_processor.import_mapping.get(module_qn, {})
        if (imported_class_qn := import_mapping.get(class_name)) and (
            result := self._try_resolve_method(imported_class_qn, method_name)
        ):
            return result

        # In one order, so that two classes of one name give the same answer
        # in every run: the lookup holds a set, and Python orders one of
        # strings anew in each process.
        for qn in sorted(self.simple_name_lookup.get(class_name, [])):
            if result := self._try_resolve_method(qn, method_name):
                logger.debug(
                    "Resolved {class_name}.{method_name} to {method_qn}",
                    class_name=class_name,
                    method_name=method_name,
                    method_qn=result,
                )
                return result

        return None

    def _try_resolve_method(self, class_qn: str, method_name: str) -> str | None:
        if self.function_registry.get(class_qn) != NodeType.CLASS:
            return None
        method_qn = f"{class_qn}{cs.SEPARATOR_DOT}{method_name}"
        if self.function_registry.get(method_qn) == NodeType.METHOD:
            return method_qn
        return None

    def _infer_attribute_type(self, attribute_name: str, module_qn: str) -> str | None:
        if result := self._try_infer_from_self_assignments(attribute_name, module_qn):
            return result

        class_name = (
            "".join(
                word.capitalize() for word in attribute_name.split(cs.CHAR_UNDERSCORE)
            )
            if cs.CHAR_UNDERSCORE in attribute_name
            else attribute_name.capitalize()
        )
        return self._find_class_in_scope(class_name, module_qn)

    def _try_infer_from_self_assignments(
        self, attribute_name: str, module_qn: str
    ) -> str | None:
        try:
            file_path = self.module_qn_to_file_path.get(module_qn)
            if not file_path or not (entry := self.ast_cache.load(file_path)):
                return None

            root_node, language = entry
            if language != cs.SupportedLanguage.PYTHON:
                return None

            instance_vars = self._answers.types_of(
                (cs.PyTypeQuestion.ASSIGNED, *assignment_scope(root_node, module_qn)),
                partial(self._read_self_assignments, root_node, module_qn),
            )
            return instance_vars.get(f"{cs.PY_SELF_PREFIX}{attribute_name}")

        except Exception as e:
            logger.debug(
                "Failed to analyze instance variables for {attr}: {error}",
                attr=attribute_name,
                error=e,
            )
            return None

    def _read_self_assignments(self, root: Node, module_qn: str) -> dict[str, str]:
        instance_vars: dict[str, str] = {}
        self._analyze_self_assignments(root, instance_vars, module_qn)
        return instance_vars

    def _find_class_in_scope(self, class_name: str, module_qn: str) -> str | None:
        local_class_qn = f"{module_qn}{cs.SEPARATOR_DOT}{class_name}"
        if self.function_registry.get(local_class_qn) == NodeType.CLASS:
            return class_name

        import_mapping = self.import_processor.import_mapping.get(module_qn, {})
        if (
            imported_qn := import_mapping.get(class_name)
        ) and self.function_registry.get(imported_qn) == NodeType.CLASS:
            return class_name

        if any(
            self.function_registry.get(qn) == NodeType.CLASS
            for qn in self.simple_name_lookup.get(class_name, [])
        ):
            return class_name

        return None

    def _resolve_class_name(self, class_name: str, module_qn: str) -> str | None:
        return resolve_class_name(
            class_name, module_qn, self.import_processor, self.function_registry
        )


def _is_coroutine_function(definition: Node) -> bool:
    """An `async def` that never yields: a call to it hands back a coroutine,
    not the value its annotation or its returns name (issue #2468). An async
    generator's annotation (`AsyncIterator[X]`) already names what a call
    gives, so it keeps it."""
    if not any(child.type == cs.TS_PY_ASYNC for child in definition.children):
        return False
    stack = list(definition.children)
    while stack:
        node = stack.pop()
        if node.type == cs.TS_PY_YIELD:
            return False
        if node.type not in _OWN_SCOPE_BOUNDARIES:
            stack.extend(node.children)
    return True


def _called_callee(text: str) -> str | None:
    """The callee of a call written as text (`a().b(x)` -> `a().b`), or
    ``None`` when the text does not end in that call's argument list."""
    text = text.rstrip()
    if not text.endswith(cs.CHAR_PAREN_CLOSE):
        return None
    depth = 0
    for index in range(len(text) - 1, -1, -1):
        if text[index] == cs.CHAR_PAREN_CLOSE:
            depth += 1
        elif text[index] == cs.CHAR_PAREN_OPEN:
            depth -= 1
            if depth == 0:
                return text[:index].rstrip() or None
    return None


def _variant_at(node: Node, kinds: dict[str, NodeType | None]) -> str | None:
    # A twin registered after the first carries its start line as `@line`;
    # the definition holding the plain name is the one no marker names.
    line = node.start_point[0] + 1
    plain = None
    for variant in kinds:
        marked = qn_markers.marker_line(variant)
        if marked == line:
            return variant
        if marked is None:
            plain = variant
    return plain
