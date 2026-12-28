from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger
from tree_sitter import Node

from ... import constants as cs
from ... import logs as ls
from ...types_defs import FunctionRegistryTrieProtocol, TreeSitterNodeProtocol
from ..lua_frontend.bindings import LuaCall, selector
from ..utils import safe_decode_text
from . import utils as lua_utils

if TYPE_CHECKING:
    from ..import_processor import ImportProcessor


def _lua_method_index_names(
    index_expr: TreeSitterNodeProtocol,
) -> tuple[str | None, str | None]:
    # `Class:method(...)` / `Class.func(...)`: the first identifier names the
    # class, the last the method.
    class_name: str | None = None
    method_name: str | None = None
    for child in index_expr.children:
        if child.type != cs.TS_LUA_IDENTIFIER:
            continue
        if class_name is None:
            class_name = safe_decode_text(child)
        else:
            method_name = safe_decode_text(child)
    return class_name, method_name


class LuaTypeInferenceEngine:
    __slots__ = (
        "import_processor",
        "function_registry",
        "project_name",
        "method_return_types",
    )

    def __init__(
        self,
        import_processor: ImportProcessor,
        function_registry: FunctionRegistryTrieProtocol,
        project_name: str,
        method_return_types: dict[str, str],
    ):
        self.import_processor = import_processor
        self.function_registry = function_registry
        self.project_name = project_name
        self.method_return_types = method_return_types

    def build_local_variable_type_map(
        self, caller_node: TreeSitterNodeProtocol, module_qn: str
    ) -> dict[str, str]:
        local_var_types: dict[str, str] = {}
        # Seeded before the walk, as Python and Rust seed their own `self`
        # from the enclosing class: `self` inside `function T:m()` is a T.
        # A `local self = ...` in the body is met later and wins.
        if isinstance(caller_node, Node) and (
            owner := lua_utils.method_self_owner(caller_node)
        ):
            local_var_types[cs.KEYWORD_SELF] = f"{module_qn}{cs.SEPARATOR_DOT}{owner}"
        stack: list[TreeSitterNodeProtocol] = [caller_node]

        while stack:
            current = stack.pop()
            if current.type == cs.TS_LUA_VARIABLE_DECLARATION:
                self._process_variable_declaration(current, module_qn, local_var_types)
            stack.extend(reversed(current.children))

        logger.debug(
            "Built Lua variable type map with {count} variables",
            count=len(local_var_types),
        )
        return local_var_types

    def annotated_call(self, module: str, call: Node) -> LuaCall | None:
        bindings = self.import_processor.lua_lsp
        if not bindings.facts:
            return None
        index = call.child_by_field_name(cs.FIELD_NAME)
        if not index or not (token := selector(index)):
            return None
        if result := bindings.call(module, token):
            return result
        # A type can be known even when the method is assigned as a function
        # value and its definition range is not a function declaration.
        receiver = selector(index.child_by_field_name(cs.TS_LUA_FIELD_TABLE))
        if not receiver or not (owner := bindings.expression_type(module, receiver)):
            return None
        if not (member := safe_decode_text(token)):
            return None
        separator = (
            cs.LUA_METHOD_SEPARATOR
            if index.type == cs.TS_LUA_METHOD_INDEX_EXPRESSION
            else cs.LUA_FIELD_SEPARATOR
        )
        for qn in lua_utils.member_spellings(owner, member, separator):
            if qn in self.function_registry:
                return LuaCall((self.function_registry[qn], qn))
        return None

    def _process_variable_declaration(
        self,
        decl_node: TreeSitterNodeProtocol,
        module_qn: str,
        local_var_types: dict[str, str],
    ) -> None:
        assignment = next(
            (c for c in decl_node.children if c.type == cs.TS_LUA_ASSIGNMENT_STATEMENT),
            None,
        )
        if not assignment:
            return

        var_names = self._extract_var_names(assignment)
        values = self._assignment_values(assignment)

        for i, var_name in enumerate(var_names):
            if i >= len(values):
                break
            if var_type := self.call_result_type(values[i], module_qn, local_var_types):
                local_var_types[var_name] = var_type
                logger.debug(
                    "Inferred Lua variable: {var_name} -> {var_type}",
                    var_name=var_name,
                    var_type=var_type,
                )

    def _extract_var_names(self, assignment: TreeSitterNodeProtocol) -> list[str]:
        names: list[str] = []
        for child in assignment.children:
            if child.type != cs.TS_LUA_VARIABLE_LIST:
                continue
            for var_node in child.children:
                if var_node.type == cs.TS_LUA_IDENTIFIER:
                    if decoded := safe_decode_text(var_node):
                        names.append(decoded)
        return names

    def _assignment_values(
        self, assignment: TreeSitterNodeProtocol
    ) -> list[TreeSitterNodeProtocol]:
        values: list[TreeSitterNodeProtocol] = []
        for child in assignment.children:
            if child.type != cs.TS_LUA_EXPRESSION_LIST:
                continue
            if isinstance(child, Node):
                # Keep non-call values in their slots: in x, y = 0, make()
                # the factory types y.
                values.extend(child.children_by_field_name(cs.FIELD_VALUE))
            else:
                values.extend(
                    expr
                    for expr in child.children
                    if expr.type == cs.TS_LUA_FUNCTION_CALL
                )
        return values

    def _resolve_factory_owner(self, owner: str | None) -> str | None:
        if not owner:
            return None
        if returned := self.import_processor.lua_returned_tables.get(owner):
            return f"{owner}{cs.SEPARATOR_DOT}{returned}"
        return owner

    def _resolve_factory_function(
        self, func_qn: str, seen: frozenset[str] = frozenset()
    ) -> str | None:
        if func_qn in seen:
            return None
        if direct := self.method_return_types.get(func_qn):
            return self._resolve_factory_owner(direct)
        delegate = self.import_processor.lua_factory_delegates.get(func_qn)
        if delegate is None:
            return None
        owner_raw, separator = delegate
        table = self._resolve_factory_owner(owner_raw)
        if not table:
            return None
        next_seen = seen | {func_qn}
        for candidate in lua_utils.member_spellings(
            table, cs.LUA_CONSTRUCTOR, separator
        ):
            if candidate in self.function_registry:
                if candidate in next_seen:
                    return None
                # Prefer the delegated constructor's recorded result over its
                # receiver table (Codex P2, #4080).
                if resolved := self._resolve_factory_function(candidate, next_seen):
                    return resolved
                return table
        return table

    def _resolve_table_factory(
        self, table: str, member: str, separator: str
    ) -> str | None:
        for candidate in lua_utils.member_spellings(table, member, separator):
            if candidate in self.function_registry:
                return self._resolve_factory_function(candidate)
        return None

    def _factory_result(self, node: Node, module_qn: str) -> str | None:
        callee = node.child_by_field_name(cs.FIELD_NAME)
        if callee is None:
            return None
        if callee.type == cs.TS_LUA_IDENTIFIER:
            name = safe_decode_text(callee)
            if not name or lua_utils.is_local_value(callee):
                return None
            return self._resolve_factory_function(
                f"{module_qn}{cs.SEPARATOR_DOT}{name}"
            )
        if not (name := lua_utils.table_call_name(callee)):
            return None
        if not (parts := lua_utils.split_member_call(name)):
            return None
        alias, separator, member = parts
        if lua_utils.rebinds_locally(callee, alias):
            return None
        local_table = f"{module_qn}{cs.SEPARATOR_DOT}{alias}"
        if result := self._resolve_table_factory(local_table, member, separator):
            return result
        imported = self.import_processor.import_mapping.get(module_qn, {}).get(alias)
        if not imported:
            return None
        table_name = self.import_processor.lua_returned_tables.get(imported, alias)
        return self._resolve_table_factory(
            f"{imported}{cs.SEPARATOR_DOT}{table_name}", member, separator
        )

    def known_call_result_type(
        self,
        value_node: Node,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
    ) -> str | None:
        """Only an established return type (proven factory or `setmetatable`).

        Inline chains like `T:pick():run()` must not fall back to assuming
        every method on `T` returns `T` (Greptile P1, #4080).
        """
        if value_node.type != cs.TS_LUA_FUNCTION_CALL:
            return None
        if factory := self._factory_result(value_node, module_qn):
            return factory
        callee = value_node.child_by_field_name(cs.FIELD_NAME)
        if (
            callee is not None
            and callee.type == cs.TS_LUA_IDENTIFIER
            and safe_decode_text(callee) == cs.LUA_SETMETATABLE
        ):
            return self._infer_from_setmetatable(
                value_node, module_qn, local_var_types or {}
            )
        return None

    def call_result_type(
        self,
        value_node: TreeSitterNodeProtocol,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
    ) -> str | None:
        if value_node.type != cs.TS_LUA_FUNCTION_CALL:
            return None
        if isinstance(value_node, Node) and (
            factory := self._factory_result(value_node, module_qn)
        ):
            return factory
        for child in value_node.children:
            match child.type:
                case cs.TS_LUA_METHOD_INDEX_EXPRESSION:
                    class_qn = self._infer_from_method_call(child, module_qn)
                case cs.TS_DOT_INDEX_EXPRESSION:
                    class_qn = self._infer_from_constructor_call(child, module_qn)
                case cs.TS_LUA_IDENTIFIER if safe_decode_text(
                    child
                ) == cs.LUA_SETMETATABLE and isinstance(value_node, Node):
                    class_qn = self._infer_from_setmetatable(
                        value_node, module_qn, local_var_types or {}
                    )
                case _:
                    continue
            if class_qn:
                return class_qn
        return None

    def _infer_from_method_call(
        self, index_expr: TreeSitterNodeProtocol, module_qn: str
    ) -> str | None:
        class_name, method_name = _lua_method_index_names(index_expr)
        if not (class_name and method_name):
            return None
        if class_qn := self._resolve_lua_class_name(class_name, module_qn):
            logger.debug(
                ls.LUA_TYPE_INFERENCE_RETURN,
                class_name=class_name,
                method_name=method_name,
                class_qn=class_qn,
            )
            return class_qn
        return None

    def _infer_from_constructor_call(
        self, index_expr: TreeSitterNodeProtocol, module_qn: str
    ) -> str | None:
        # `T.new(...)` builds a T exactly as `T:new(...)` does, but a dot call
        # is also how a plain function table (`util.split(s)`) is used. So it
        # types its result only when the callee is T's own member and T is a
        # class, i.e. declares colon-methods an instance could call.
        class_name, func_name = _lua_method_index_names(index_expr)
        if not (class_name and func_name):
            return None
        class_qn = self._resolve_lua_class_name(class_name, module_qn)
        if class_qn is None or not (
            self._has_colon_methods(class_qn) or self._has_parent(class_qn)
        ):
            return None
        if not any(
            qn in self.function_registry
            for qn in lua_utils.member_spellings(class_qn, func_name)
        ):
            return None
        logger.debug(
            ls.LUA_TYPE_INFERENCE_RETURN,
            class_name=class_name,
            method_name=func_name,
            class_qn=class_qn,
        )
        return class_qn

    def _infer_from_setmetatable(
        self, call_node: Node, module_qn: str, local_var_types: dict[str, str]
    ) -> str | None:
        # `setmetatable(obj, T)` returns `obj` with T's methods behind it. The
        # PIL constructor `function T:new(o) ... setmetatable(o, self)` names
        # T through `self`, typed already when the walk reaches this call.
        arguments = call_node.child_by_field_name(cs.FIELD_ARGUMENTS)
        if arguments is None or len(arguments.named_children) != 2:
            return None
        metatable = arguments.named_children[1]
        if metatable.type != cs.TS_LUA_IDENTIFIER:
            return None
        name = safe_decode_text(metatable)
        if not name:
            return None
        if name == cs.KEYWORD_SELF:
            return local_var_types.get(name)
        if class_qn := self._resolve_lua_class_name(name, module_qn):
            return class_qn
        # A metatable IS the type, so a table whose members are all
        # dot-defined (`function T.push(self, v)`) qualifies too.
        table_qn = f"{module_qn}{cs.SEPARATOR_DOT}{name}"
        return table_qn if self.function_registry.has_prefix(table_qn) else None

    def _has_parent(self, owner: str) -> bool:
        module, _, table = owner.rpartition(cs.SEPARATOR_DOT)
        return table in self.import_processor.lua_table_parents.get(module, {})

    def _has_colon_methods(self, table_qn: str) -> bool:
        # `function T:m()` registers `T:m` as ONE qn segment, beside `T` in
        # the registry trie rather than under it, so a prefix search on `T`
        # never sees it; search T's parent and match the colon prefix.
        parent_qn = table_qn.rpartition(cs.SEPARATOR_DOT)[0]
        method_prefix = f"{table_qn}{cs.LUA_METHOD_SEPARATOR}"
        return any(
            qn.startswith(method_prefix)
            for qn, _ in self.function_registry.find_with_prefix(parent_qn)
        )

    def _resolve_lua_class_name(self, class_name: str, module_qn: str) -> str | None:
        if module_qn in self.import_processor.import_mapping:
            import_map = self.import_processor.import_mapping[module_qn]
            if class_name in import_map:
                imported_qn = import_map[class_name]
                table = self.import_processor.lua_returned_tables.get(
                    imported_qn, class_name
                )
                return f"{imported_qn}{cs.SEPARATOR_DOT}{table}"

        local_class_qn = f"{module_qn}{cs.SEPARATOR_DOT}{class_name}"
        if local_class_qn in self.function_registry or self._has_parent(local_class_qn):
            return local_class_qn

        return local_class_qn if self._has_colon_methods(local_class_qn) else None
