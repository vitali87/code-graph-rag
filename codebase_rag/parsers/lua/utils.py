from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterator, Mapping
from functools import lru_cache
from types import MappingProxyType
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ..utils import contains_node, safe_decode_text, unparenthesized


def extract_assigned_name(
    target_node: Node, accepted_var_types: tuple[str, ...] = cs.LUA_DEFAULT_VAR_TYPES
) -> str | None:
    var_child = _assignment_target(target_node)
    if var_child is None or var_child.type not in accepted_var_types:
        return None
    if var_child.type == cs.TS_LUA_BRACKET_INDEX_EXPRESSION:
        return bracket_key_path(var_child)
    return safe_decode_text(var_child)


def _assignment_target(target_node: Node) -> Node | None:
    """The variable receiving a function value, table or require result."""
    current = target_node.parent
    while current is not None and current.type != cs.TS_LUA_ASSIGNMENT_STATEMENT:
        if current.type in (
            cs.TS_LUA_FUNCTION_DEFINITION,
            cs.TS_LUA_FUNCTION_DECLARATION,
        ):
            return None
        current = current.parent
    if current is None:
        return None
    for name, value in _name_value_pairs(current):
        if value is None:
            continue
        if unparenthesized(value) == target_node:
            return name
        # A require can be chained. A function passed to a call, however,
        # is not its result and cannot take the variable's name (#3326).
        if target_node.type != cs.TS_LUA_FUNCTION_DEFINITION and contains_node(
            value, target_node
        ):
            return name
    return None


def function_value_name(node: Node) -> str:
    """The same path for a function as a caller and as a lexical parent."""
    if field := field_function_path(node):
        return field[0]
    if name := extract_assigned_name(node, cs.LUA_NAMING_ASSIGNMENT_TARGETS):
        return name
    return anonymous_function_name(node)


def bracket_key_path(index_node: Node) -> str | None:
    """`t.key` for the target `t["key"]`: the same table slot, spelled the way
    the dotted form `t.key = function` names its function (issue #2578).

    None unless every bracketed key on the way is a string literal that is a
    Lua name. `t["lume.clamp"]` spelled `t.lume.clamp` would forge a nested
    table that does not exist, `t["has space"]` and `t["end"]` have no dotted
    spelling at all, and a computed `t[k]` names nothing; those functions
    keep the generated name every language gives a nameless function.
    """
    key = _string_literal_content(index_node.child_by_field_name(cs.FIELD_FIELD))
    if key is None or not _is_lua_name(key):
        return None
    owner = bracket_table_path(index_node)
    return f"{owner}{cs.SEPARATOR_DOT}{key}" if owner else None


def bracket_table_path(index_node: Node) -> str | None:
    """The table `t[...]` indexes, as a dotted path (`t`, `a.b`, and `t.k`
    for `t["k"][...]`), or None when no path spells it."""
    table = index_node.child_by_field_name(cs.TS_LUA_FIELD_TABLE)
    if table is None:
        return None
    match table.type:
        case cs.TS_LUA_BRACKET_INDEX_EXPRESSION:
            return bracket_key_path(table)
        case cs.TS_LUA_IDENTIFIER | cs.TS_DOT_INDEX_EXPRESSION:
            return safe_decode_text(table)
        case _:
            return None


def bracket_assignment_target(func_node: Node) -> Node | None:
    """The `t[...]` target when `func_node` IS the value assigned to it.

    Such a function has a node of its own even when `bracket_key_path` finds
    no name for it, so the call pass must credit its body's calls to it. A
    callback nested inside that value has its own generated name.
    """
    value = func_node
    while (
        value.parent is not None and value.parent.type == cs.TS_PARENTHESIZED_EXPRESSION
    ):
        value = value.parent
    if not _is_assigned_value(value):
        return None
    target = _assignment_target(func_node)
    if target is None or target.type != cs.TS_LUA_BRACKET_INDEX_EXPRESSION:
        return None
    return target


def is_module_return_value(func_node: Node) -> bool:
    """True when `func_node` is part of the value the chunk returns: the
    returned function itself, or an entry of a returned table at any depth.

    That value is what `require` hands the caller, so the function is the
    module's API (issue #2578). A function nested in such an entry's body
    is not part of the value; it exists only once the entry runs.
    """
    value = func_node
    while value.parent is not None and value.parent.type in _VALUE_PART_TYPES:
        value = value.parent
    return is_chunk_return_list(value.parent)


def called_closure(call: Node) -> Node | None:
    """The function `(function() ... end)()` runs where it is written."""
    callee = unparenthesized(call.child_by_field_name(cs.FIELD_NAME))
    if callee is not None and callee.type == cs.TS_LUA_FUNCTION_DEFINITION:
        return callee
    return None


def value_operands(node: Node) -> list[Node] | None:
    """The values a table or an `and`/`or` hands on, or None for any other
    value: `{ run = f, g }` holds `f` and `g`, and `cb or f` is either."""
    if node.type == cs.TS_LUA_TABLE_CONSTRUCTOR:
        return [
            value
            for field in node.named_children
            if (value := field.child_by_field_name(cs.FIELD_VALUE)) is not None
        ]
    if node.type == cs.TS_BINARY_EXPRESSION and any(
        child.type in cs.LUA_SHORT_CIRCUIT_OPERATORS for child in node.children
    ):
        return list(node.named_children)
    return None


def is_chunk_return_list(node: Node | None) -> bool:
    """True for the expression list of the chunk's own `return`: a `return`
    inside a function returns from that function, not from the module."""
    statement = node.parent if node is not None else None
    return (
        node is not None
        and node.type == cs.TS_LUA_EXPRESSION_LIST
        and statement is not None
        and statement.type == cs.TS_RETURN_STATEMENT
        and statement.parent is not None
        and statement.parent.type == cs.TS_LUA_CHUNK
    )


# What a function can sit in while still being part of the one value its
# statement produces: `{ f = <fn> }`, `{ sub = { <fn> } }`, `(<fn>)`.
_VALUE_PART_TYPES = frozenset(
    {cs.TS_LUA_FIELD, cs.TS_LUA_TABLE_CONSTRUCTOR, cs.TS_PARENTHESIZED_EXPRESSION}
)


def anonymous_function_name(func_node: Node) -> str:
    """The name the definition pass generates for a function nothing names."""
    row, col = func_node.start_point
    return f"{cs.PREFIX_ANONYMOUS}{row}{cs.CHAR_UNDERSCORE}{col}"


def _string_literal_content(node: Node | None) -> str | None:
    if node is None or node.type not in cs.LUA_STRING_TYPES:
        return None
    content = next(
        (c for c in node.named_children if c.type == cs.TS_LUA_STRING_CONTENT),
        None,
    )
    return safe_decode_text(content) if content is not None else None


def _is_lua_name(text: str) -> bool:
    # ASCII letters, digits and underscores, not starting with a digit: the
    # ASCII subset of a Python identifier is exactly a Lua name.
    return text.isascii() and text.isidentifier() and text not in cs.LUA_RESERVED_WORDS


def find_ancestor_statement(node: Node) -> Node | None:
    stmt = node.parent
    while stmt and not (
        stmt.type.endswith("statement")
        or stmt.type in {cs.TS_LUA_ASSIGNMENT_STATEMENT, "local_statement"}
    ):
        stmt = stmt.parent
    return stmt


def extract_pcall_second_identifier(call_node: Node) -> str | None:
    stmt = find_ancestor_statement(call_node)
    if not stmt:
        return None

    variable_list = next(
        (child for child in stmt.children if child.type == cs.TS_LUA_VARIABLE_LIST),
        None,
    )
    if not variable_list:
        return None

    names = []
    for i in range(variable_list.child_count):
        if variable_list.field_name_for_child(i) == cs.FIELD_NAME:
            name_node = variable_list.child(i)
            if name_node is not None and name_node.type == cs.TS_LUA_IDENTIFIER:
                if decoded := safe_decode_text(name_node):
                    names.append(decoded)

    return names[1] if len(names) >= 2 else None


def field_key_name(field: Node) -> str | None:
    """The key a table-constructor `field` binds: `f` in `f = ...`, `set` in
    `["set"] = ...`. None for a positional entry or a computed key.

    tree-sitter-lua exposes `k = v` and `[k] = v` alike as `name: identifier`;
    the opening bracket is what tells a computed key from a literal one
    (#1631 review), so a bracketed identifier is computed and names nothing.
    """
    key = field.child_by_field_name(cs.FIELD_NAME)
    if key is None:
        return None
    bracketed = bool(field.children) and field.children[0].type == "["
    if key.type == cs.TS_LUA_IDENTIFIER:
        return None if bracketed else safe_decode_text(key)
    return _string_literal_content(key)


def _constructor_members(table: Node, prefix: str) -> Iterator[tuple[str, Node]]:
    for field in table.named_children:
        if field.type == cs.TS_LUA_FIELD and (name := field_key_name(field)):
            if value := unparenthesized(field.child_by_field_name(cs.FIELD_VALUE)):
                yield f"{prefix}{name}", value


def _returned_members(statement: Node) -> Iterator[tuple[str, Node]]:
    for values in statement.named_children:
        if is_chunk_return_list(values) and values.named_children:
            table = unparenthesized(values.named_children[0])
            if table is not None and table.type == cs.TS_LUA_TABLE_CONSTRUCTOR:
                yield from _constructor_members(table, "")


def _statement_members(
    statement: Node, include_tables: bool
) -> Iterator[tuple[str, Node]]:
    if statement.type == cs.TS_LUA_FUNCTION_DECLARATION:
        target = statement.child_by_field_name(cs.FIELD_NAME)
        if target is not None and (name := table_call_name(target)):
            yield name.replace(cs.LUA_METHOD_SEPARATOR, cs.SEPARATOR_DOT), statement
    elif statement.type == cs.TS_RETURN_STATEMENT:
        yield from _returned_members(statement)
    else:
        for target, value in _assigned_pairs(statement):
            yield from _assigned_members(target, value, include_tables)


def member_statements(
    chunk: Node, *, include_tables: bool = False
) -> Iterator[list[tuple[str, Node]]]:
    """The table writes of each chunk-level statement, in source order.

    A statement evaluates all its values before it writes any target.
    """
    for statement in chunk.named_children:
        if members := list(_statement_members(statement, include_tables)):
            yield members


def module_members(
    chunk: Node, *, include_tables: bool = False
) -> Iterator[tuple[str, Node]]:
    """Chunk-level table writes in source order, including later replacements."""
    for members in member_statements(chunk, include_tables=include_tables):
        yield from members


def _metatable_args(call: Node) -> tuple[Node, Node] | None:
    if (
        call.type != cs.TS_LUA_FUNCTION_CALL
        or safe_decode_text(call.child_by_field_name(cs.FIELD_NAME))
        != cs.LUA_SETMETATABLE
    ):
        return None
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args and len(values := [c for c in args.named_children if not c.is_extra]) == 2:
        obj = unparenthesized(values[0])
        meta = unparenthesized(values[1])
        if obj is not None and meta is not None:
            return obj, meta
    return None


def is_unknown_result(value: Node | None) -> bool:
    """Whether a name was given what some call returns. `None` is a name past
    the last value written, which a call before it can fill:
    `local ok, lib = pcall(require, "lib")`."""
    return value is None or (
        value.type == cs.TS_LUA_FUNCTION_CALL and _metatable_args(value) is None
    )


def _table_name(node: Node) -> str | None:
    return safe_decode_text(node) if node.type == cs.TS_LUA_IDENTIFIER else None


def _metatable_assignments(chunk: Node) -> Iterator[tuple[str, Node | None]]:
    for statement in chunk.named_children:
        if cs.LUA_SETMETATABLE in _local_names(statement):
            # Anything later calls the chunk's replacement.
            break
        if (args := _metatable_args(statement)) and (name := _table_name(args[0])):
            yield name, statement
        for target, value in _assigned_pairs(statement):
            if name := _table_name(target):
                yield name, value


def _sets_self_metatable(call: Node | None) -> Node | None:
    """The table that `setmetatable(table, self)` makes an instance of self."""
    args = _metatable_args(call) if call is not None else None
    return args[0] if args and _table_name(args[1]) == cs.KEYWORD_SELF else None


def _returns_instance(statement: Node) -> bool:
    values = statement.named_children
    if not values or not values[0].named_children:
        return False
    result = unparenthesized(values[0].named_children[0])
    if result is None:
        return False
    if _metatable_args(result):
        return _sets_self_metatable(result) is not None
    previous = statement.prev_named_sibling
    while previous and (previous.is_extra or previous.type == "empty_statement"):
        previous = previous.prev_named_sibling
    table = _sets_self_metatable(previous)
    name = _table_name(result)
    return bool(name) and table is not None and _table_name(table) == name


def _returns_self_instance(method: Node) -> bool:
    # A direct return covers fallthrough. Every branch returning earlier
    # must also install self as the metatable. Ignore nested functions.
    body = method.child_by_field_name(cs.FIELD_BODY)
    if not body or not any(
        child.type == cs.TS_RETURN_STATEMENT for child in body.named_children
    ):
        return False
    stack = list(body.named_children)
    while stack:
        node = stack.pop()
        if node.type == cs.TS_RETURN_STATEMENT:
            if not _returns_instance(node):
                return False
        elif node.type not in cs.SPEC_LUA_FUNCTION_TYPES:
            stack.extend(node.named_children)
    return True


def _index_tables(chunk: Node) -> tuple[dict[str, str], dict[str, Node]]:
    """Each table's static `__index` table, and the chunk's methods by path."""
    indices: dict[str, str] = {}
    methods: dict[str, Node] = {}
    for key, value in module_members(chunk, include_tables=True):
        table, _, field = key.rpartition(cs.SEPARATOR_DOT)
        if not table:
            indices.pop(key, None)
        if table and field == cs.LUA_INDEX:
            indices.pop(table, None)
            if target := _table_name(value):
                indices[table] = target
        elif value.type == cs.TS_LUA_FUNCTION_DECLARATION:
            methods[key] = value
        else:
            methods.pop(key, None)
    return indices, methods


def _metatable_index(meta: Node, indices: dict[str, str]) -> str | None:
    if meta.type != cs.TS_LUA_TABLE_CONSTRUCTOR:
        return indices.get(_table_name(meta) or "")
    index = dict(_constructor_members(meta, "")).get(cs.LUA_INDEX)
    return _table_name(index) if index is not None else None


def _constructed_parent(
    call: Node, indices: dict[str, str], methods: dict[str, Node]
) -> str | None:
    """The parent of what `Class:new()` returns, when it returns an instance."""
    callee = call.child_by_field_name(cs.FIELD_NAME)
    if callee is None or callee.type != cs.TS_LUA_METHOD_INDEX_EXPRESSION:
        return None
    path = table_call_name(callee)
    if not path:
        return None
    method = methods.get(path.replace(cs.LUA_METHOD_SEPARATOR, cs.SEPARATOR_DOT))
    parent = indices.get(root_name(path))
    return parent if method and parent and _returns_self_instance(method) else None


def table_parents(chunk: Node) -> dict[str, str]:
    """Static table-valued __index chains. A function-valued index runs code."""
    indices, methods = _index_tables(chunk)
    parents: dict[str, str] = {}
    for name, value in _metatable_assignments(chunk):
        parents.pop(name, None)
        call = unparenthesized(value)
        if call is None or call.type != cs.TS_LUA_FUNCTION_CALL:
            continue
        if args := _metatable_args(call):
            parent = _metatable_index(args[1], indices)
            alias = _table_name(args[0])
        else:
            parent = _constructed_parent(call, indices, methods)
            alias = None
        if parent:
            parents[name] = parent
            parents[alias or name] = parent
    return parents


def _assigned_members(
    target: Node, raw: Node | None, include_tables: bool
) -> Iterator[tuple[str, Node]]:
    value = unparenthesized(raw)
    if value is None:
        return
    if target.type == cs.TS_LUA_IDENTIFIER:
        if not (name := safe_decode_text(target)):
            return
        if include_tables:
            yield name, value
        if value.type == cs.TS_LUA_TABLE_CONSTRUCTOR:
            yield from _constructor_members(value, f"{name}{cs.SEPARATOR_DOT}")
    elif target.type == cs.TS_LUA_BRACKET_INDEX_EXPRESSION:
        if key := bracket_key_path(target):
            yield key, value
    elif member := table_call_name(target):
        yield member, value


def field_function_path(func_node: Node) -> tuple[str, str] | None:
    """(`table.key` path, `key`) for a function that is a table field's value.

    Shared by the definition pass, which registers the node under the path,
    and the call pass, which must recover the same name or the body's calls
    are skipped or credited to the enclosing function (#1631 review). Nested
    constructors chain their keys (`M = { sub = { f = ... } }` gives
    `M.sub.f`); the outermost table takes the name its statement assigns it,
    through `extract_assigned_name`. A constructor with no assignment (a
    returned or passed table) names the function by its keys alone.

    None when the function is not a field value, when its key is positional
    or computed, or when any enclosing constructor sits in a positional or
    computed field: `{ { run = function() end } }` has no field `run` on the
    outer list, and inventing `list.run` brings back the `@line` collisions
    this exists to remove. The caller then falls back to the assignment form.
    """
    field = _field_valued_by(func_node)
    if field is None:
        return None
    key = field_key_name(field)
    if not key:
        return None
    parts = [key]
    table = field.parent
    while table is not None and table.type == cs.TS_LUA_TABLE_CONSTRUCTOR:
        enclosing = table.parent
        if enclosing is None or enclosing.type != cs.TS_LUA_FIELD:
            break
        outer_key = field_key_name(enclosing)
        if not outer_key:
            return None
        parts.insert(0, outer_key)
        table = enclosing.parent
    # The outermost constructor takes an owner only when it IS the value the
    # statement assigns: a direct child of the assignment's expression list.
    # `extract_assigned_name` accepts any descendant of a value, so a table
    # passed as an ARGUMENT (`local r = register({ f = ... })`) would take
    # `r`, which receives `register`'s return value and not the table, and
    # the function would carry a false identity `r.f` (#1750 review).
    if table is not None and _is_assigned_value(table):
        owner = extract_assigned_name(
            table, accepted_var_types=cs.LUA_NAMING_ASSIGNMENT_TARGETS
        )
        if owner:
            parts.insert(0, owner)
    return cs.SEPARATOR_DOT.join(parts), key


def _is_assigned_value(node: Node) -> bool:
    values = node.parent
    return (
        values is not None
        and values.type == cs.TS_LUA_EXPRESSION_LIST
        and values.parent is not None
        and values.parent.type == cs.TS_LUA_ASSIGNMENT_STATEMENT
    )


def is_field_value(func_node: Node) -> bool:
    """True when `func_node` is the value of a table-constructor field.

    The tri-state the callers need: `field_function_path` says None both for
    a function that is not a field value and for one whose field has no name
    (a computed `[k]` key, a positional entry, a nesting under either). Only
    the first may fall back to the enclosing assignment's name; the second
    is anonymous, and falling back named `{ [k] = function() end }` after the
    table it sits in (#1750 review).
    """
    return _field_valued_by(func_node) is not None


def _field_valued_by(func_node: Node) -> Node | None:
    """The table field whose value is `func_node`, seen through parentheses.

    `f = (function() end)` parses as field > parenthesized_expression >
    function_definition, so the field's value is the parentheses and not
    the function; without unwrapping, the function was not a field value
    and fell back to the assignment's name (CodeRabbit, #1750).
    """
    value: Node = func_node
    parent = value.parent
    while parent is not None and parent.type == cs.TS_PARENTHESIZED_EXPRESSION:
        value, parent = parent, parent.parent
    if (
        parent is None
        or parent.type != cs.TS_LUA_FIELD
        or parent.child_by_field_name(cs.FIELD_VALUE) != value
    ):
        return None
    return parent


def returned_table_name(chunk: Node) -> str | None:
    """The table in a chunk's own `return M`, independent of its require alias."""
    for statement in chunk.named_children:
        if statement.type != cs.TS_RETURN_STATEMENT:
            continue
        for values in statement.named_children:
            if is_chunk_return_list(values) and values.named_children:
                table = unparenthesized(values.named_children[0])
                if table is not None and table.type == cs.TS_LUA_IDENTIFIER:
                    return safe_decode_text(table)
    return None


def table_call_name(index: Node) -> str | None:
    # A formatter can put the dot on the next line after the table.
    if index.type not in (
        cs.TS_DOT_INDEX_EXPRESSION,
        cs.TS_LUA_METHOD_INDEX_EXPRESSION,
    ):
        return None
    table = index.child_by_field_name(cs.TS_LUA_FIELD_TABLE)
    if table is None or table.type != cs.TS_LUA_IDENTIFIER:
        return None
    if index.type == cs.TS_DOT_INDEX_EXPRESSION:
        field = index.child_by_field_name(cs.FIELD_FIELD)
        separator = cs.LUA_FIELD_SEPARATOR
    else:
        field = index.child_by_field_name(cs.TS_LUA_FIELD_METHOD)
        separator = cs.LUA_METHOD_SEPARATOR
    if (name := safe_decode_text(table)) and (member := safe_decode_text(field)):
        return f"{name}{separator}{member}"
    return None


def _setmetatable_table(call: Node, self_owner: str | None = None) -> str | None:
    arguments = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    if not arguments or arguments.named_child_count != 2:
        return None
    table = arguments.named_children[1]
    if table is None or table.type != cs.TS_LUA_IDENTIFIER:
        return None
    name = safe_decode_text(table)
    if name == cs.KEYWORD_SELF:
        return self_owner
    return name if name and not rebinds_locally(table, name) else None


class LuaFactoryReturn(NamedTuple):
    table: str
    constructor_sep: str | None = None


def _constructor_return(
    callee: Node, name: str, self_owner: str | None
) -> LuaFactoryReturn | None:
    parts = split_member_call(name)
    if parts is None or parts[2] != cs.LUA_CONSTRUCTOR:
        return None
    if parts[0] == cs.KEYWORD_SELF:
        owner = self_owner
    elif not rebinds_locally(callee, parts[0]):
        owner = parts[0]
    else:
        owner = None
    return LuaFactoryReturn(owner, parts[1]) if owner else None


def _returned_table(
    statement: Node, self_owner: str | None = None
) -> LuaFactoryReturn | None:
    values = next(
        (c for c in statement.named_children if c.type == cs.TS_LUA_EXPRESSION_LIST),
        None,
    )
    if not values or not values.named_child_count:
        return None
    call = unparenthesized(values.named_children[0])
    if call is None or call.type != cs.TS_LUA_FUNCTION_CALL:
        return None
    callee = call.child_by_field_name(cs.FIELD_NAME)
    if callee is None:
        return None
    if name := table_call_name(callee):
        return _constructor_return(callee, name, self_owner)
    if safe_decode_text(callee) == cs.LUA_SETMETATABLE:
        table = _setmetatable_table(call, self_owner)
        return LuaFactoryReturn(table) if table else None
    return None


def factory_table(function: Node) -> LuaFactoryReturn | None:
    """The table built by every return of this function, excluding callbacks."""
    body = function.child_by_field_name(cs.FIELD_BODY)
    if body is None or not any(
        child.type == cs.TS_RETURN_STATEMENT for child in body.named_children
    ):
        return None
    self_owner = method_self_owner(function)
    returned: LuaFactoryReturn | None = None
    stack = body.named_children
    while stack:
        node = stack.pop()
        if node.type in (cs.TS_LUA_FUNCTION_DECLARATION, cs.TS_LUA_FUNCTION_DEFINITION):
            continue
        if node.type == cs.TS_RETURN_STATEMENT:
            owner = _returned_table(node, self_owner)
            if owner is None or (returned is not None and returned != owner):
                return None
            returned = owner
        else:
            stack.extend(node.named_children)
    return returned


def member_spellings(
    owner_qn: str, member: str, separator: str = cs.LUA_FIELD_SEPARATOR
) -> tuple[str, str]:
    """Both qns a member of the Lua table `owner_qn` may be registered under,
    the call's own spelling (`separator`) first.

    `function T:m()` is sugar for `function T.m(self)`, but the definition
    keeps its colon (`T:m`) while `function T.f()` and `T.f = function`
    register `T.f`. A call spells either form whatever the definition used
    (`obj:m()`, `T.m(obj)`, `T:f()`), so a lookup of a table's member must
    accept both, or no call to a colon-method ever bound (issue #2481).
    """
    other = (
        cs.LUA_FIELD_SEPARATOR
        if separator == cs.LUA_METHOD_SEPARATOR
        else cs.LUA_METHOD_SEPARATOR
    )
    return f"{owner_qn}{separator}{member}", f"{owner_qn}{other}{member}"


def split_member_call(call_name: str) -> tuple[str, str, str] | None:
    """(table path, separator, member) of a Lua call name: `a.b:m` gives
    (`a.b`, `:`, `m`). None for a bare name, which indexes no table."""
    cut = max(
        call_name.rfind(cs.LUA_FIELD_SEPARATOR),
        call_name.rfind(cs.LUA_METHOD_SEPARATOR),
    )
    if cut <= 0 or cut == len(call_name) - 1:
        return None
    return call_name[:cut], call_name[cut], call_name[cut + 1 :]


def method_self_owner(func_node: Node) -> str | None:
    """The table path `self` stands for inside `func_node`: `T` in the body
    of `function T:m()`, whose colon declares `self` implicitly.

    A closure nested in the method sees the method's `self` as an upvalue,
    so the walk climbs through enclosing functions to the nearest method. It
    stops with None at a function that declares its own `self` parameter
    (that parameter shadows the method's and its type is unknown), and when
    no method encloses the node at all.
    """
    current: Node | None = func_node
    while current is not None:
        if current.type in cs.FQN_LUA_FUNCTION_TYPES:
            name = current.child_by_field_name(cs.FIELD_NAME)
            if name is not None and name.type == cs.TS_LUA_METHOD_INDEX_EXPRESSION:
                table = name.child_by_field_name(cs.TS_LUA_FIELD_TABLE)
                return safe_decode_text(table) if table is not None else None
            if _declares_self_parameter(current):
                return None
        current = current.parent
    return None


def _declares_self_parameter(func_node: Node) -> bool:
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    return params is not None and any(
        param.type == cs.TS_LUA_IDENTIFIER
        and safe_decode_text(param) == cs.KEYWORD_SELF
        for param in params.named_children
    )


def root_name(path: str) -> str:
    """The variable a table path starts from: `M` of `M.sub.f` or `M:f`."""
    return path.split(cs.LUA_FIELD_SEPARATOR, 1)[0].split(cs.LUA_METHOD_SEPARATOR, 1)[0]


def rebinds_locally(node: Node, name: str) -> bool:
    """True when `name`, read at `node`, is a local of an enclosing scope.

    A `local name` (or `local function name`) earlier in an enclosing block,
    a parameter of an enclosing function, or a variable of an enclosing
    `for` loop is a separate variable from the chunk's own `name`, so a
    table it holds is not the one the chunk returns (Greptile, PR #2617).
    The chunk's top level is where the module's variable lives, and the
    walk stops there.
    """
    child, parent = node, node.parent
    while parent is not None and parent.type != cs.TS_LUA_CHUNK:
        if _binds_locally_at(parent, child, name):
            return True
        child, parent = parent, parent.parent
    return False


def _binds_locally_at(scope: Node, child: Node, name: str) -> bool:
    """True when `scope`, the parent of `child`, makes `name` a local there:
    a block declaring it before `child`, or a function or `for` loop whose
    body `child` is and which binds it as a parameter or loop variable."""
    if scope.type == cs.TS_LUA_BLOCK:
        return _declared_before(scope, child, name)
    return child.type == cs.TS_LUA_BLOCK and name in _scope_names(scope)


def _declared_before(block: Node, child: Node, name: str) -> bool:
    """True when a `local` statement of `block` ahead of `child` declares
    `name`; a declaration after `child` is not yet in scope there."""
    for statement in block.children:
        if statement == child:
            return False
        if name in _local_names(statement):
            return True
    return False


def _local_names(statement: Node) -> set[str]:
    """The names a `local` statement declares."""
    if statement.type == cs.TS_LUA_FUNCTION_DECLARATION:
        first = statement.children[0] if statement.children else None
        name = statement.child_by_field_name(cs.FIELD_NAME)
        if first is None or first.type != cs.TS_LUA_LOCAL_KEYWORD or name is None:
            return set()
        return {safe_decode_text(name) or ""}
    if statement.type != cs.TS_LUA_VARIABLE_DECLARATION:
        return set()
    names: set[str] = set()
    for part in statement.named_children:
        variables = (
            next(
                (c for c in part.named_children if c.type == cs.TS_LUA_VARIABLE_LIST),
                part,
            )
            if part.type == cs.TS_LUA_ASSIGNMENT_STATEMENT
            else part
        )
        names |= _identifiers(variables.children_by_field_name(cs.FIELD_NAME))
    return names


def _scope_names(scope: Node) -> set[str]:
    """The parameters of a function, or the variables of a `for` loop."""
    if scope.type in (cs.TS_LUA_FUNCTION_DECLARATION, cs.TS_LUA_FUNCTION_DEFINITION):
        params = scope.child_by_field_name(cs.FIELD_PARAMETERS)
        return _identifiers(params.named_children) if params is not None else set()
    clause = (
        scope.child_by_field_name("clause")
        if scope.type == cs.TS_LUA_FOR_STATEMENT
        else None
    )
    if clause is None:
        return set()
    names = _identifiers(clause.children_by_field_name(cs.FIELD_NAME))
    for variables in clause.named_children:
        if variables.type == cs.TS_LUA_VARIABLE_LIST:
            names |= _identifiers(variables.children_by_field_name(cs.FIELD_NAME))
    return names


def _identifiers(nodes: list[Node]) -> set[str]:
    return {
        text
        for node in nodes
        if node.type == cs.TS_LUA_IDENTIFIER and (text := safe_decode_text(node))
    }


def _name_value_pairs(assignment: Node) -> list[tuple[Node, Node | None]]:
    # Each target of `a, b = x, y` with the expression assigned to it, or
    # None past the end of the expression list (a bare `local a`).
    variables = next(
        (
            child
            for child in assignment.named_children
            if child.type == cs.TS_LUA_VARIABLE_LIST
        ),
        None,
    )
    if variables is None:
        return []
    expressions = next(
        (
            child
            for child in assignment.named_children
            if child.type == cs.TS_LUA_EXPRESSION_LIST
        ),
        None,
    )
    values = (
        expressions.children_by_field_name(cs.FIELD_VALUE)
        if expressions is not None
        else []
    )
    names = variables.children_by_field_name(cs.FIELD_NAME)
    return [
        (target, values[idx] if idx < len(values) else None)
        for idx, target in enumerate(names)
    ]


def _assigned_pairs(statement: Node) -> Iterator[tuple[Node, Node | None]]:
    """What a statement assigns, each target with its value."""
    assignments = (
        statement.named_children
        if statement.type == cs.TS_LUA_VARIABLE_DECLARATION
        else (statement,)
    )
    for assignment in assignments:
        if assignment.type == cs.TS_LUA_ASSIGNMENT_STATEMENT:
            yield from _name_value_pairs(assignment)


def chunk_writes(chunk: Node) -> Iterator[tuple[int, str, Node | None]]:
    """Top-level name assignments, visible after the statement's right side."""
    for statement in chunk.named_children:
        for target, value in _assigned_pairs(statement):
            if target.type == cs.TS_LUA_IDENTIFIER and (
                name := safe_decode_text(target)
            ):
                yield statement.end_byte, name, unparenthesized(value)


def _paired_names(assignment: Node, function_valued: bool) -> set[str]:
    return {
        text
        for target, value in _name_value_pairs(assignment)
        if target.type == cs.TS_LUA_IDENTIFIER
        and (
            (unwrapped := unparenthesized(value)) is not None
            and unwrapped.type == cs.TS_LUA_FUNCTION_DEFINITION
        )
        == function_valued
        and (text := safe_decode_text(target))
    }


def _local_value_names(declaration: Node) -> set[str]:
    # Names a `local a, b = x, y` (or bare `local a`) binds to a VALUE. A
    # name paired with a function expression binds a function the
    # definition pass registers under that name, so it hides nothing.
    assignment = next(
        (
            child
            for child in declaration.named_children
            if child.type == cs.TS_LUA_ASSIGNMENT_STATEMENT
        ),
        declaration,
    )
    return _paired_names(assignment, function_valued=False)


# Files whose assignments stay indexed: the one being processed and a few its
# names lead to. Bounded because every entry keeps its parse tree alive.
_ASSIGNMENT_INDEX_CACHE_SIZE = 4


def _assigned_kinds(node: Node) -> dict[str, bool]:
    """The names `node` assigns, each with whether it stores a function.

    `name = function ... end`, or a non-local `function name() ... end`,
    stores a function in the local `name` already names, which the
    definition pass registers under that name; `name = "text"` a value.
    """
    if node.type == cs.TS_LUA_FUNCTION_DECLARATION:
        first = node.children[0] if node.children else None
        target = node.child_by_field_name(cs.FIELD_NAME)
        if (
            first is not None
            and first.type != cs.TS_LUA_LOCAL_KEYWORD
            and target is not None
            and target.type == cs.TS_LUA_IDENTIFIER
            and (name := safe_decode_text(target))
        ):
            return {name: True}
        return {}
    parent = node.parent
    if node.type != cs.TS_LUA_ASSIGNMENT_STATEMENT or (
        parent is not None and parent.type == cs.TS_LUA_VARIABLE_DECLARATION
    ):
        return {}
    return dict.fromkeys(_paired_names(node, function_valued=False), False) | (
        dict.fromkeys(_paired_names(node, function_valued=True), True)
    )


class Assignment(NamedTuple):
    start_byte: int
    node: Node
    is_function: bool


@lru_cache(maxsize=_ASSIGNMENT_INDEX_CACHE_SIZE)
def _assignments_in(root: Node) -> Mapping[str, tuple[Assignment, ...]]:
    """Every assignment in a file by the name it assigns, in source order,
    with whether it stores a function. Built once per file: every read of a
    local asks for the assignments ahead of it."""
    found: defaultdict[str, list[Assignment]] = defaultdict(list)
    stack = [root]
    while stack:
        node = stack.pop()
        for name, is_function in _assigned_kinds(node).items():
            found[name].append(Assignment(node.start_byte, node, is_function))
        stack.extend(reversed(node.named_children))
    return MappingProxyType({name: tuple(nodes) for name, nodes in found.items()})


def _last_assignment(
    root: Node, after: int, before: int, name: str, binding: Node
) -> bool | None:
    """What the last assignment to `name`'s `binding` between the byte offsets
    `after` and `before` of the file `root` stores: True for a function, False
    for another value, None when there is none. That assignment, not the
    binding, is what the read at `before` sees."""
    assignments = _assignments_in(root).get(name, ())
    # From the read backwards: a file of many small functions assigns the same
    # few names in each, and the later ones' say nothing about this read.
    ahead = bisect_left(
        assignments, before, key=lambda assignment: assignment.start_byte
    )
    for index in range(ahead - 1, -1, -1):
        start_byte, node, is_function = assignments[index]
        # What comes before the binding belongs to another one.
        if start_byte < after:
            return None
        # A nested block's own `local name`, or a nested function's
        # parameter `name`, takes the assignment instead (CodeRabbit,
        # PR #2974).
        owner = _nearest_binding(node, name)
        if owner is not None and owner[0] == binding:
            return is_function
    return None


def _last_declaration(block: Node, before: int, name: str) -> Node | None:
    # The latest `local` statement of `block` ahead of `before` that
    # declares `name`: a later one shadows an earlier one.
    found = None
    for statement in block.named_children:
        if statement.start_byte >= before:
            break
        if name in _local_names(statement):
            found = statement
    return found


def _binding_at(scope: Node, child: Node, name: str) -> Node | None:
    """What binds `name` in `scope`, the parent of `child`, as `child` sees
    it: the nearest `local` ahead of it in a block (or, from a `repeat`'s
    `until` condition, anywhere in the loop's body, whose locals stay in
    scope there), or a function or `for` loop whose body `child` is and
    which binds it as a parameter or loop variable."""
    if scope.type in (cs.TS_LUA_BLOCK, cs.TS_LUA_CHUNK):
        return _last_declaration(scope, child.start_byte, name)
    if scope.type == cs.TS_LUA_REPEAT_STATEMENT and child.type != cs.TS_LUA_BLOCK:
        body = next(
            (c for c in scope.named_children if c.type == cs.TS_LUA_BLOCK), None
        )
        return _last_declaration(body, child.start_byte, name) if body else None
    if child.type == cs.TS_LUA_BLOCK and name in _scope_names(scope):
        return scope
    return None


def _nearest_binding(node: Node, name: str) -> tuple[Node, Node, Node] | None:
    """The nearest binding of `name` that `node` sees, with the scope it is
    found in and the child of that scope `node` sits under."""
    child, scope = node, node.parent
    while scope is not None:
        if (binding := _binding_at(scope, child, name)) is not None:
            return binding, scope, child
        child, scope = scope, scope.parent
    return None


def local_initializer(node: Node, name: str) -> Node | None:
    """The value assigned to the nearest `local name` declaration, if any."""
    if not (binding := _nearest_binding(node, name)):
        return None
    statement = binding[0]
    if statement.type == cs.TS_LUA_VARIABLE_DECLARATION:
        for target, value in _assigned_pairs(statement):
            if value is not None and safe_decode_text(target) == name:
                return unparenthesized(value)
    return None


def local_owner(identifier: Node) -> Node | None:
    """The function whose body declares the local that `identifier` reads."""
    found = _nearest_binding(identifier, safe_decode_text(identifier) or "")
    node = found[0].parent if found is not None else None
    while node is not None and node.type not in (
        cs.TS_LUA_FUNCTION_DECLARATION,
        cs.TS_LUA_FUNCTION_DEFINITION,
    ):
        node = node.parent
    return node


def is_bare_local(node: Node, name: str) -> bool:
    """Whether `name` read at `node` is a `local name` declared with no value:
    another function can fill it later, as a test's `before_each` does."""
    binding = _nearest_binding(node, name)
    return (
        binding is not None
        and binding[0].type == cs.TS_LUA_VARIABLE_DECLARATION
        and not any(
            child.type == cs.TS_LUA_ASSIGNMENT_STATEMENT
            for child in binding[0].named_children
        )
    )


def is_local_value(identifier: Node) -> bool:
    """Whether the nearest Lua binding of the name `identifier` reads is a
    local VALUE -- a value-bound `local`, a parameter or a loop variable --
    hiding any same-name function.

    Lua scoping is lexical: a `local` is visible from the statement after it
    to the end of its block (through the `until` of a `repeat`), a parameter
    throughout its function, and a loop variable throughout the loop body.
    Only the nearest binding counts, and a `local function`, or a local a
    function is assigned to before the read, binds the function the
    definition pass registers under that name, so it hides nothing.
    """
    return _is_local_value(identifier, for_call=False)


def is_callback_value(identifier: Node) -> bool:
    """A value invocation that must not fall back to a named function."""
    return _is_local_value(identifier, for_call=True)


def _file_root(node: Node) -> Node:
    while (parent := node.parent) is not None:
        node = parent
    return node


def _is_local_value(identifier: Node, *, for_call: bool) -> bool:
    name = safe_decode_text(identifier)
    if not name or (found := _nearest_binding(identifier, name)) is None:
        return False
    binding, scope, child = found
    root = _file_root(scope)
    if for_call and is_bare_local(identifier, name):
        # A forward-declared local may be assigned its registered function
        # after the calling closure is defined, or on a conditional branch.
        for assignment in _assignments_in(root).get(name, ()):
            if (
                assignment.is_function
                and assignment.start_byte >= binding.end_byte
                and (owner := _nearest_binding(assignment.node, name)) is not None
                and owner[0] == binding
            ):
                return False
    after = binding.end_byte if binding != scope else child.start_byte
    # The last assignment before the read decides, whatever the binding
    # first held (CodeRabbit, PR #2974).
    assigned = _last_assignment(root, after, identifier.start_byte, name, binding)
    if assigned is not None:
        return not assigned
    if binding.type == cs.TS_LUA_FUNCTION_DECLARATION and binding != scope:
        return False
    return binding == scope or name in _local_value_names(binding)
