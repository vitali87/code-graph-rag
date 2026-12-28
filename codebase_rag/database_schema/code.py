"""SQL arguments and typed member uses in the brace-delimited language frontends."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import NamedTuple

from tree_sitter import Node

from ..constants import SupportedLanguage
from ..parsers.io_access.constants import ResourceKind
from ..parsers.io_access.registry import IO_LEAN_HANDLE_METHODS
from .facts import DYNAMIC, Facts, MemberUse, static_database_id
from .sql import SQLReader
from .trees import site, text, walk

_CALLS = frozenset(
    {
        "method_invocation",
        "call_expression",
        "invocation_expression",
        "object_creation_expression",
        "new_expression",
    }
)
_STRINGS = frozenset(
    {
        "string",
        "string_literal",
        "raw_string_literal",
        "interpreted_string_literal",
        "template_string",
        "text_block",
        "verbatim_string_literal",
        "interpolated_string_expression",
    }
)
FUNCTIONS = frozenset(
    {
        "method_declaration",
        "constructor_declaration",
        "function_declaration",
        "function_expression",
        "arrow_function",
        "func_literal",
        "lambda_expression",
        "method_definition",
    }
)
_PARAMS = frozenset(
    {"parameter", "parameter_declaration", "formal_parameter", "required_parameter"}
)
_ACCESS = frozenset(
    {
        "selector_expression",
        "member_access_expression",
        "member_expression",
        "field_access",
    }
)
_ASSIGNMENTS = frozenset(
    {
        "assignment_expression",
        "assignment_statement",
        "assignment",
        "augmented_assignment_expression",
    }
)
_QUERY_METHODS = frozenset(
    {
        "query",
        "queryForList",
        "queryForObject",
        "queryForMap",
        "update",
        "batchUpdate",
        "prepareStatement",
        "SqlCommand",
        "NpgsqlCommand",
        "execute",
        "executeSql",
        "Query",
        "QueryFirst",
        "QuerySingle",
        "QueryAsync",
        "Execute",
        "ExecuteAsync",
        "ExecuteSqlRaw",
        "FromSqlRaw",
        "raw",
        "Raw",
        "Exec",
        "$queryRawUnsafe",
        "$executeRawUnsafe",
    }
)
_CONNECT = frozenset(
    {
        "Open",
        "getConnection",
        "SqlConnection",
        "NpgsqlConnection",
        "createConnection",
        "connect",
    }
)
# A receiver longer than this is a chain of calls, not a name to look up, and
# each call of the chain would copy it again.
_MAX_RECEIVER = 4096
_IDENT = re.compile(r"[A-Za-z_$]\w*")
_INTERPOLATION = re.compile(r"\$\{[^}]*\}|\{[^}]*\}")


class Call(NamedTuple):
    name: str
    receiver: str
    args: list[Node]


def unwrap(node: Node) -> Node:
    if (
        node.type in ("argument", "attribute_argument", "parenthesized_expression")
        and node.named_children
    ):
        return node.named_children[-1]
    return node


def call_info(node: Node) -> Call | None:
    if node.type not in _CALLS:
        return None
    function = node.child_by_field_name("function") or node.child_by_field_name(
        "constructor"
    )
    name = node.child_by_field_name("name") or node.child_by_field_name("type")
    receiver = node.child_by_field_name("object")
    if function:
        name = (
            function.child_by_field_name("property")
            or function.child_by_field_name("field")
            or function.child_by_field_name("name")
            or function
        )
        receiver = (
            function.child_by_field_name("object")
            or function.child_by_field_name("operand")
            or function.child_by_field_name("expression")
        )
    args = node.child_by_field_name("arguments")
    if not args or not name:
        return None
    if receiver and receiver.end_byte - receiver.start_byte > _MAX_RECEIVER:
        receiver = None
    return Call(
        text(name).rsplit(".", 1)[-1],
        text(receiver),
        [unwrap(arg) for arg in args.named_children if arg.type != "comment"],
    )


def string_value(node: Node, constants: dict[str, str] | None = None) -> str:
    """The text of a string, with what is not known of it left open."""
    parts: list[str] = []
    while node.type in ("binary_expression", "additive_expression"):
        # Concatenations nest on the left, one level for each operand.
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        if not left or not right:
            break
        parts.append(string_value(right, constants))
        node = left
    parts.append(_string_literal(node, constants))
    return DYNAMIC.join(reversed(parts))


def _string_literal(node: Node, constants: dict[str, str] | None) -> str:
    if node.type == "identifier" and constants is not None:
        return constants.get(text(node), "")
    if node.type not in _STRINGS:
        return ""
    raw = text(node)
    if raw.startswith('"""'):
        return raw[3:-3]
    if raw.startswith('@"'):
        return raw[2:-1].replace('""', '"')
    if raw.startswith('$"') or node.type == "template_string":
        return _INTERPOLATION.sub(
            DYNAMIC, raw[2:-1] if raw.startswith('$"') else raw[1:-1]
        )
    value = raw[1:-1]
    if raw.startswith("`"):
        return value
    return (
        value.replace(r"\"", '"')
        .replace(r"\'", "'")
        .replace(r"\n", "\n")
        .replace(r"\t", "\t")
    )


def _scope(node: Node) -> Node | None:
    parent = node.parent
    while parent:
        if parent.type in FUNCTIONS:
            return parent
        parent = parent.parent
    return None


def _method_name(scope: Node | None) -> str:
    return text(scope.child_by_field_name("name")) if scope else ""


def _declared_type(node: Node) -> tuple[str, str] | None:
    if node.type in _PARAMS:
        name = node.child_by_field_name("name") or node.child_by_field_name("pattern")
        typ = node.child_by_field_name("type")
    elif node.type == "variable_declarator" and node.parent:
        name = node.child_by_field_name("name")
        typ = node.child_by_field_name("type") or node.parent.child_by_field_name(
            "type"
        )
        value = node.child_by_field_name("value")
        if value and value.type in ("new_expression", "object_creation_expression"):
            typ = value.child_by_field_name("constructor") or value.child_by_field_name(
                "type"
            )
    elif node.type == "var_spec":
        name = node.child_by_field_name("name")
        typ = node.child_by_field_name("type")
    else:
        return None
    typename = text(typ).strip(": *?").rsplit(".", 1)[-1]
    return text(name), typename if _IDENT.fullmatch(typename) else ""


def _members(node: Node, types: dict[str, str], facts: Facts) -> None:
    receiver = (
        node.child_by_field_name("object")
        or node.child_by_field_name("operand")
        or node.child_by_field_name("expression")
    )
    member = (
        node.child_by_field_name("field")
        or node.child_by_field_name("property")
        or node.child_by_field_name("name")
    )
    model = types.get(text(receiver))
    if not model or not member:
        return
    parent = node.parent
    value = node
    if parent and parent.type == "expression_list":
        value, parent = parent, parent.parent
    write = bool(
        parent
        and parent.type in _ASSIGNMENTS
        and parent.child_by_field_name("left") == value
    )
    facts.members.add(MemberUse(model, text(member), site(facts.path, node), write))


def _argument(call: Call, index: int, constants: dict[str, str]) -> str:
    """The text of an argument, or nothing where it isn't known."""
    if index >= len(call.args):
        return ""
    return string_value(call.args[index], constants) or ""


def _connection(call: Call, facts: Facts, constants: dict[str, str]) -> None:
    """Note the database that a literal connection string names."""
    if call.name not in _CONNECT:
        return
    opens = call.name == "Open" and call.receiver in ("sql", "sqlx")
    value = _argument(call, 1 if opens else 0, constants)
    if value and DYNAMIC not in value and (db := static_database_id(value)):
        facts.database_ids.add(db)


def _binds_one_value(call: Call) -> bool:
    if call.name.endswith("Context") or len(call.args) != 2:
        return False
    sql, bound = call.args
    if sql.type not in _STRINGS:
        return False
    return bound.type != "array" or len(bound.named_children) == 1


def _query(
    call: Call,
    node: Node,
    facts: Facts,
    reader: SQLReader,
    constants: dict[str, str],
) -> None:
    methods = IO_LEAN_HANDLE_METHODS.get(SupportedLanguage(facts.language), {}).get(
        ResourceKind.DATABASE, {}
    )
    if call.name not in methods and call.name not in _QUERY_METHODS:
        return
    sql = _argument(call, 1 if call.name.endswith("Context") else 0, constants)
    if not sql:
        return
    where = site(facts.path, node)
    if _method_name(_scope(node)) in ("up", "Up") and sql.lstrip().upper().startswith(
        ("ALTER ", "CREATE ", "DROP ")
    ):
        for change in reader.changes(sql, facts.path):
            facts.changes.append(change._replace(site=where))
    else:
        accesses = reader.accesses(sql, where, parameterized=_binds_one_value(call))
        facts.accesses.update(accesses)


def _accessor(call: Call, node: Node, model: str | None, facts: Facts) -> None:
    """`user.getName()` reads the field `name` of its model."""
    if model and re.fullmatch(r"(?:get|set)[A-Z]\w*", call.name):
        field = call.name[3].lower() + call.name[4:]
        write = call.name.startswith("set")
        facts.members.add(MemberUse(model, field, site(facts.path, node), write))


_INTERESTING = _CALLS | _ACCESS | _PARAMS | {"variable_declarator", "var_spec"}


def read_code(
    root: Node, facts: Facts, reader: SQLReader
) -> Iterator[tuple[Node, Call]]:
    """Keep local receiver types in their declaring function only."""
    names: dict[int, dict[str, str]] = {}
    constants: dict[int, dict[str, str]] = {}
    for node in walk(root):
        if node.type not in _INTERESTING:
            continue
        scope = _scope(node)
        key = scope.id if scope else root.id
        types = names.setdefault(key, {})
        values = constants.setdefault(key, {})
        if declaration := _declared_type(node):
            name, kind = declaration
            types[name] = kind
            value = node.child_by_field_name("value")
            if value and (string := string_value(value)):
                values[name] = string
        if node.type in _ACCESS:
            _members(node, types, facts)
        if call := call_info(node):
            _accessor(call, node, types.get(call.receiver), facts)
            _connection(call, facts, values)
            _query(call, node, facts, reader, values)
            yield node, call
