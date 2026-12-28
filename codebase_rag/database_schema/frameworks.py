"""Declarative schemas and forward migrations in Prisma, Rails, Drizzle and Knex."""

from __future__ import annotations

import re

from tree_sitter import Node

from .code import Call, call_info, string_value
from .facts import (
    DYNAMIC,
    WILDCARD,
    Attribute,
    Change,
    Column,
    Facts,
    MemberUse,
    Model,
    Op,
    Site,
    SourceKind,
    data_type,
    table_name,
)
from .trees import site, text, walk

_MODEL = re.compile(r"^model\s+(\w+)\s*\{")
_FIELD = re.compile(r"^(\w+)\s+(\w+)(\??)(?![\w\[])")
_MAP = re.compile(r'@map\(\s*"([^"]+)"')
_SCALARS = frozenset(
    {
        "String",
        "Boolean",
        "Int",
        "BigInt",
        "Float",
        "Decimal",
        "DateTime",
        "Json",
        "Bytes",
    }
)
_CREATE = re.compile(
    r"""^create_table\s*(?:\(\s*)?["']([^"']+)["'](.*?)\bdo\s*\|(\w+)\|"""
)
_RAILS_FIELD = re.compile(r"""^(\w+)\.(\w+)\s*(?:\(\s*)?["']([^"']+)["']""")
_DRIZZLE = frozenset({"pgTable", "mysqlTable", "sqliteTable"})
_KNEX = frozenset(
    {
        "createTable",
        "alterTable",
        "table",
        "dropTable",
        "dropTableIfExists",
        "renameTable",
    }
)
_KNEX_CONSTRAINTS = frozenset(
    {"primary", "foreign", "unique", "index", "dropIndex", "dropUnique"}
)
_PRISMA_OPS = frozenset(
    {
        "findFirst",
        "findFirstOrThrow",
        "findMany",
        "findUnique",
        "findUniqueOrThrow",
        "create",
        "update",
        "upsert",
        "delete",
        "count",
        "deleteMany",
        "updateMany",
        "createMany",
    }
)


def _record(facts: Facts, model: Model) -> None:
    facts.models.append(model)
    facts.changes.append(
        Change(
            model.table,
            Op.CREATE,
            model.site,
            tuple(a.column for a in model.fields),
            end_line=model.end_line,
            kind=SourceKind.ORM,
        )
    )


def prisma(source: str, facts: Facts) -> None:
    name = table = ""
    fields: list[Attribute] = []
    start = 0
    for number, line in enumerate(source.splitlines(), 1):
        value = line.split("//", 1)[0].strip()
        if match := _MODEL.match(value):
            name = table = match[1]
            start = number
            fields = []
        elif name and value.startswith("}"):
            _record(
                facts,
                Model(
                    name,
                    table_name(table),
                    Site(facts.path, start),
                    tuple(fields),
                    end_line=number,
                ),
            )
            name = ""
        elif name and value.startswith("@@map") and (mapping := _MAP.search(value)):
            table = mapping[1]
        elif name and (field := _FIELD.match(value)) and field[2] in _SCALARS:
            alias = _MAP.search(value)
            col = Column(
                alias[1] if alias else field[1],
                Site(facts.path, number),
                data_type(field[2]),
                bool(field[3]),
                "@id" in value,
            )
            fields.append(Attribute(field[1], col))


def rails(source: str, facts: Facts) -> None:
    table = var = ""
    cols: list[Column] = []
    start = 0
    for number, line in enumerate(source.splitlines(), 1):
        content = line.strip()
        if match := _CREATE.match(content):
            table, options, var = match.groups()
            start = number
            cols = []
            if not re.search(r"\bid:\s*false", options):
                cols.append(
                    Column("id", Site(facts.path, number), "bigint", False, True)
                )
        elif table and content == "end":
            facts.changes.append(
                Change(
                    table_name(table),
                    Op.CREATE,
                    Site(facts.path, start),
                    tuple(cols),
                    end_line=number,
                )
            )
            table = ""
        elif table and (field := _RAILS_FIELD.match(content)) and field[1] == var:
            if field[2] not in ("index", "check_constraint", "foreign_key"):
                cols.append(
                    Column(
                        field[3],
                        Site(facts.path, number),
                        data_type(field[2]),
                        not bool(re.search(r"\bnull:\s*false", content)),
                    )
                )


def _pairs(node: Node) -> dict[str, Node]:
    return {
        text(pair.child_by_field_name("key")).strip("\"'"): value
        for pair in node.named_children
        if pair.type == "pair" and (value := pair.child_by_field_name("value"))
    }


def _drizzle(facts: Facts, node: Node, call: Call) -> None:
    parent = node.parent
    if not parent or parent.type != "variable_declarator" or len(call.args) < 2:
        return
    name = text(parent.child_by_field_name("name"))
    table = string_value(call.args[0])
    if not name or not table or DYNAMIC in table:
        return
    attrs: list[Attribute] = []
    for key, expr in _pairs(call.args[1]).items():
        first = next(
            (c for n in walk(expr) if (c := call_info(n)) and not c.receiver), None
        )
        if first:
            raw = string_value(first.args[0]) if first.args else ""
            primary = ".primaryKey(" in text(expr)
            col = Column(
                raw or key,
                site(facts.path, expr),
                data_type(first.name),
                not (primary or ".notNull(" in text(expr)),
                primary,
            )
            attrs.append(Attribute(key, col))
    _record(
        facts,
        Model(
            name,
            table_name(table),
            site(facts.path, node),
            tuple(attrs),
            end_line=node.end_point.row + 1,
        ),
    )


def _prisma_call(facts: Facts, node: Node, call: Call) -> None:
    if not re.fullmatch(r"(?:prisma|tx)\.\w+", call.receiver):
        return
    value = call.receiver.split(".")[-1]
    model = value[:1].upper() + value[1:]
    params = _pairs(call.args[0]) if call.args else {}
    for key, group in params.items():
        if key not in ("select", "data", "where", "update", "create", "orderBy"):
            continue
        for field, expr in _pairs(group).items():
            if key == "select" and text(expr) == "false":
                continue
            facts.members.add(
                MemberUse(
                    model,
                    field,
                    site(facts.path, expr),
                    key in ("data", "update", "create"),
                )
            )
    if call.name.startswith("find") and "select" not in params:
        facts.members.add(MemberUse(model, WILDCARD, site(facts.path, node)))


def _rollback(node: Node) -> bool:
    current = node.parent
    while current:
        if current.type == "assignment_expression":
            return text(current.child_by_field_name("left")).endswith(".down")
        if current.type in (
            "method_definition",
            "function_declaration",
            "variable_declarator",
        ):
            return text(current.child_by_field_name("name")) == "down"
        current = current.parent
    return False


def _knex(facts: Facts, node: Node, call: Call) -> None:
    if not call.receiver.endswith("schema") or not call.args or _rollback(node):
        return
    raw = string_value(call.args[0])
    if not raw or DYNAMIC in raw:
        return
    table = table_name(raw)
    where = site(facts.path, node)
    if call.name.startswith("dropTable"):
        facts.changes.append(Change(table, Op.DROP, where))
    elif call.name == "renameTable" and len(call.args) > 1:
        if other := string_value(call.args[1]):
            new_name = table_name(other, table.rpartition(".")[0])
            facts.changes.append(Change(table, Op.RENAME, where, new_name=new_name))
    elif len(call.args) > 1 and (columns := _knex_columns(call.args[1])) is not None:
        changes = [
            change
            for item, sub in columns
            if (change := _knex_change(facts, table, item, sub))
        ]
        if call.name != "createTable":
            facts.changes.extend(changes)
            return
        added = [change for change in changes if change.columns]
        facts.changes.extend(change for change in changes if not change.columns)
        facts.changes.append(
            Change(
                table,
                Op.CREATE,
                where,
                tuple(column for change in added for column in change.columns),
                end_line=node.end_point.row + 1,
            )
        )


def _knex_columns(body: Node) -> list[tuple[Call, Node]] | None:
    """The calls a table's callback makes on its builder, or None where the
    argument is not such a callback."""
    params = body.child_by_field_name("parameters") or body.child_by_field_name(
        "parameter"
    )
    if not (var := text(params).strip("() ")):
        return None
    calls = ((call_info(sub), sub) for sub in walk(body))
    return [(item, sub) for item, sub in calls if item and item.receiver == var]


def _knex_change(facts: Facts, table: str, item: Call, node: Node) -> Change | None:
    """What one call on a table's builder does to its columns."""
    name = string_value(item.args[0]) if item.args else ""
    if not name or DYNAMIC in name or item.name in _KNEX_CONSTRAINTS:
        return None
    where = site(facts.path, node)
    if item.name == "dropColumn":
        return Change(table, Op.DROP_COLUMN, where, name=name)
    if item.name == "renameColumn" and len(item.args) > 1:
        new_name = string_value(item.args[1])
        return Change(table, Op.RENAME_COLUMN, where, name=name, new_name=new_name)
    chain = node
    while chain.parent and chain.parent.type in (
        "member_expression",
        "call_expression",
    ):
        chain = chain.parent
    built = text(chain)
    primary = item.name in ("increments", "bigIncrements") or ".primary(" in built
    nullable = not (primary or ".notNullable(" in built)
    column = Column(name, where, data_type(item.name), nullable, primary)
    op = Op.ALTER_TYPE if ".alter(" in built else Op.ADD_COLUMN
    return Change(table, op, where, (column,), name)


def javascript(facts: Facts, node: Node, call: Call) -> None:
    if call.name in _DRIZZLE:
        _drizzle(facts, node, call)
    elif call.name in _KNEX:
        _knex(facts, node, call)
    elif call.name in _PRISMA_OPS:
        _prisma_call(facts, node, call)
