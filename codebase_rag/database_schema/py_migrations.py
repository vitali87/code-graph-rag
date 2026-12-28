"""Replay the forward operations of Alembic and Django migrations."""

from __future__ import annotations

import ast
from collections.abc import Iterator

from .facts import (
    Change,
    Column,
    Facts,
    FieldColumn,
    Op,
    Site,
    data_type,
    table_name,
)
from .py_common import (
    Expression,
    app_label,
    argument,
    bindings,
    django_table,
    entry,
    field,
    keyword,
    last,
    literal,
)
from .sql import SQLReader


def _strings(value: ast.expr | None) -> Iterator[str]:
    if isinstance(value, (ast.Tuple, ast.List)):
        for item in value.elts:
            if name := literal(item):
                yield name
    elif name := literal(value):
        yield name


def _alembic_call(facts: Facts, sql: SQLReader, call: ast.Call, bound: str) -> None:
    path = facts.path
    loc = Site(path, call.lineno, call.col_offset)
    op = last(call)
    if op == "execute":
        for change in sql.changes(literal(argument(call, 0, "sqltext")), path):
            facts.changes.append(change._replace(site=loc))
        return
    raw = literal(argument(call, 0, "table_name"))
    if table := bound or table_name(raw, literal(keyword(call, "schema"))):
        operands = call.args if bound else call.args[1:]
        if op.endswith("_table"):
            facts.changes.extend(_alembic_table(path, call, op, table, operands))
        else:
            facts.changes.extend(_alembic_column(path, call, op, table, operands))


def _alembic_table(
    path: str, call: ast.Call, op: str, table: str, operands: list[ast.expr]
) -> Iterator[Change]:
    loc = Site(path, call.lineno, call.col_offset)
    if op == "create_table":
        columns = tuple(
            attr.column
            for expr in operands
            if isinstance(expr, ast.Call) and (attr := field(path, expr))
        )
        end_line = call.end_lineno or loc.line
        yield Change(table, Op.CREATE, loc, columns, end_line=end_line)
    elif op == "drop_table":
        yield Change(table, Op.DROP, loc)
    elif op == "rename_table" and (new := literal(argument(call, 1, "new_table_name"))):
        new_name = table_name(new, table.rsplit(".", 1)[0])
        yield Change(table, Op.RENAME, loc, new_name=new_name)


def _alembic_column(
    path: str, call: ast.Call, op: str, table: str, operands: list[ast.expr]
) -> Iterator[Change]:
    loc = Site(path, call.lineno, call.col_offset)
    if op == "add_column":
        expr = operands[0] if operands else keyword(call, "column")
        if isinstance(expr, ast.Call) and (attr := field(path, expr)):
            yield Change(table, Op.ADD_COLUMN, loc, (attr.column,), attr.column.name)
        return
    name = literal(operands[0] if operands else keyword(call, "column_name"))
    if name and op == "drop_column":
        yield Change(table, Op.DROP_COLUMN, loc, name=name)
    elif name and op == "alter_column":
        if new := literal(keyword(call, "new_column_name")):
            yield Change(table, Op.RENAME_COLUMN, loc, name=name, new_name=new)
            name = new
        if kind := last(keyword(call, "type_")):
            col = Column(name, loc, data_type(kind))
            yield Change(table, Op.ALTER_TYPE, loc, (col,), name)


def _calls_on(body: list[ast.stmt], receiver: str) -> Iterator[ast.Call]:
    """The statements of a body that call a method of one object."""
    for node in body:
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and last(node.value.func.value) == receiver
        ):
            yield node.value


def _alembic(body: list[ast.stmt], facts: Facts, sql: SQLReader) -> None:
    for node in body:
        for call in _calls_on([node], "op"):
            _alembic_call(facts, sql, call, "")
        if not isinstance(node, ast.With) or len(node.items) != 1:
            continue
        item = node.items[0]
        expr = item.context_expr
        if not isinstance(expr, ast.Call) or last(expr) != "batch_alter_table":
            continue
        raw = literal(argument(expr, 0, "table_name"))
        if table := table_name(raw, literal(keyword(expr, "schema"))):
            for call in _calls_on(node.body, last(item.optional_vars)):
                _alembic_call(facts, sql, call, table)


def _django_field(
    path: str, call: Expression, name: str
) -> tuple[Column, FieldColumn] | None:
    if not isinstance(call, ast.Call) or not (attr := field(path, call, name)):
        return None
    fixed = bool(literal(keyword(call, "db_column")))
    return attr.column, FieldColumn(name, attr.column.name, fixed)


def _django_fields(
    path: str, declared: Expression
) -> Iterator[tuple[Column, FieldColumn]]:
    if not isinstance(declared, (ast.List, ast.Tuple)):
        return
    for pair in declared.elts:
        if isinstance(pair, ast.Tuple) and len(pair.elts) == 2:
            name, value = pair.elts
            if found := _django_field(path, value, literal(name)):
                yield found


def _django_change(
    facts: Facts, call: ast.Call, op: str, table: str, loc: Site
) -> Change | None:
    """The change an operation on one field makes."""
    name = literal(argument(call, 1, "name"))
    if op in ("AddField", "AlterField"):
        if found := _django_field(facts.path, argument(call, 2, "field"), name):
            column, mapped = found
            operation = Op.ADD_COLUMN if op == "AddField" else Op.ALTER_TYPE
            return Change(
                table, operation, loc, (column,), column.name, fields=(mapped,)
            )
    elif op == "RemoveField" and name:
        return Change(table, Op.DROP_COLUMN, loc, name=name, field=name)
    elif op == "RenameField":
        old = literal(argument(call, 1, "old_name"))
        new = literal(argument(call, 2, "new_name"))
        if old and new:
            return Change(
                table, Op.RENAME_COLUMN, loc, name=old, new_name=new, field=old
            )
    return None


def _django(facts: Facts, call: ast.Call) -> None:
    op = last(call)
    loc = Site(facts.path, call.lineno, call.col_offset)
    app = app_label(facts.path)
    key = "name" if op in ("CreateModel", "DeleteModel") else "model_name"
    model = literal(argument(call, 0, key))
    if not model:
        return
    table = table_name(django_table(app, model))
    add = facts.changes.append
    if op == "CreateModel":
        table = table_name(entry(keyword(call, "options"), "db_table")) or table
        found = tuple(_django_fields(facts.path, argument(call, 1, "fields")))
        add(
            Change(
                table,
                Op.CREATE,
                loc,
                tuple(column for column, _ in found),
                name=table_name(django_table(app, model)),
                end_line=call.end_lineno or loc.line,
                fields=tuple(mapped for _, mapped in found),
            )
        )
    elif op == "DeleteModel":
        add(Change(table, Op.DROP, loc))
    elif op == "AlterModelTable":
        if target := literal(argument(call, 1, "table")):
            add(Change(table, Op.RENAME, loc, new_name=table_name(target)))
    elif change := _django_change(facts, call, op, table, loc):
        add(change)


def _elements(node: Expression) -> list[ast.expr]:
    return node.elts if isinstance(node, (ast.List, ast.Tuple)) else []


def _django_migration(node: ast.ClassDef, facts: Facts) -> None:
    declarations = dict(bindings(node.body))
    for item in _elements(declarations.get("dependencies")):
        if isinstance(item, ast.Tuple) and len(item.elts) == 2:
            app, name = map(literal, item.elts)
            facts.parents.append(f"{app}.{name}")
    for operation in _elements(declarations.get("operations")):
        if isinstance(operation, ast.Call):
            _django(facts, operation)


def migrations(tree: ast.Module, facts: Facts, sql: SQLReader) -> None:
    values = dict(bindings(tree.body))
    facts.revision = literal(values.get("revision"))
    facts.parents.extend(_strings(values.get("down_revision")))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "upgrade":
            _alembic(node.body, facts, sql)
        elif isinstance(node, ast.ClassDef) and node.name == "Migration":
            _django_migration(node, facts)
