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
    table = bound or table_name(raw, literal(keyword(call, "schema")))
    if not table:
        return
    index = 0 if bound else 1
    name = literal(argument(call, index, "column_name"))
    add = facts.changes.append
    if op == "create_table":
        columns = tuple(
            attr.column
            for expr in call.args[index:]
            if isinstance(expr, ast.Call) and (attr := field(path, expr))
        )
        add(
            Change(table, Op.CREATE, loc, columns, end_line=call.end_lineno or loc.line)
        )
    elif op == "add_column":
        expr = argument(call, index, "column")
        if isinstance(expr, ast.Call) and (attr := field(path, expr)):
            add(Change(table, Op.ADD_COLUMN, loc, (attr.column,), attr.column.name))
    elif op == "drop_column" and name:
        add(Change(table, Op.DROP_COLUMN, loc, name=name))
    elif op == "alter_column" and name:
        if new := literal(keyword(call, "new_column_name")):
            add(Change(table, Op.RENAME_COLUMN, loc, name=name, new_name=new))
            name = new
        if kind := last(keyword(call, "type_")):
            col = Column(name, loc, data_type(kind))
            add(Change(table, Op.ALTER_TYPE, loc, (col,), name))
    elif op == "rename_table":
        new = literal(argument(call, 1, "new_table_name"))
        if new:
            add(
                Change(
                    table,
                    Op.RENAME,
                    loc,
                    new_name=table_name(new, table.rsplit(".", 1)[0]),
                )
            )
    elif op == "drop_table":
        add(Change(table, Op.DROP, loc))


def _alembic(body: list[ast.stmt], facts: Facts, sql: SQLReader) -> None:
    for node in body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Attribute) and last(call.func.value) == "op":
                _alembic_call(facts, sql, call, "")
        elif isinstance(node, ast.With) and len(node.items) == 1:
            item = node.items[0]
            expr = item.context_expr
            if not isinstance(expr, ast.Call) or last(expr) != "batch_alter_table":
                continue
            table = table_name(
                literal(argument(expr, 0, "table_name")),
                literal(keyword(expr, "schema")),
            )
            for stmt in node.body:
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                    call = stmt.value
                    if (
                        table
                        and isinstance(call.func, ast.Attribute)
                        and last(call.func.value) == last(item.optional_vars)
                    ):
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
        options = keyword(call, "options")
        if isinstance(options, ast.Dict):
            for k, v in zip(options.keys, options.values, strict=True):
                if literal(k) == "db_table" and literal(v):
                    table = table_name(literal(v))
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


def migrations(tree: ast.Module, facts: Facts, sql: SQLReader) -> None:
    values = dict(bindings(tree.body))
    facts.revision = literal(values.get("revision"))
    facts.parents.extend(_strings(values.get("down_revision")))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "upgrade":
            _alembic(node.body, facts, sql)
        if not isinstance(node, ast.ClassDef) or node.name != "Migration":
            continue
        declarations = dict(bindings(node.body))
        deps = declarations.get("dependencies")
        if isinstance(deps, (ast.List, ast.Tuple)):
            for item in deps.elts:
                if isinstance(item, ast.Tuple) and len(item.elts) == 2:
                    facts.parents.append(
                        f"{literal(item.elts[0])}.{literal(item.elts[1])}"
                    )
        ops = declarations.get("operations")
        if isinstance(ops, (ast.Tuple, ast.List)):
            for operation in ops.elts:
                if isinstance(operation, ast.Call):
                    _django(facts, operation)
