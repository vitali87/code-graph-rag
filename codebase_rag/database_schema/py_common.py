"""Read Python declarations as syntax, without evaluating calls or defaults."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from pathlib import PurePosixPath

from .facts import Attribute, Column, Site, data_type

type Function = ast.FunctionDef | ast.AsyncFunctionDef
type Expression = ast.expr | None


def literal(node: Expression) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return ""


def last(node: Expression) -> str:
    if isinstance(node, ast.Call):
        return last(node.func)
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else literal(node)


def keyword(call: ast.Call, name: str) -> Expression:
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def argument(call: ast.Call, index: int, key: str) -> Expression:
    return call.args[index] if index < len(call.args) else keyword(call, key)


def boolean(node: Expression) -> bool | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    return None


def bindings(body: Iterable[ast.stmt]) -> Iterator[tuple[str, Expression]]:
    for node in body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    yield target.id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            yield node.target.id, node.value


def app_label(path: str) -> str:
    parent = PurePosixPath(path).parent
    if parent.name in ("migrations", "models"):
        parent = parent.parent
    return parent.name


def django_table(app: str, name: str) -> str:
    return f"{app}_{name.lower()}" if app else name.lower()


def mapped_type(annotation: Expression) -> tuple[str, bool | None]:
    if not isinstance(annotation, ast.Subscript) or last(annotation.value) != "Mapped":
        return "", None
    inner = annotation.slice
    if isinstance(inner, ast.Subscript) and last(inner.value) == "Optional":
        return data_type(last(inner.slice)), True
    if isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.BitOr):
        for side, value in ((inner.left, inner.right), (inner.right, inner.left)):
            if isinstance(side, ast.Constant) and side.value is None:
                return data_type(last(value)), True
    return data_type(last(inner)), False


def field(
    path: str, call: ast.Call, name: str = "", annotation: Expression = None
) -> Attribute | None:
    where = Site(path, call.lineno, call.col_offset)
    primary = boolean(keyword(call, "primary_key"))
    kind = last(call)
    if kind in ("Column", "mapped_column"):
        db_name = literal(argument(call, 0, "name")) or literal(keyword(call, "name"))
        index = 1 if call.args and literal(call.args[0]) else 0
        declared = last(argument(call, index, "type_"))
        inferred, optional = mapped_type(annotation)
        declared = declared or inferred
        nullable = boolean(keyword(call, "nullable"))
        if nullable is None:
            nullable = optional
        if declared == "ForeignKey":
            declared = ""
    elif kind.endswith("Field") or kind in ("ForeignKey", "OneToOneField"):
        db_name = literal(keyword(call, "db_column"))
        declared = kind
        if kind in ("ForeignKey", "OneToOneField"):
            db_name = db_name or name + "_id"
            declared = ""
        nullable = boolean(keyword(call, "null")) or False
    else:
        return None
    if not (db_name or name):
        return None
    column = Column(
        db_name or name,
        where,
        data_type(declared),
        False if primary else nullable,
        primary,
    )
    return Attribute(name or db_name, column)
