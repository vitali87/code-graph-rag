"""Read Python declarations as syntax, without evaluating calls or defaults."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from pathlib import PurePosixPath
from typing import NamedTuple

from .facts import Attribute, Column, Site, data_type

type Function = ast.FunctionDef | ast.AsyncFunctionDef
type Expression = ast.expr | None

_DJANGO_LINKS = ("ForeignKey", "OneToOneField")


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


def entry(node: Expression, key: str) -> str:
    """The text a literal dictionary holds under a key."""
    if not isinstance(node, ast.Dict):
        return ""
    found = [
        v for k, v in zip(node.keys, node.values, strict=True) if literal(k) == key
    ]
    return literal(found[-1]) if found else ""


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


class _Declared(NamedTuple):
    """What a call says of the column it declares."""

    name: str
    kind: str
    nullable: bool | None


def _sqlalchemy_column(call: ast.Call, annotation: Expression) -> _Declared:
    name = literal(argument(call, 0, "name")) or literal(keyword(call, "name"))
    index = 1 if call.args and literal(call.args[0]) else 0
    inferred, optional = mapped_type(annotation)
    kind = last(argument(call, index, "type_")) or inferred
    nullable = boolean(keyword(call, "nullable"))
    return _Declared(
        name,
        "" if kind == "ForeignKey" else kind,
        optional if nullable is None else nullable,
    )


def _django_column(call: ast.Call, name: str, kind: str) -> _Declared:
    column = literal(keyword(call, "db_column"))
    nullable = boolean(keyword(call, "null")) or False
    if kind in _DJANGO_LINKS:
        return _Declared(column or f"{name}_id", "", nullable)
    return _Declared(column, kind, nullable)


def field(
    path: str, call: ast.Call, name: str = "", annotation: Expression = None
) -> Attribute | None:
    kind = last(call)
    if kind in ("Column", "mapped_column"):
        declared = _sqlalchemy_column(call, annotation)
    elif kind.endswith("Field") or kind in _DJANGO_LINKS:
        declared = _django_column(call, name, kind)
    else:
        return None
    if not (declared.name or name):
        return None
    primary = boolean(keyword(call, "primary_key"))
    column = Column(
        declared.name or name,
        Site(path, call.lineno, call.col_offset),
        data_type(declared.kind),
        False if primary else declared.nullable,
        primary,
    )
    return Attribute(name or declared.name, column)
