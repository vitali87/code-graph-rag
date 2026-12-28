"""SQLAlchemy and Django declarations, typed field access and Python SQL sinks."""

from __future__ import annotations

import ast
from collections.abc import Iterator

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
    migration_file,
    static_database_id,
    table_name,
)
from .py_common import (
    Expression,
    Function,
    app_label,
    argument,
    bindings,
    boolean,
    django_table,
    entry,
    field,
    keyword,
    last,
    literal,
    mapped_type,
)
from .py_migrations import migrations
from .sql import SQLReader

_SQL_SINKS = frozenset(
    {
        "execute",
        "executemany",
        "executescript",
        "exec_driver_sql",
        "raw",
        "read_sql",
        "read_sql_query",
        "fetch",
        "fetchrow",
        "fetchval",
    }
)
_CONNECTIONS = frozenset({"connect", "create_engine", "create_async_engine"})
_READ_FIELDS = frozenset(
    {
        "filter",
        "filter_by",
        "exclude",
        "get",
        "values",
        "values_list",
        "only",
        "order_by",
    }
)
_WRITE_FIELDS = frozenset({"create", "update", "get_or_create", "update_or_create"})
_LOADERS = frozenset(
    {
        "get",
        "get_or_404",
        "first",
        "last",
        "one",
        "one_or_none",
        "query",
        "filter",
        "filter_by",
        "all",
    }
)


def _declaration(facts: Facts, call: ast.Call) -> Change | None:
    name = literal(argument(call, 0, "name"))
    if not name:
        return None
    columns = tuple(
        attr.column
        for item in call.args[1:]
        if isinstance(item, ast.Call) and (attr := field(facts.path, item))
    )
    return Change(
        table_name(name, literal(keyword(call, "schema"))),
        Op.CREATE,
        Site(facts.path, call.lineno, call.col_offset),
        columns,
        end_line=call.end_lineno or call.lineno,
        kind=SourceKind.ORM,
    )


def _meta(node: ast.ClassDef) -> dict[str, Expression]:
    """The options a Django model declares in its `Meta`."""
    options: dict[str, Expression] = {}
    for part in node.body:
        if isinstance(part, ast.ClassDef) and part.name == "Meta":
            options.update(bindings(part.body))
    return options


def _mapped_attribute(path: str, name: str, annotation: ast.expr) -> Attribute | None:
    """`name: Mapped[str]` declares a column without a value."""
    kind, nullable = mapped_type(annotation)
    if not kind:
        return None
    where = Site(path, annotation.lineno, annotation.col_offset)
    return Attribute(name, Column(name, where, kind, nullable))


def _attributes(
    node: ast.ClassDef, values: dict[str, Expression], path: str
) -> Iterator[Attribute]:
    annotations = {
        part.target.id: part.annotation
        for part in node.body
        if isinstance(part, ast.AnnAssign) and isinstance(part.target, ast.Name)
    }
    for name, value in values.items():
        annotation = annotations.get(name)
        attr = None
        if isinstance(value, ast.Call):
            attr = field(path, value, name, annotation)
        elif value is None and annotation is not None:
            attr = _mapped_attribute(path, name, annotation)
        if attr:
            yield attr


def _model(node: ast.ClassDef, facts: Facts, bases: set[str]) -> Model | None:
    values = dict(bindings(node.body))
    parents = {last(base) for base in node.bases}
    django = "Model" in parents
    meta = _meta(node) if django else {}
    if boolean(meta.get("abstract")):
        return None
    table = literal(meta.get("db_table")) or literal(values.get("__tablename__"))
    schema = entry(values.get("__table_args__"), "schema")
    attrs = list(_attributes(node, values, facts.path))
    declared = values.get("__table__")
    if isinstance(declared, ast.Call) and last(declared) == "Table":
        if decl := _declaration(facts, declared):
            table = decl.table
            attrs.extend(Attribute(col.name, col) for col in decl.columns)
    origin = SourceKind.ORM
    if not table and django:
        table = django_table(app_label(facts.path), node.name)
    elif not table:
        if not parents & bases or not attrs:
            return None
        table = node.name.lower()
        origin = SourceKind.INFERRED
    return Model(
        node.name,
        table_name(table, schema),
        Site(facts.path, node.lineno, node.col_offset),
        tuple(attrs),
        origin,
        node.end_lineno or node.lineno,
    )


def _literal_sql(expr: Expression, strings: dict[str, str]) -> str:
    if isinstance(expr, ast.Name):
        return strings.get(expr.id, "")
    if isinstance(expr, ast.JoinedStr):
        return "".join(
            literal(val) if isinstance(val, ast.Constant) else DYNAMIC
            for val in expr.values
        )
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Mod)):
        if isinstance(expr.op, ast.Mod):
            return _literal_sql(expr.left, strings) + " " + DYNAMIC
        return (
            _literal_sql(expr.left, strings)
            + DYNAMIC
            + _literal_sql(expr.right, strings)
        )
    if isinstance(expr, ast.Call) and last(expr) == "text":
        return literal(argument(expr, 0, "text"))
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "format"
    ):
        return literal(expr.func.value) + " " + DYNAMIC
    return literal(expr)


def _members(expr: Expression) -> Iterator[str]:
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        for item in expr.elts:
            if name := literal(item):
                yield name


_CHAIN = frozenset(
    {
        "filter",
        "exclude",
        "order_by",
        "all",
        "distinct",
        "only",
        "defer",
        "select_related",
        "prefetch_related",
    }
)


def _managed(value: Expression) -> str:
    """The class whose `as_manager()` a model takes as its manager."""
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "as_manager"
        and isinstance(value.func.value, ast.Name)
    ):
        return value.func.value.id
    return ""


def _querysets(tree: ast.Module, models: set[str]) -> dict[str, str]:
    """An as_manager() class can be shared by several models. Never guess which."""
    mapped: dict[str, set[str]] = {}
    for item in tree.body:
        if isinstance(item, ast.ClassDef) and item.name in models:
            for _, value in bindings(item.body):
                if owner := _managed(value):
                    mapped.setdefault(owner, set()).add(item.name)
    return {
        name: next(iter(owners)) for name, owners in mapped.items() if len(owners) == 1
    }


def _chain(node: Expression, names: frozenset[str]) -> bool:
    while (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in names
    ):
        node = node.func.value
    return isinstance(node, ast.Name) and node.id == "self"


def _query_methods(node: ast.ClassDef) -> frozenset[str]:
    return _CHAIN | frozenset(
        method.name
        for method in node.body
        if isinstance(method, ast.FunctionDef)
        and len(method.body) == 1
        and isinstance(method.body[0], ast.Return)
        and _chain(method.body[0].value, _CHAIN)
    )


class _Queries(ast.NodeVisitor):
    def __init__(
        self, facts: Facts, reader: SQLReader, querysets: dict[str, str]
    ) -> None:
        self.facts = facts
        self.sql = reader
        self.types: dict[str, str] = {}
        self.strings: dict[str, str] = {}
        self.owner = ""
        self.querysets = querysets
        self.chain: frozenset[str] = frozenset()

    def _receiver(self, node: Expression) -> str:
        if isinstance(node, ast.Name):
            return self.types.get(node.id, node.id if node.id[:1].isupper() else "")
        if isinstance(node, ast.Attribute) and node.attr in ("query", "objects"):
            return self._receiver(node.value)
        if not isinstance(node, ast.Call):
            return ""
        name = last(node)
        if name[:1].isupper():
            return self.types.get(name, name)
        if name in _LOADERS and isinstance(node.func, ast.Attribute):
            if (
                name in ("query", "get")
                and node.args
                and last(node.args[0])[:1].isupper()
            ):
                return self._receiver(node.args[0])
            return self._receiver(node.func.value)
        return ""

    def _bind(
        self, target: ast.expr, value: Expression, annotation: Expression = None
    ) -> None:
        if not isinstance(target, ast.Name):
            return
        name = target.id
        self.types[name] = last(annotation) or self._receiver(value)
        self.strings[name] = _literal_sql(value, self.strings)

    def _use(
        self, model: str, member: str, node: ast.expr, write: bool = False
    ) -> None:
        if model and member:
            where = Site(self.facts.path, node.lineno, node.col_offset)
            self.facts.members.add(MemberUse(model, member, where, write))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.asname:
                self.types[alias.asname] = alias.name

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        previous, chain = self.owner, self.chain
        self.owner = node.name
        self.chain = (
            _query_methods(node) if self.owner in self.querysets else frozenset()
        )
        for part in node.body:
            if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.visit(part)
        self.owner, self.chain = previous, chain

    def _function(self, node: Function) -> None:
        types, strings = self.types, self.strings
        self.types, self.strings = types.copy(), strings.copy()
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            annotation = last(arg.annotation)
            self.types[arg.arg] = (
                self.owner
                if arg.arg in ("self", "cls")
                else self.types.get(annotation, annotation)
            )
            self.strings.pop(arg.arg, None)
        for stmt in node.body:
            self.visit(stmt)
        self.types, self.strings = types, strings

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._function(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        for target in node.targets:
            self._bind(target, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.generic_visit(node)
        self._bind(node.target, node.value, node.annotation)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Attribute):
            self._use(self._receiver(node.target.value), node.target.attr, node.target)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._use(
            self._receiver(node.value), node.attr, node, isinstance(node.ctx, ast.Store)
        )
        self.generic_visit(node)

    def _sql_call(self, node: ast.Call) -> None:
        sql = _literal_sql(
            argument(node, 0, "sql") or keyword(node, "query"), self.strings
        )
        where = Site(self.facts.path, node.lineno, node.col_offset)
        parameterized = (
            len(node.args) == 2
            and not node.keywords
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[1], (ast.List, ast.Tuple))
            and len(node.args[1].elts) == 1
        )
        self.facts.accesses.update(
            self.sql.accesses(sql, where, parameterized=parameterized)
        )

    def _connection(self, node: ast.Call) -> None:
        value = literal(
            argument(node, 0, "dsn")
            or keyword(node, "url")
            or keyword(node, "database")
        )
        if value and (db := static_database_id(value)):
            self.facts.database_ids.add(db)

    def _keywords(self, model: str, node: ast.Call, write: bool) -> None:
        """Use the fields a call names: `filter(owner__name="x")` reads `owner`."""
        for kw in node.keywords:
            if kw.arg:
                self._use(model, kw.arg.split("__", 1)[0], node, write)

    def _model_call(self, node: ast.Call, name: str, receiver: ast.expr) -> None:
        model = self._receiver(receiver)
        if name in _READ_FIELDS | _WRITE_FIELDS:
            if self.chain and _chain(receiver, self.chain):
                model = self.querysets[self.owner]
            self._keywords(model, node, name in _WRITE_FIELDS)
            for arg in node.args:
                self._use(model, literal(arg).lstrip("-"), node)
        elif name == "save":
            selection = keyword(node, "update_fields")
            for member in _members(selection) if selection else [WILDCARD]:
                self._use(model, member, node, True)
        elif name in ("add", "merge") and node.args:
            self._use(self._receiver(node.args[0]), WILDCARD, node, True)

    def visit_Call(self, node: ast.Call) -> None:
        name = last(node)
        if name in _SQL_SINKS:
            self._sql_call(node)
        elif name in _CONNECTIONS:
            self._connection(node)
        if isinstance(node.func, ast.Attribute):
            self._model_call(node, name, node.func.value)
        if name[:1].isupper():
            model = self.types.get(name, name)
            for kw in node.keywords:
                self._use(model, kw.arg or "", node, True)
        self.generic_visit(node)


def _declarations(tree: ast.Module, facts: Facts) -> None:
    """The tables and the models a module declares."""
    bases = {"Base", "DeclarativeBase"}
    for name, value in bindings(tree.body):
        if not isinstance(value, ast.Call):
            continue
        if last(value) == "declarative_base":
            bases.add(name)
        elif last(value) == "Table" and (decl := _declaration(facts, value)):
            facts.changes.append(decl)
    for node in (stmt for stmt in tree.body if isinstance(stmt, ast.ClassDef)):
        if "DeclarativeBase" in map(last, node.bases):
            bases.add(node.name)
        if model := _model(node, facts, bases):
            facts.models.append(model)


def read_python(source: bytes, facts: Facts, sql: SQLReader) -> None:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return
    if migration_file(facts.path) or any(
        isinstance(n, ast.FunctionDef) and n.name == "upgrade" for n in tree.body
    ):
        migrations(tree, facts, sql)
        if facts.changes or facts.revision:
            return
    _declarations(tree, facts)
    querysets = _querysets(tree, {model.name for model in facts.models})
    try:
        _Queries(facts, sql, querysets).visit(tree)
    except RecursionError:
        return
