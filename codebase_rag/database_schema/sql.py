"""DDL and DML from SQL trees. Reuse the indexer's bounded cache for scratch trees."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from pathlib import Path

from tree_sitter import Node, Parser

from ..ast_cache import BoundedASTCache
from ..constants import SupportedLanguage
from ..sql_names import normalize_sql_reference
from .facts import (
    DYNAMIC,
    WILDCARD,
    Access,
    Change,
    Column,
    Op,
    Site,
    SourceKind,
    migration_file,
    table_name,
)
from .trees import child, site, text, walk


def _lexemes(string: str) -> re.Pattern[str]:
    # Keep quoted values and comments opaque. In particular, a cast (::type)
    # must not be mistaken for a :name bind parameter. A comment, a string or
    # a bracket that is never closed runs to the end of the text: leaving it
    # out would have every later opening scan that far again.
    return re.compile(
        rf"""(?P<opaque>--[^\n]*|/\*(?:.*?\*/|.*)|'{string}*+')|(?P<open>'{string}*+)"""
        r"""|(?P<identifier>"(?:""|[^"])*"|`(?:``|[^`])*`|\[(?:\]\]|[^\]])++\])"""
        r"""|(?P<rest>\[(?:\]\]|[^\]])++\Z)"""
        r"""|(?P<bind>\?|%(?:\(\w+\))?s|\$\d+|(?<!:):[A-Za-z_]\w*|@[A-Za-z_]\w*)""",
        re.S,
    )


_ESCAPED = _lexemes(r"(?:''|\\.|[^'\\])")
_PLAIN = _lexemes(r"(?:''|[^'])")


def _lexeme(sql: str) -> re.Pattern[str]:
    """How `sql` spells its strings. Standard SQL ends `'C:\\'` at its second
    quote. Reading that backslash as an escape leaves a string open."""
    if "\\'" in sql and any(m.lastgroup == "open" for m in _ESCAPED.finditer(sql)):
        return _PLAIN
    return _ESCAPED


# Only a single literal target and value justify following the parameter
# into that column. A WHERE bind, multiple parameters or a computed value
# can still yield a write, but they do not prove which value it carries.
_SINGLE_BIND = re.compile(
    r"(?:INSERT INTO [\w.]+\(\w+\)VALUES\(#\)|UPDATE [\w.]+ SET \w+=#);?", re.I
)
_PUNCTUATION = re.compile(r"\s*([(),;=#])\s*")


def _single_bind(sql: str) -> bool:
    if "#" in sql:
        return False
    marked = _lexeme(sql).sub(lambda m: "#" if m.lastgroup == "bind" else m[0], sql)
    compact = _PUNCTUATION.sub(r"\1", " ".join(marked.split()))
    return _SINGLE_BIND.fullmatch(compact) is not None


_SQLSERVER = re.compile(r"(?:^|[./_-])(?:tsql|mssql|sqlserver)(?:[./_-]|$)", re.I)
# Stands for the parts of a query that only a run knows.
_UNKNOWN = "__cgr_dynamic__"
_IDENTIFIER = "identifier"
_REFERENCE = "object_reference"
_STATEMENT = "statement"
_COLUMNS = "column_definitions"
_COLUMN = "column_definition"
_CONSTRAINT = "constraint"
_NAME = "name"
_TYPE = "type"
_PRIMARY = "keyword_primary"
_NOT_NULL = {"keyword_not", "keyword_null"}


def _normalize(match: re.Match[str], brackets: bool) -> str:
    raw = match[0]
    if match.lastgroup == "bind":
        return "NULL"
    if raw[0] == raw[-1] == "'" and "\\" in raw:
        # The grammar reads backslashes in one way only. Nothing here reads
        # the string, but the lines below it keep their numbers.
        return "'" + "\n" * raw.count("\n") + "'"
    if match.lastgroup == "identifier" and (
        raw[0] == "`" or raw[0] == "[" and brackets
    ):
        value = raw[1:-1].replace(raw[-1] * 2, raw[-1])
        return '"' + value.replace('"', '""') + '"'
    return raw


def _reference(node: Node | None) -> str:
    return table_name(text(child(node, _REFERENCE)))


def _column(path: str, node: Node, keys: set[str]) -> Column | None:
    name = normalize_sql_reference(text(node.child_by_field_name(_NAME)))
    if not name or node.is_missing:
        return None
    attrs = {part.type for part in node.named_children}
    primary = name in keys or _PRIMARY in attrs
    data_type = text(node.child_by_field_name(_TYPE)).lower()
    nullable = False if primary or _NOT_NULL <= attrs else True
    return Column(name, site(path, node), data_type, nullable, primary)


def _columns(path: str, definitions: Node) -> tuple[Column, ...]:
    keys = {
        normalize_sql_reference(text(key.child_by_field_name(_NAME)))
        for clause in walk(definitions)
        if clause.type == _CONSTRAINT and child(clause, _PRIMARY)
        for key in walk(clause)
        if key.type == "column"
    }
    return tuple(
        column
        for part in definitions.named_children
        if part.type == _COLUMN and (column := _column(path, part, keys))
    )


def _alter(path: str, table: str, part: Node) -> Change | None:
    location = site(path, part)
    if part.type == "add_column":
        definition = child(part, _COLUMN)
        if definition and (column := _column(path, definition, set())):
            return Change(table, Op.ADD_COLUMN, location, (column,), name=column.name)
    if part.type == "rename_object":
        # A new name without a schema stays in the table's own.
        raw = text(child(part, _REFERENCE))
        if new_name := table_name(raw, table.rpartition(".")[0]):
            return Change(table, Op.RENAME, location, new_name=new_name)
    if part.type == "rename_column":
        old = normalize_sql_reference(text(part.child_by_field_name("old_name")))
        new = normalize_sql_reference(text(part.child_by_field_name("new_name")))
        if old and new:
            return Change(table, Op.RENAME_COLUMN, location, name=old, new_name=new)
    name = normalize_sql_reference(text(part.child_by_field_name(_NAME)))
    if name and part.type == "drop_column":
        return Change(table, Op.DROP_COLUMN, location, name=name)
    if (
        name
        and part.type == "alter_column"
        and (typ := part.child_by_field_name(_TYPE))
    ):
        changed = Column(name, location, text(typ).lower())
        return Change(table, Op.ALTER_TYPE, location, (changed,), name=name)
    return None


def _table_changes(path: str, node: Node, source: SourceKind) -> Iterator[Change]:
    if node.type not in ("create_table", "alter_table", "drop_table"):
        return
    if not (table := _reference(node)):
        return
    location = site(path, node)
    if node.type == "drop_table":
        yield Change(table, Op.DROP, location)
    elif node.type == "alter_table":
        for part in node.named_children:
            if change := _alter(path, table, part):
                yield change
    elif definitions := child(node, _COLUMNS):
        yield Change(
            table,
            Op.CREATE,
            location,
            _columns(path, definitions),
            end_line=node.end_point.row + 1,
            kind=source,
        )


def ddl(path: str, root: Node) -> Iterator[Change]:
    """Read top-level statements only. A routine body is not a migration."""
    source = SourceKind.MIGRATION if migration_file(path) else SourceKind.DDL
    for statement in root.named_children:
        if statement.type == _STATEMENT:
            for node in statement.named_children:
                yield from _table_changes(path, node, source)


def _relations(statement: Node) -> dict[str, str]:
    result: dict[str, str] = {}
    for node in walk(statement):
        if node.type not in ("relation", "from", "insert"):
            continue
        if not (table := _reference(node)):
            continue
        alias = normalize_sql_reference(text(node.child_by_field_name("alias")))
        result[alias or table.rsplit(".", 1)[-1]] = table
    return result


def _field(node: Node, aliases: dict[str, str]) -> tuple[str, str]:
    ref = normalize_sql_reference(text(child(node, _REFERENCE)))
    if ref:
        table = aliases.get(ref, ref if ref in aliases.values() else "")
    else:
        table = next(iter(aliases.values())) if len(aliases) == 1 else ""
    if node.type == "all_fields":
        # COUNT(*) reads rows without reading every column.
        parent = node.parent
        if parent and parent.parent and parent.parent.type == "invocation":
            return "", ""
        return table, WILDCARD
    name = (
        text(node) if node.type == "literal" else text(node.child_by_field_name(_NAME))
    )
    return table, normalize_sql_reference(name)


def _write_target(statement: Node) -> str:
    if insert := child(statement, "insert"):
        return _reference(insert)
    if update := child(statement, "update"):
        return _reference(child(update, "relation"))
    if child(statement, "delete"):
        return _reference(child(statement, "from"))
    return ""


def _inserted(statement: Node) -> Iterator[str]:
    """The columns an INSERT names."""
    insert = child(statement, "insert")
    columns = child(insert, "list") if insert else None
    for part in columns.named_children if columns else ():
        if part.type == "column":
            yield normalize_sql_reference(text(part))


def _names_a_field(node: Node) -> bool:
    if node.type in ("field", "all_fields"):
        return True
    return node.type == "literal" and text(node).startswith('"')


def _assigned(node: Node) -> bool:
    parent = node.parent
    return bool(
        parent
        and parent.type == "assignment"
        and parent.child_by_field_name("left") == node
    )


def _statement_accesses(
    statement: Node, where: Site, dynamic: bool
) -> Iterator[Access]:
    aliases = _relations(statement)
    target = _write_target(statement)
    if not aliases:
        if dynamic:
            yield Access(
                DYNAMIC,
                where,
                write=any(child(statement, k) for k in ("insert", "delete", "update")),
            )
        return
    for table in sorted(set(aliases.values())):
        yield Access(table, where, write=table == target)
    if dynamic or statement.has_error:
        return
    # Subqueries have distinct alias scopes. A name from the inner scope
    # must never be resolved against the outer table.
    if any(n.type in ("subquery", "cte") for n in walk(statement)):
        return
    if target:
        yield from (
            Access(target, where, column, True) for column in _inserted(statement)
        )
    for node in walk(statement):
        if _names_a_field(node):
            table, name = _field(node, aliases)
            if table and name:
                yield Access(table, where, name, _assigned(node))


class SQLReader:
    def __init__(self, parser: Parser | None) -> None:
        self._parser = parser
        self._cache = BoundedASTCache(max_entries=512, max_memory_mb=16)

    def _tree(self, sql: str, path: str) -> Node | None:
        if self._parser is None or not sql:
            return None
        brackets = (
            bool(_SQLSERVER.search(path))
            or "[" in sql
            and "]" in sql
            and "[]" not in sql
        )
        source = _lexeme(sql).sub(lambda m: _normalize(m, brackets), sql).encode()
        key = Path(hashlib.sha256(source).hexdigest())
        if cached := self._cache.load(key):
            return cached[0]
        root = self._parser.parse(source).root_node
        self._cache[key] = (root, SupportedLanguage.SQL)
        return root

    def changes(self, sql: str, path: str) -> Iterator[Change]:
        if root := self._tree(sql, path):
            yield from ddl(path, root)

    def accesses(
        self, sql: str, where: Site, *, parameterized: bool = False
    ) -> Iterator[Access]:
        dynamic = DYNAMIC in sql
        sql = sql.replace(DYNAMIC, _UNKNOWN)
        if not (root := self._tree(sql, where.path)):
            return
        single = parameterized and _single_bind(sql)
        for statement in root.named_children:
            if statement.type != _STATEMENT:
                continue
            for use in _statement_accesses(statement, where, dynamic):
                table = DYNAMIC if _UNKNOWN in use.table else use.table
                bound = single and use.write and bool(use.column)
                yield use._replace(table=table, single_bind=bound)
