"""Scoped read queries. Follow SAME_TABLE only for cross-project CLI analyses."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import TypedDict

from .. import constants as cs
from ..graph_query import QueryFn
from ..types_defs import ResultRow, ResultValue
from ..upstream import handlers
from .facts import WILDCARD, Op, data_type

_TABLES = """
MATCH (t:Table {project:$project})
RETURN t.qualified_name AS qualified_name, t.name AS name, t.schema AS schema,
       t.source_kind AS source_kind,t.path AS path,t.start_line AS start_line
ORDER BY qualified_name
"""
_COLUMNS = """
MATCH (t:Table {project:$project})-[:HAS_COLUMN]->(c:Column)
RETURN t.qualified_name AS table_qn, c.qualified_name AS qualified_name, c.name AS name,
       c.data_type AS data_type,c.nullable AS nullable,c.is_primary_key AS is_primary_key,
       c.path AS path,c.start_line AS start_line
ORDER BY qualified_name
"""
_MODELS = """
MATCH (m)-[r:MAPS_TO]->(t:Table {project:$project})
RETURN m.qualified_name AS model, t.qualified_name AS table_qn,
       r.fields AS fields, r.field_types AS field_types, t.source_kind AS source_kind
ORDER BY table_qn, model
"""
_LINKS = """
MATCH (a:Table)-[:SAME_TABLE]->(b:Table)
WHERE a.qualified_name IN $qns OR b.qualified_name IN $qns
RETURN a.qualified_name AS a,b.qualified_name AS b, a.project AS source, b.project AS target
"""
_ACCESS = """
MATCH (f)-[r:READS_COLUMN|WRITES_COLUMN]->(c:Column)<-[:HAS_COLUMN]-(t:Table)
WHERE t.qualified_name IN $qns
RETURN t.project AS project,t.qualified_name AS table_qn, c.name AS column_name,
       f.qualified_name AS caller,f.path AS path,r.line AS line,r.col AS col,
       r.language AS language,r.via AS via,type(r) AS kind
UNION ALL
MATCH (f)-[r:READS_TABLE|WRITES_TABLE]->(t:Table)
WHERE t.qualified_name IN $qns
RETURN t.project AS project,t.qualified_name AS table_qn,r.column AS column_name,
       f.qualified_name AS caller,f.path AS path,r.line AS line,r.col AS col,
       r.language AS language,r.via AS via,type(r) AS kind
"""
_MIGRATIONS = """
MATCH (f:File)-[m:ALTERS_TABLE]->(t:Table {project:$project})
RETURN t.qualified_name AS table_qn, f.path AS path, m.op AS op, m.step AS step,
       m.column AS column_name, m.to_name AS to_name, m.line AS line
ORDER BY step, path, line
"""
_MIGRATION_FILES = """
MATCH (f:File)-[m:ALTERS_TABLE|DEFINES_TABLE]->(:Table {project:$project})
RETURN f.path AS path, m.step AS step ORDER BY step, path
"""
_UNSAFE = frozenset({Op.DROP_COLUMN, Op.RENAME_COLUMN, Op.ALTER_TYPE})
_WRITES = frozenset(
    {cs.RelationshipType.WRITES_COLUMN, cs.RelationshipType.WRITES_TABLE}
)


class SchemaError(ValueError):
    """The requested identity is ambiguous or absent from the captured schema."""


class Use(TypedDict):
    caller: str
    project: str
    language: str
    path: str
    line: int
    col: int
    via: str
    write: bool
    handlers: list[str]


class Impact(TypedDict):
    project: str
    language: str
    readers: list[Use]
    writers: list[Use]


class MigrationImpact(TypedDict):
    path: str
    line: int
    table: str
    column: str
    op: str
    to_name: str
    uses: list[Use]


def _int(value: ResultValue) -> int:
    return value if isinstance(value, int) else 0


def _strings(value: ResultValue) -> list[str]:
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def _groups(
    fetch: QueryFn, tables: Sequence[str], projects: set[str]
) -> dict[str, set[str]]:
    groups = {t: {t} for t in tables}
    frontier = set(tables)
    while frontier:
        pending: set[str] = set()
        for row in fetch(_LINKS, {cs.KEY_QNS: sorted(frontier)}):
            projects.update((str(row["source"]), str(row["target"])))
            left, right = str(row["a"]), str(row["b"])
            for a, b in ((left, right), (right, left)):
                if a not in groups:
                    continue
                if b not in groups:
                    pending.add(b)
                    groups[b] = groups[a]
                    groups[a].add(b)
        frontier = pending
    return groups


def _sort_key(use: Use) -> tuple[str, str, str, str, int, int, bool, str]:
    return (
        use["project"],
        use["language"],
        use["caller"],
        use["path"],
        use["line"],
        use["col"],
        use["write"],
        use["via"],
    )


def grouped(uses: list[Use]) -> list[Impact]:
    groups: dict[tuple[str, str], Impact] = {}
    for use in uses:
        project, language = use["project"], use["language"]
        item = groups.setdefault(
            (project, language),
            Impact(project=project, language=language, readers=[], writers=[]),
        )
        (item["writers"] if use["write"] else item["readers"]).append(use)
    return list(groups.values())


class Schema:
    def __init__(self, fetch: QueryFn, project: str, *, shared: bool = False) -> None:
        self.fetch = fetch
        self.project = project
        self.params = {cs.KEY_PROJECT: project}
        self.tables = fetch(_TABLES, self.params)
        names = [str(r[cs.KEY_QUALIFIED_NAME]) for r in self.tables]
        self.projects = {project}
        self._groups = (
            _groups(fetch, names, self.projects) if shared else {t: {t} for t in names}
        )
        self._accesses: dict[tuple[str, str], list[Use]] | None = None
        self._live: set[tuple[str, str]] = set()
        self._handlers: dict[tuple[str, str], list[str]] = {}

    def table(self, name: str) -> str:
        matches = [
            str(t[cs.KEY_QUALIFIED_NAME])
            for t in self.tables
            if name
            in (t[cs.KEY_QUALIFIED_NAME], t[cs.KEY_NAME], f"{t['schema']}.{t['name']}")
        ]
        if len(matches) != 1:
            raise SchemaError(
                f"Expected one table matching {name!r} in {self.project!r}, found {len(matches)}."
            )
        return matches[0]

    def for_model(self, qn: str) -> list[ResultRow]:
        return [row for row in self.fetch(_MODELS, self.params) if row["model"] == qn]

    def live_models(self) -> set[str]:
        """Any access, including table-only SQL and another service, keeps a model live."""
        accessed = {
            str(row["table_qn"])
            for row in self.fetch(_ACCESS, {cs.KEY_QNS: sorted(self._groups)})
        }
        return {
            str(model["model"])
            for model in self.fetch(_MODELS, self.params)
            if self._groups[str(model["table_qn"])] & accessed
        }

    def _index(self) -> dict[tuple[str, str], list[Use]]:
        """Every use of the linked tables, by table and column."""
        if self._accesses is None:
            self._accesses = self._collect()
        return self._accesses

    def _collect(self) -> dict[tuple[str, str], list[Use]]:
        uses: dict[tuple[str, str], list[Use]] = defaultdict(list)
        if not self._groups:
            return uses
        for row in self.fetch(_ACCESS, {cs.KEY_QNS: sorted(self._groups)}):
            name = str(row["table_qn"])
            column = str(row["column_name"] or "")
            if not column:
                continue
            uses[name, column].append(
                Use(
                    caller=str(row["caller"]),
                    project=str(row["project"]),
                    language=str(row["language"]),
                    path=str(row["path"]),
                    line=_int(row["line"]),
                    col=_int(row["col"]),
                    via=str(row["via"]),
                    write=str(row["kind"]) in _WRITES,
                    handlers=[],
                )
            )
        self._live = {
            (str(row["table_qn"]), str(row[cs.KEY_NAME]))
            for project in sorted(self.projects)
            for row in self.fetch(_COLUMNS, {cs.KEY_PROJECT: project})
        }
        return uses

    def _uses(self, table: str, column: str) -> list[Use]:
        """The uses of a column that `table` has or had.

        A `SELECT *` is linked to every column of its own project's table.
        One that is gone from there, or that only another project's
        migrations know, it may still unpack.
        """
        uses = self._named_uses(table, column)
        for link in self._groups[table]:
            if (link, column) not in self._live:
                uses.extend(self._index().get((link, WILDCARD), []))
        return sorted(uses, key=_sort_key)

    def _named_uses(self, table: str, column: str) -> list[Use]:
        index = self._index()
        return [
            use for link in self._groups[table] for use in index.get((link, column), [])
        ]

    def _known(self, table: str, column: str) -> bool:
        return (table, column) in self._live or any(
            (str(row["table_qn"]), str(row["column_name"])) == (table, column)
            for row in self.fetch(_MIGRATIONS, self.params)
        )

    def columns(self, table: str | None = None) -> list[ResultRow]:
        qn = self.table(table) if table else None
        rows = []
        for row in self.fetch(_COLUMNS, self.params):
            key = str(row["table_qn"])
            if qn and qn != key:
                continue
            uses = self._uses(key, str(row["name"]))
            writes = sum(u["write"] for u in uses)
            row["reads"] = len(uses) - writes
            row["writes"] = writes
            rows.append(row)
        return rows

    def impact(self, target: str) -> list[Use]:
        table, _, column = target.rpartition(".")
        qn = self.table(table)
        uses = self._named_uses(qn, column)
        if self._known(qn, column):
            uses = self._uses(qn, column)
        elif not uses:
            raise SchemaError(f"Unknown column {target!r} in {self.project!r}.")
        return self._with_handlers(sorted(uses, key=_sort_key))

    def _with_handlers(self, uses: list[Use]) -> list[Use]:
        for use in uses:
            key = use["project"], use["caller"]
            if key not in self._handlers:
                self._handlers[key] = handlers(self.fetch, *key)
            use["handlers"] = self._handlers[key]
        return uses

    def migration(self, path: str) -> list[MigrationImpact]:
        # Replay order is authoritative: a later Alembic revision can
        # sort before its parent by filename.
        files: dict[str, int] = {}
        for row in self.fetch(_MIGRATION_FILES, self.params):
            files.setdefault(str(row["path"]), len(files))

        def select(value: str) -> str:
            if value in files:
                return value
            matches = [p for p in files if PurePosixPath(p).name == value]
            if len(matches) != 1:
                raise SchemaError(
                    f"Unknown or ambiguous migration {value!r} in {self.project!r}."
                )
            return matches[0]

        start, sep, end = path.partition("..")
        lower = files[select(start)]
        upper = files[select(end)] if sep else lower
        if lower > upper:
            raise SchemaError("The migration range is reversed.")
        result: list[MigrationImpact] = []
        for row in self.fetch(_MIGRATIONS, self.params):
            file = str(row["path"])
            if str(row["op"]) not in _UNSAFE or not lower <= files[file] <= upper:
                continue
            table, column = str(row["table_qn"]), str(row["column_name"])
            result.append(
                MigrationImpact(
                    table=table,
                    column=column,
                    op=str(row["op"]),
                    to_name=str(row["to_name"] or ""),
                    path=file,
                    line=_int(row["line"]),
                    uses=self._with_handlers(self._uses(table, column)),
                )
            )
        return result

    def drift(self) -> list[ResultRow]:
        columns: dict[str, dict[str, str]] = defaultdict(dict)
        for col in self.fetch(_COLUMNS, self.params):
            columns[str(col["table_qn"])][str(col["name"])] = str(
                col["data_type"] or ""
            )
        result: list[ResultRow] = []
        for row in self.fetch(_MODELS, self.params):
            if row["source_kind"] not in ("migration", "ddl"):
                continue
            table = str(row["table_qn"])
            actual = columns[table]
            expected = dict(
                zip(_strings(row["fields"]), _strings(row["field_types"]), strict=True)
            )
            for key in sorted(set(actual) | set(expected)):
                left, right = expected.get(key), actual.get(key)
                if left is None:
                    kind = "missing_field"
                elif right is None:
                    kind = "missing_column"
                elif left and right and data_type(left) != data_type(right):
                    kind = "type_mismatch"
                else:
                    continue
                result.append(
                    {
                        "model": row["model"],
                        "table": table,
                        "column": key,
                        "kind": kind,
                        "model_type": left,
                        "column_type": right,
                    }
                )
        return result
