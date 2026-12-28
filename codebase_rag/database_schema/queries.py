"""Scoped read queries. Follow SAME_TABLE only for cross-project CLI analyses."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import TypedDict

from .. import constants as cs
from ..graph_query import QueryFn
from ..types_defs import ResultRow, ResultValue
from .facts import Op, data_type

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
_HANDLERS = """
MATCH (h)-[:EXPOSES]->(e:Resource {kind:'ENDPOINT'})
WHERE h.qualified_name IN $qns AND e.project = $project
RETURN h.qualified_name AS handler,e.name AS endpoint
"""
_CALLERS = """
MATCH (caller)-[:CALLS]->(f)
WHERE f.qualified_name IN $qns AND caller.qualified_name STARTS WITH $project_prefix
RETURN DISTINCT caller.qualified_name AS caller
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


def _handlers(fetch: QueryFn, project: str, start: str) -> list[str]:
    seen: set[str] = set()
    found: set[str] = set()
    pending = {start}
    while pending:
        current = sorted(pending)
        seen.update(current)
        for row in fetch(_HANDLERS, {cs.KEY_PROJECT: project, cs.KEY_QNS: current}):
            found.add(f"{row['handler']} ({row['endpoint']})")
        pending = {
            str(row["caller"])
            for row in fetch(
                _CALLERS, {cs.KEY_QNS: current, cs.KEY_PROJECT_PREFIX: project + "."}
            )
        } - seen
    return sorted(found)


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
        return uses

    def _uses(self, table: str, column: str) -> list[Use]:
        if self._accesses is None:
            self._accesses = self._collect()
        return sorted(
            (
                use
                for link in self._groups[table]
                for use in self._accesses.get((link, column), [])
            ),
            key=_sort_key,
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
        uses = self._uses(qn, column)
        if not uses and not any(row[cs.KEY_NAME] == column for row in self.columns(qn)):
            raise SchemaError(f"Unknown column {target!r} in {self.project!r}.")
        return self._with_handlers(uses)

    def _with_handlers(self, uses: list[Use]) -> list[Use]:
        for use in uses:
            key = use["project"], use["caller"]
            if key not in self._handlers:
                self._handlers[key] = _handlers(self.fetch, *key)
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
