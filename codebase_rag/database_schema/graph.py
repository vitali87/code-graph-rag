"""Publish one project's schema and link tables only with evidence of a shared database."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path, PurePosixPath

from tree_sitter import Parser

from .. import constants as cs
from ..language_spec import get_language_for_extension
from ..secure_files import ProjectFiles
from ..services import IngestorProtocol, QueryProtocol
from ..source_symbols import SourceSymbols
from ..types_defs import PropertyDict, PropertyValue
from ..utils.path_utils import cached_file_identity_posix
from ..utils.source_encoding import is_binary_source
from . import frameworks, models
from .catalog import Table, build_catalog
from .code import read_code
from .facts import Access, Change, Column, Facts, Model, Op, table_qn
from .python_reader import read_python
from .sharing import sharing_groups
from .sql import SQLReader

_L = cs.SupportedLanguage
_SCRIPT = (_L.JS, _L.TS, _L.TSX)
_LANGUAGES = (_L.PYTHON, _L.SQL, _L.JAVA, _L.GO, _L.CSHARP, *_SCRIPT)
_PRISMA = "prisma"
_RAILS_SCHEMA = "schema.rb"
_MAX_BYTES = 8 * 1024 * 1024
_DELETE = (
    "MATCH (n:Table {project: $project}) DETACH DELETE n",
    "MATCH (n:Column {project: $project}) DETACH DELETE n",
)
_SHARED = (
    "MATCH (t:Table) WHERE t.project <> $project "
    "RETURN t.qualified_name AS qn, t.schema AS schema, t.name AS name, "
    "t.project AS project, t.database_ids AS database_ids"
)
_N = cs.NodeLabel
_R = cs.RelationshipType
type Ref = tuple[str, str, PropertyValue]


def clear_schema(db: QueryProtocol, project: str) -> None:
    for query in _DELETE:
        db.execute_write(query, {cs.KEY_PROJECT: project})


def _link(
    sink: IngestorProtocol,
    db: QueryProtocol,
    project: str,
    local: set[str],
    databases: set[str],
) -> None:
    peers = {p for group in sharing_groups() if project in group for p in group}
    if not (databases or peers):
        return
    for row in db.fetch_all(_SHARED, {cs.KEY_PROJECT: project}):
        table = f"{row.get('schema')}.{row.get('name')}"
        other = row.get("qn")
        if table not in local or not isinstance(other, str):
            continue
        candidates = row.get("database_ids")
        shared = (
            isinstance(candidates, list)
            and len(candidates) == 1
            and isinstance(candidates[0], str)
            and candidates[0] in databases
        )
        if not shared and str(row.get(cs.KEY_PROJECT)) not in peers:
            continue
        left, right = sorted((table_qn(project, table), other))
        sink.ensure_relationship_batch(
            (_N.TABLE, cs.KEY_QUALIFIED_NAME, left),
            _R.SAME_TABLE,
            (_N.TABLE, cs.KEY_QUALIFIED_NAME, right),
        )


class _Writer:
    """Writes the tables of one project, and what the code does with them."""

    def __init__(
        self,
        sink: IngestorProtocol,
        project: str,
        root: Path,
        symbols: SourceSymbols,
        languages: Mapping[str, str],
    ) -> None:
        self.sink = sink
        self.project = project
        self.root = root
        self.symbols = symbols
        self.languages = languages

    def write(self, table: Table, databases: set[str]) -> None:
        qn = table_qn(self.project, table.name)
        ref: Ref = (_N.TABLE, cs.KEY_QUALIFIED_NAME, qn)
        self._table(ref, qn, table, databases)
        for column in table.columns.values():
            self._column(ref, qn, column)
        for change in table.history:
            self._change(ref, change)
        for model in table.models:
            self._model(ref, model)
        for access in sorted(table.accesses):
            self._access(ref, qn, access, access.column in table.columns)

    def _table(self, ref: Ref, qn: str, table: Table, databases: set[str]) -> None:
        schema, _, name = table.name.rpartition(".")
        props: PropertyDict = {
            cs.KEY_QUALIFIED_NAME: qn,
            cs.KEY_NAME: name,
            "schema": schema,
            cs.KEY_PROJECT: self.project,
            cs.KEY_PATH: table.site.path,
            cs.KEY_START_LINE: table.site.line,
            cs.KEY_END_LINE: table.end_line,
            "source_kind": table.kind.value,
        }
        if databases:
            props["database_ids"] = sorted(databases)
        self.sink.ensure_node_batch(_N.TABLE, props)
        owner: Ref = (_N.PROJECT, cs.KEY_NAME, self.project)
        self.sink.ensure_relationship_batch(owner, _R.HAS_TABLE, ref)

    def _column(self, table: Ref, qn: str, column: Column) -> None:
        identity = f"{qn}.{column.name}"
        props: PropertyDict = {
            cs.KEY_QUALIFIED_NAME: identity,
            cs.KEY_NAME: column.name,
            cs.KEY_PROJECT: self.project,
            cs.KEY_PATH: column.site.path,
            cs.KEY_START_LINE: column.site.line,
        }
        if column.data_type:
            props["data_type"] = column.data_type
        if column.nullable is not None:
            props["nullable"] = column.nullable
        if column.primary is not None:
            props["is_primary_key"] = column.primary
        self.sink.ensure_node_batch(_N.COLUMN, props)
        self.sink.ensure_relationship_batch(
            table, _R.HAS_COLUMN, (_N.COLUMN, cs.KEY_QUALIFIED_NAME, identity)
        )

    def _change(self, table: Ref, change: Change) -> None:
        path = cached_file_identity_posix(self.root / change.site.path)
        source: Ref = (_N.FILE, cs.KEY_ABSOLUTE_PATH, path)
        props: PropertyDict = {"step": change.step}
        if change.op == Op.CREATE:
            self.sink.ensure_relationship_batch(source, _R.DEFINES_TABLE, table, props)
            return
        props |= {"op": change.op.value, cs.KEY_LINE: change.site.line}
        if change.name:
            props["column"] = change.name
        if change.new_name:
            props["to_name"] = change.new_name
        self.sink.ensure_relationship_batch(source, _R.ALTERS_TABLE, table, props)

    def _model(self, table: Ref, model: Model) -> None:
        if symbol := self.symbols.model(model.site.path, model.name, model.site.line):
            props: PropertyDict = {
                "fields": [a.column.name for a in model.fields],
                "field_types": [a.column.data_type for a in model.fields],
            }
            self.sink.ensure_relationship_batch(symbol.ref(), _R.MAPS_TO, table, props)

    def _access(self, table: Ref, qn: str, access: Access, known: bool) -> None:
        """Record a use of a column, or of the table where the table has no
        column of that name."""
        where = access.site
        if not (caller := self.symbols.caller(where.path, where.line)):
            return
        props: PropertyDict = {
            cs.KEY_LINE: where.line,
            cs.KEY_COL: where.col,
            cs.KEY_VIA: access.via.value,
            "language": self.languages[where.path],
        }
        if known:
            target: Ref = (_N.COLUMN, cs.KEY_QUALIFIED_NAME, f"{qn}.{access.column}")
            relation = _R.WRITES_COLUMN if access.write else _R.READS_COLUMN
            if access.single_bind:
                props["bind_site"] = cs.SQL_BIND_SITE.format(
                    line=where.line, col=where.col
                )
        else:
            target = table
            relation = _R.WRITES_TABLE if access.write else _R.READS_TABLE
            props["column"] = access.column
        self.sink.ensure_relationship_batch(caller.ref(), relation, target, props)


def _parse(
    data: bytes,
    facts: Facts,
    sql: SQLReader,
    parsers: Mapping[cs.SupportedLanguage, Parser],
) -> None:
    language = facts.language
    if is_binary_source(data):
        return
    if language == _PRISMA:
        frameworks.prisma(data.decode(errors="replace"), facts)
    elif PurePosixPath(facts.path).name == _RAILS_SCHEMA:
        frameworks.rails(data.decode(errors="replace"), facts)
    elif language == _L.SQL:
        facts.changes.extend(sql.changes(data.decode(errors="replace"), facts.path))
    elif language == _L.PYTHON:
        read_python(data, facts, sql)
    elif parser := parsers.get(_L(language)):
        tree = parser.parse(data)
        models.declarations(tree.root_node, facts)
        for node, call in read_code(tree.root_node, facts, sql):
            if language in _SCRIPT:
                frameworks.javascript(facts, node, call)


def _read(
    root: Path,
    paths: Sequence[tuple[Path, str]],
    parsers: Mapping[cs.SupportedLanguage, Parser],
) -> list[Facts]:
    sql = SQLReader(parsers.get(cs.SupportedLanguage.SQL))
    files: list[Facts] = []
    with closing(ProjectFiles(root)) as source:
        for file, path in sorted(paths, key=lambda p: p[1]):
            ext = file.suffix.lower()
            language = get_language_for_extension(ext)
            if (
                language not in _LANGUAGES
                and ext != f".{_PRISMA}"
                and file.name != _RAILS_SCHEMA
            ):
                continue
            try:
                with source.open_bytes(root.resolve() / path, resolve=False) as stream:
                    data = stream.read(_MAX_BYTES + 1)
            except FileNotFoundError:
                continue
            if len(data) <= _MAX_BYTES:
                facts = Facts(path, language or ext.lstrip("."))
                _parse(data, facts, sql, parsers)
                files.append(facts)
    models.bind_external_names(files)
    return files


def index_schema(
    sink: IngestorProtocol,
    graph: IngestorProtocol,
    project: str,
    root: Path,
    paths: Sequence[tuple[Path, str]],
    parsers: Mapping[cs.SupportedLanguage, Parser],
    symbols: SourceSymbols,
) -> None:
    """Plan before replacing anything. A changed migration can affect any file."""
    files = _read(root, paths, parsers)
    catalog = build_catalog(files)
    databases = {d for f in files for d in f.database_ids}
    # Without a table-to-connection binding a second DSN makes the
    # association ambiguous. An explicit workspace declaration still wins.
    if len(databases) > 1:
        databases.clear()
    languages = {f.path: f.language for f in files}
    if isinstance(graph, QueryProtocol):
        clear_schema(graph, project)
    writer = _Writer(sink, project, root, symbols, languages)
    for table in catalog.values():
        writer.write(table, databases)
    if isinstance(graph, QueryProtocol):
        _link(sink, graph, project, set(catalog), databases)
    sink.flush_all()
