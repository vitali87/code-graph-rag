"""Publish one project's schema and link tables only with evidence of a shared database."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path

from tree_sitter import Parser

from .. import constants as cs
from ..language_spec import get_language_for_extension
from ..secure_files import ProjectFiles
from ..services import IngestorProtocol, QueryProtocol
from ..source_symbols import SourceSymbols
from ..types_defs import PropertyDict, PropertyValue
from ..utils.path_utils import cached_file_identity_posix
from . import frameworks, models
from .catalog import Table, build_catalog
from .code import read_code
from .facts import Facts, Op, table_qn
from .python_reader import read_python
from .sharing import sharing_groups
from .sql import SQLReader

_L = cs.SupportedLanguage
_SCRIPT = (_L.JS, _L.TS, _L.TSX)
_LANGUAGES = (_L.PYTHON, _L.SQL, _L.JAVA, _L.GO, _L.CSHARP, *_SCRIPT)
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


def _emit_table(
    sink: IngestorProtocol,
    project: str,
    root: Path,
    table: Table,
    databases: set[str],
    symbols: SourceSymbols,
    languages: dict[str, str],
) -> None:
    qn = table_qn(project, table.name)
    ref: Ref = (_N.TABLE, cs.KEY_QUALIFIED_NAME, qn)
    schema, _, name = table.name.rpartition(".")
    props: PropertyDict = {
        cs.KEY_QUALIFIED_NAME: qn,
        cs.KEY_NAME: name,
        "schema": schema,
        cs.KEY_PROJECT: project,
        cs.KEY_PATH: table.site.path,
        cs.KEY_START_LINE: table.site.line,
        cs.KEY_END_LINE: table.end_line,
        "source_kind": table.kind.value,
    }
    if databases:
        props["database_ids"] = sorted(databases)
    sink.ensure_node_batch(_N.TABLE, props)
    sink.ensure_relationship_batch(
        (_N.PROJECT, cs.KEY_NAME, project), _R.HAS_TABLE, ref
    )
    for col in table.columns.values():
        identity = f"{qn}.{col.name}"
        values: PropertyDict = {
            cs.KEY_QUALIFIED_NAME: identity,
            cs.KEY_NAME: col.name,
            cs.KEY_PROJECT: project,
            cs.KEY_PATH: col.site.path,
            cs.KEY_START_LINE: col.site.line,
        }
        if col.data_type:
            values["data_type"] = col.data_type
        if col.nullable is not None:
            values["nullable"] = col.nullable
        if col.primary is not None:
            values["is_primary_key"] = col.primary
        sink.ensure_node_batch(_N.COLUMN, values)
        sink.ensure_relationship_batch(
            ref, _R.HAS_COLUMN, (_N.COLUMN, cs.KEY_QUALIFIED_NAME, identity)
        )
    for change in table.history:
        source: Ref = (
            _N.FILE,
            cs.KEY_ABSOLUTE_PATH,
            cached_file_identity_posix(root / change.site.path),
        )
        if change.op == Op.CREATE:
            sink.ensure_relationship_batch(
                source, _R.DEFINES_TABLE, ref, {"step": change.step}
            )
        else:
            details: PropertyDict = {
                "step": change.step,
                "op": change.op.value,
                cs.KEY_LINE: change.site.line,
            }
            if change.name:
                details["column"] = change.name
            if change.new_name:
                details["to_name"] = change.new_name
            sink.ensure_relationship_batch(source, _R.ALTERS_TABLE, ref, details)
    for model in table.models:
        if symbol := symbols.model(model.site.path, model.name, model.site.line):
            sink.ensure_relationship_batch(
                symbol.ref(),
                _R.MAPS_TO,
                ref,
                {
                    "fields": [a.column.name for a in model.fields],
                    "field_types": [a.column.data_type for a in model.fields],
                },
            )
    for access in sorted(table.accesses):
        caller = symbols.caller(access.site.path, access.site.line)
        if not caller:
            continue
        location: PropertyDict = {
            cs.KEY_LINE: access.site.line,
            cs.KEY_COL: access.site.col,
            cs.KEY_VIA: access.via.value,
            "language": languages[access.site.path],
        }
        if access.column in table.columns:
            target: Ref = (_N.COLUMN, cs.KEY_QUALIFIED_NAME, f"{qn}.{access.column}")
            if access.single_bind:
                location["bind_site"] = cs.SQL_BIND_SITE.format(
                    line=access.site.line, col=access.site.col
                )
            relation = _R.WRITES_COLUMN if access.write else _R.READS_COLUMN
        else:
            target = ref
            relation = _R.WRITES_TABLE if access.write else _R.READS_TABLE
            location["column"] = access.column
        sink.ensure_relationship_batch(caller.ref(), relation, target, location)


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
                and ext != ".prisma"
                and file.name != "schema.rb"
            ):
                continue
            try:
                with source.open_bytes(root.resolve() / path, resolve=False) as stream:
                    data = stream.read(_MAX_BYTES + 1)
            except FileNotFoundError:
                continue
            if len(data) > _MAX_BYTES:
                continue
            facts = Facts(path, language or ext.lstrip("."))
            if ext == ".prisma":
                frameworks.prisma(data.decode(errors="replace"), facts)
            elif file.name == "schema.rb":
                frameworks.rails(data.decode(errors="replace"), facts)
            elif language == _L.SQL:
                facts.changes.extend(sql.changes(data.decode(errors="replace"), path))
            elif language == _L.PYTHON:
                read_python(data, facts, sql)
            elif language and (parser := parsers.get(language)):
                tree = parser.parse(data)
                models.declarations(tree.root_node, facts)
                for node, call in read_code(tree.root_node, facts, sql):
                    if language in _SCRIPT:
                        frameworks.javascript(facts, node, call)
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
    for table in catalog.values():
        _emit_table(sink, project, root, table, databases, symbols, languages)
    if isinstance(graph, QueryProtocol):
        _link(sink, graph, project, set(catalog), databases)
    sink.flush_all()
