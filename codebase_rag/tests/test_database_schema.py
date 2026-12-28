"""Schema capture replays migrations without importing project code."""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag.capture import resolve_capture
from codebase_rag.graph_dialects import get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services import IngestorProtocol
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tools.code_retrieval import CodeRetriever

_FILES = {
    "V1__create.sql": """CREATE TABLE users (
  id INTEGER PRIMARY KEY,
  email TEXT NOT NULL,
  nickname TEXT
);
""",
    "V2__add.sql": "ALTER TABLE users ADD COLUMN old_code INT;",
    "V3__rename.sql": "ALTER TABLE users RENAME COLUMN old_code TO code;",
    "V4__drop.sql": "ALTER TABLE users DROP COLUMN nickname;",
    "V10__type.sql": "ALTER TABLE users ALTER COLUMN code TYPE text;",
    "users.py": """from sqlalchemy.orm import DeclarativeBase, mapped_column

class Base(DeclarativeBase): pass

class User(Base):
    __tablename__ = "users"
    id = mapped_column(Integer, primary_key=True)
    email = mapped_column(String)
    nickname = mapped_column(String)

def save(user: User, email, cursor):
    user.email = email
    cursor.execute("SELECT nickname FROM users WHERE id = %s", [user.id])

def unknown(value):
    return value.email
""",
}


def _build(
    root: Path,
    sink: IngestorProtocol,
    project: str = "api",
    capture: str = "+schema",
    files: dict[str, str] | None = None,
    *,
    force: bool = False,
) -> GraphUpdater:
    if any(name.endswith(".sql") for name in (files or _FILES)):
        pytest.importorskip("tree_sitter_sql")
    root.mkdir(exist_ok=True)
    for name, source in (files or _FILES).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(source)
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=sink,
        repo_path=root,
        project_name=project,
        parsers=parsers,
        queries=queries,
        capture=resolve_capture(capture.split(",") if capture else []),
    )
    updater.run(force=force)
    return updater


def _db(root: Path) -> MemgraphIngestor:
    return MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect("sqlite"),
        sqlite_path=str(root / "graph.sqlite"),
    )


@pytest.mark.asyncio
async def test_table_snippet_reads_the_creating_migration(tmp_path: Path) -> None:
    root = tmp_path / "api"
    with _db(tmp_path) as db:
        _build(root, db)
        retriever = CodeRetriever(str(root), db)
        snippet = await retriever.find_code_snippet("table::api::public.users")
        assert snippet.found
        assert snippet.source_code.strip() == _FILES["V1__create.sql"].strip()


def test_migration_head_and_historical_column_use(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db)
        assert db.fetch_all("MATCH (t:Table) RETURN t.qualified_name AS qn") == [
            {"qn": "table::api::public.users"}
        ]
        assert db.fetch_all(
            "MATCH (:Table)-[:HAS_COLUMN]->(c:Column) "
            "RETURN c.name AS name, c.data_type AS type ORDER BY name"
        ) == [
            {"name": "code", "type": "text"},
            {"name": "email", "type": "text"},
            {"name": "id", "type": "integer"},
        ]
        assert db.fetch_all(
            "MATCH (f:File)-[a:ALTERS_TABLE]->(:Table) "
            "RETURN f.path AS path, a.op AS op ORDER BY path"
        ) == [
            {"path": "V10__type.sql", "op": "alter_type"},
            {"path": "V2__add.sql", "op": "add_column"},
            {"path": "V3__rename.sql", "op": "rename_column"},
            {"path": "V4__drop.sql", "op": "drop_column"},
        ]
        assert db.fetch_all(
            "MATCH (m:Class)-[:MAPS_TO]->(:Table) RETURN m.name AS model"
        ) == [{"model": "User"}]
        assert db.fetch_all(
            "MATCH (w)-[r:WRITES_COLUMN]->(c:Column) "
            "RETURN w.name AS writer, r.via AS via, c.name AS field"
        ) == [{"writer": "save", "via": "orm", "field": "email"}]
        assert db.fetch_all(
            "MATCH (r)-[:READS_COLUMN]->(c:Column) RETURN DISTINCT c.name AS field"
        ) == [{"field": "id"}]
        assert db.fetch_all(
            "MATCH (r)-[a:READS_TABLE]->(:Table) WHERE a.column = 'nickname' "
            "RETURN r.name AS reader"
        ) == [{"reader": "save"}]


def test_schema_is_opt_in(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, capture="")
        assert db.fetch_all("MATCH (t:Table) RETURN t.name AS table_name") == []


def test_binary_and_scoped_export_include_columns(tmp_path: Path) -> None:
    import json

    from codebase_rag.graph_loader import GraphLoader
    from codebase_rag.services.protobuf_service import ProtobufFileIngestor
    from codec import schema_pb2 as pb

    root = tmp_path / "api"
    target = tmp_path / "snapshot"
    target.mkdir()
    _build(root, ProtobufFileIngestor(str(target), repo_path=str(root)))
    index = pb.GraphCodeIndex.FromString((target / "index.bin").read_bytes())
    assert {n.column.name for n in index.nodes if n.HasField("column")} == {
        "id",
        "email",
        "code",
    }
    assert {
        (r.source_id, r.target_id)
        for r in index.relationships
        if r.type == pb.Relationship.WRITES_COLUMN
    } == {("api.users.save", "table::api::public.users.email")}
    with _db(tmp_path) as db:
        _build(root, db)
        exported = db.export_graph_to_dict(["api"])
    saved = tmp_path / "graph.json"
    saved.write_text(json.dumps(exported))
    graph = GraphLoader(str(saved))
    assert len(graph.find_nodes_by_label("Column")) == 3
    assert len(graph.find_nodes_by_label("Table")) == 1
    assert sum(e["type"] == "ALTERS_TABLE" for e in exported["relationships"]) == 4
    assert sum(e["type"] == "HAS_COLUMN" for e in exported["relationships"]) == 3


def test_incremental_ddl_change_retargets_unchanged_reader(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        root = tmp_path / "api"
        updater = _build(root, db)
        path = root / "V4__drop.sql"
        path.write_text("-- keep nickname\n")
        updater.reingest([path])
        read = (
            "MATCH (r)-[:READS_COLUMN]->(c:Column {name:'nickname'}) "
            "RETURN r.name AS reader"
        )
        assert db.fetch_all(read) == [{"reader": "save"}]
        path.write_text(_FILES[path.name])
        updater.reingest([path])
        assert db.fetch_all(read) == []
        assert db.fetch_all("MATCH (n:Column) RETURN count(n) AS total") == [
            {"total": 3}
        ]


def test_dsn_identity_and_project_deletion_are_scoped(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        for project in ("api", "jobs", "other"):
            root = tmp_path / project
            root.mkdir()
            database = "shop" if project != "other" else "other"
            (root / "db.py").write_text(
                f"import psycopg\nconn = psycopg.connect('postgres://alice:private@db/{database}')\n"
            )
            _build(root, db, project)
        assert db.fetch_all(
            "MATCH (a:Table)-[:SAME_TABLE]->(b:Table) RETURN a.project AS a,b.project AS b"
        ) == [{"a": "api", "b": "jobs"}]
        assert "alice:private" not in str(db.export_graph_to_dict())
        db.delete_project("api")
        assert db.fetch_all(
            "MATCH (t:Table)-[:HAS_COLUMN]->(c) RETURN t.project AS p, count(c) AS n ORDER BY p"
        ) == [{"p": "jobs", "n": 3}, {"p": "other", "n": 3}]
        assert db.fetch_all("MATCH (c:Column {project:'api'}) RETURN c.name AS n") == []


def test_workspace_requires_an_explicit_database_group(
    tmp_path: Path, monkeypatch
) -> None:
    from codebase_rag.config import settings
    from codebase_rag.workspaces.models import (
        SharedDatabase,
        WorkspaceConfig,
        WorkspaceRepo,
    )
    from codebase_rag.workspaces.storage import save_workspace

    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "home")
    projects = ["api", "jobs", "other"]
    save_workspace(
        WorkspaceConfig(
            name="production",
            repos=[
                WorkspaceRepo(path=str(tmp_path / p), project_name=p) for p in projects
            ],
            shared_databases=[SharedDatabase(name="main", projects=["api", "jobs"])],
        )
    )
    with _db(tmp_path) as db:
        for project in projects:
            _build(tmp_path / project, db, project)
        assert db.fetch_all(
            "MATCH (a:Table)-[:SAME_TABLE]->(b:Table) RETURN a.project AS a,b.project AS b"
        ) == [{"a": "api", "b": "jobs"}]


@pytest.mark.parametrize("force", [False, True])
def test_removing_capture_clears_old_columns(tmp_path: Path, force: bool) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db)
        _build(tmp_path / "api", db, capture="", force=force)
        assert db.fetch_all("MATCH (c:Column) RETURN c.name AS name") == []
        assert db.fetch_all("MATCH (t:Table) RETURN t.name AS name") == []


def test_multiple_connections_require_explicit_sharing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag.config import settings
    from codebase_rag.workspaces.models import (
        SharedDatabase,
        WorkspaceConfig,
        WorkspaceRepo,
    )
    from codebase_rag.workspaces.storage import save_workspace

    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "home")
    both = {
        **_FILES,
        "connect.py": 'a=connect("postgres://db/shop")\nb=connect("postgres://db/orders")',
    }
    config = WorkspaceConfig(
        name="w",
        repos=[
            WorkspaceRepo(path=str(tmp_path / p), project_name=p)
            for p in ("api", "jobs")
        ],
    )
    query = "MATCH (a:Table)-[:SAME_TABLE]->(b:Table) RETURN a.name AS name"
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=both)
        updater = _build(
            tmp_path / "jobs",
            db,
            "jobs",
            files={**_FILES, "db.py": 'conn=connect("postgres://db/shop")'},
        )
        assert db.fetch_all(query) == []
        config.shared_databases = [
            SharedDatabase(name="main", projects=["api", "jobs"])
        ]
        save_workspace(config)
        updater.run()
        assert db.fetch_all(query) == [{"name": "users"}]
        config.shared_databases = []
        save_workspace(config)
        updater.run()
        assert db.fetch_all(query) == []


def test_graph_schema_guide_covers_every_label_relationship_and_group() -> None:
    from codebase_rag import constants as cs

    text = (
        Path(__file__).resolve().parents[2] / "docs/architecture/graph-schema.md"
    ).read_text(encoding="utf-8")
    for section, index, values in (
        ("node_schemas", 1, cs.NodeLabel),
        ("relationship_schemas", 2, cs.RelationshipType),
        ("capture_groups", 1, cs.CaptureGroup),
    ):
        body = text.split(f"<!-- SECTION:{section} -->", 1)[1].split(
            "<!-- /SECTION:", 1
        )[0]
        table = [line for line in body.splitlines() if line.startswith("|")]
        documented = {
            row.split("|")[index].strip().split()[0].strip("`") for row in table[2:]
        }
        assert documented == {item.value for item in values}, section


def test_detached_columns_follow_project_ownership_after_interrupted_sync(
    tmp_path: Path,
) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db)
        _build(tmp_path / "nested", db, "api.v2")
        db.execute_write(
            "MATCH (p:Project {name:'api'})-[link:HAS_TABLE]->(t:Table) DELETE link"
        )
        db.execute_write(
            "MATCH (t:Table {project:'api'})-[link:HAS_COLUMN]->(c) DELETE link"
        )
        db.delete_project("api")
        for label, count in (("Table", 1), ("Column", 3)):
            assert db.fetch_all(
                f"MATCH (n:{label}) RETURN n.project AS owner,count(n) AS n"
            ) == [{"owner": "api.v2", "n": count}]


def test_captured_schema_conforms_to_graph_audit(tmp_path: Path, mock_ingestor) -> None:
    from codebase_rag.graph_audit import collect_violations
    from codebase_rag.types_defs import GraphNodeRecord, GraphRelRecord

    _build(tmp_path / "api", mock_ingestor, force=True)
    nodes = [
        GraphNodeRecord(str(c.args[0]), c.args[1])
        for c in mock_ingestor.ensure_node_batch.call_args_list
    ]
    rels = [
        GraphRelRecord(c.args[0], str(c.args[1]), c.args[2])
        for c in mock_ingestor.ensure_relationship_batch.call_args_list
    ]
    assert any(r[1] == "WRITES_COLUMN" for r in rels)
    assert collect_violations(nodes, rels) == []


def _sync_one(root: Path, db: MemgraphIngestor, name: str, capture: str) -> None:
    parsers, queries = load_parsers()
    GraphUpdater(
        db,
        root / name,
        parsers,
        queries,
        project_name="api",
        capture=resolve_capture([capture]),
    ).run()


def _schema(db: MemgraphIngestor) -> list[list[object]]:
    return [
        [list(row.values()) for row in db.fetch_all(query)]
        for query in (
            "MATCH (:Table)-[:HAS_COLUMN]->(c:Column) RETURN c.name AS name, "
            "c.data_type AS type ORDER BY name",
            "MATCH (f:File)-[a:ALTERS_TABLE]->(:Table) "
            "RETURN f.path AS path, a.op AS op ORDER BY path",
            "MATCH (m:Class)-[:MAPS_TO]->(:Table) RETURN m.name AS model",
            "MATCH (f)-[a:READS_COLUMN|WRITES_COLUMN]->(c:Column) "
            "RETURN f.name AS reader, c.name AS name, type(a) AS kind "
            "ORDER BY reader, name, kind",
        )
    ]


def test_syncing_one_file_keeps_the_rest_of_the_schema(tmp_path: Path) -> None:
    root = tmp_path / "api"
    with _db(tmp_path) as db:
        _build(root, db)
        before = _schema(db)
        assert all(before[:3])
        (root / "users.py").write_text(_FILES["users.py"] + "\n# touched\n")
        _sync_one(root, db, "users.py", "+schema")
        assert _schema(db) == before
        # A migration the graph does not hold yet is read once it is synced.
        (root / "V11__more.sql").write_text("ALTER TABLE users ADD COLUMN a INT;")
        (root / "V12__more.sql").write_text("ALTER TABLE users ADD COLUMN b INT;")
        _sync_one(root, db, "V11__more.sql", "+schema")
        names = {row[0] for row in _schema(db)[0]}
        assert names == {"a", "code", "email", "id"}
