"""Service links must survive any build order and go away with the evidence."""

from pathlib import Path

import pytest

from codebase_rag.graph_audit import collect_live_violations
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.test_database_schema import _build, _db

_CAPTURE = "+deployment,+io"
_API = {
    "server.py": """import os
from fastapi import FastAPI
app = FastAPI()

def limit():
    return os.getenv("RATE_LIMIT")

@app.get("/users")
def users():
    return limit(), os.environ["TOKEN"]
"""
}
_CLIENT = {
    "client.js": """export async function users() {
  const token = process.env.TOKEN;
  const key = process.env.RATE_LIMIT;
  return fetch("http://api:8000/users");
}
"""
}
_STACK = {
    "compose.yaml": """services:
  api:
    build: ../backend
    environment:
      RATE_LIMIT: 10
      TOKEN: one
    ports: ["8000:8000"]
  ui:
    image: ghcr.io/org/site:0.1
    environment: [TOKEN=two, token=lowercase, UNUSED=3]
"""
}
_RESOLUTION = """
MATCH (n:Resource {kind:'NETWORK'})-[r:RESOLVES_TO]->(e:Resource {kind:'ENDPOINT'})
RETURN n.name AS url,e.project AS project,r.resolution AS resolution
"""
_EXACT = {"url": "http://api:8000/users", "project": "backend", "resolution": "exact"}
_GUESS = {**_EXACT, "resolution": "heuristic"}


def _stack(root: Path, db: MemgraphIngestor, *, infra_first: bool = False) -> None:
    pytest.importorskip("tree_sitter_javascript")
    if infra_first:
        _build(root / "infra", db, "infra", _CAPTURE, _STACK)
    _build(root / "backend", db, "backend", _CAPTURE, _API)
    _build(root / "frontend", db, "site", _CAPTURE, _CLIENT)
    if not infra_first:
        _build(root / "infra", db, "infra", _CAPTURE, _STACK)


@pytest.mark.parametrize("infra_first", [True, False])
def test_host_config_and_builds_are_order_independent(
    tmp_path: Path, infra_first: bool
) -> None:
    with _db(tmp_path) as db:
        _stack(tmp_path, db, infra_first=infra_first)
        assert collect_live_violations(db.fetch_all) == []
        assert db.fetch_all(
            "MATCH (s:Service)-[b:BUILDS]->(p:Project) RETURN s.name AS service,p.name AS project,b.via AS via ORDER BY service"
        ) == [
            {"service": "api", "project": "backend", "via": "context"},
            {"service": "ui", "project": "site", "via": "image"},
        ]
        assert db.fetch_all(_RESOLUTION) == [_EXACT]
        assert db.fetch_all(
            "MATCH (k:ConfigKey)-[r:DEFINES_ENV]->(e:Resource) RETURN k.origin AS service,r.project AS project,e.name AS variable ORDER BY service,variable"
        ) == [
            {"service": "api", "project": "backend", "variable": "RATE_LIMIT"},
            {"service": "api", "project": "backend", "variable": "TOKEN"},
            {"service": "ui", "project": "site", "variable": "TOKEN"},
        ]


def test_exact_host_supersedes_a_different_project_named_like_the_host(
    tmp_path: Path,
) -> None:
    with _db(tmp_path) as db:
        _stack(tmp_path, db)
        _build(tmp_path / "api", db, "api", _CAPTURE, _API)
        assert db.fetch_all(_RESOLUTION) == [_EXACT]
        _build(
            tmp_path / "infra",
            db,
            "infra",
            _CAPTURE,
            {"compose.yaml": "services: {}\n"},
        )
        assert db.fetch_all(_RESOLUTION) == [{**_GUESS, "project": "api"}]
        assert not db.fetch_all(
            "MATCH (:ConfigKey)-[:DEFINES_ENV]->(r:Resource) RETURN r.name AS name"
        )


@pytest.mark.parametrize("url", ["http://[", "http://[::1/users", "//[users"])
def test_a_malformed_url_in_the_code_does_not_stop_the_run(
    tmp_path: Path, url: str
) -> None:
    pytest.importorskip("tree_sitter_javascript")
    client = _CLIENT["client.js"] + f'export const broken = () => fetch("{url}");\n'
    with _db(tmp_path) as db:
        _build(tmp_path / "infra", db, "infra", _CAPTURE, _STACK)
        _build(tmp_path / "backend", db, "backend", _CAPTURE, _API)
        _build(tmp_path / "frontend", db, "site", _CAPTURE, {"client.js": client})

        assert db.fetch_all(_RESOLUTION) == [_EXACT]
        assert db.fetch_all(
            "MATCH (f)-[:READS_FROM|WRITES_TO]->(n:Resource {kind:'NETWORK'}) WHERE n.name CONTAINS '[' RETURN DISTINCT n.name AS url"
        ) == [{"url": url}]


def test_without_manifests_the_heuristic_match_has_a_marker(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_javascript")
    with _db(tmp_path) as db:
        _build(tmp_path / "backend", db, "backend", _CAPTURE, _API)
        _build(tmp_path / "frontend", db, "site", _CAPTURE, _CLIENT)
        assert db.fetch_all(_RESOLUTION) == [_GUESS]


def test_same_database_requires_one_shared_injected_definition(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_sql")
    query = (
        "MATCH (a:Table)-[:SAME_TABLE]->(b:Table) RETURN a.project AS a,b.project AS b"
    )
    with _db(tmp_path) as db:
        for project in ("a", "b"):
            _build(
                tmp_path / project,
                db,
                project,
                "+deployment,+schema",
                {"schema.sql": "CREATE TABLE users (id INT);"},
            )
        shared = {
            "compose.yaml": """services:
  api: {build: ../a, env_file: db.env}
  jobs: {build: ../b, env_file: db.env}
""",
            "db.env": "DATABASE_URL=keep-this-out\n",
        }
        _build(tmp_path / "infra", db, "infra", "+deployment", shared)
        assert db.fetch_all(query) == [{"a": "a", "b": "b"}]
        separate = {
            "compose.yaml": """services:
  api: {build: ../a, environment: [DATABASE_URL=one]}
  jobs: {build: ../b, environment: [DATABASE_URL=two]}
"""
        }
        _build(tmp_path / "infra", db, "infra", "+deployment", separate)
        assert db.fetch_all(query) == []

        _build(tmp_path / "infra", db, "infra", "+deployment", shared)
        assert db.fetch_all(query) == [{"a": "a", "b": "b"}]
        assert db.delete_project("infra")
        assert not db.fetch_all(query)


def test_sibling_build_contexts_limit_readers_in_one_project(tmp_path: Path) -> None:
    from codebase_rag.deployment.inventory import Inventory
    from codebase_rag.deployment.reports import Reports

    files = {
        "compose.yaml": """services:
  api: {build: ./api, environment: [TOKEN=yes, JOBS=unused]}
  worker: {build: ./worker}
""",
        "api/server.py": "import os\ndef token(): return os.getenv('TOKEN')\n",
        "worker/job.py": "import os\ndef start(): return os.getenv('JOBS'),os.getenv('TOKEN')\n",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", _CAPTURE, files)
        index = Inventory(db.fetch_all)
        overview = Reports(index, "app")
        assert [(r["service"], r["key"]) for r in overview.unresolved()] == [
            ("service::app::worker", "JOBS"),
            ("service::app::worker", "TOKEN"),
        ]
        assert [d["key"] for d in overview.definitions(unused=True)] == ["JOBS"]
        assert [r["path"] for r in overview.readers("TOKEN")] == [
            "api/server.py",
            "worker/job.py",
        ]
        api = Reports(index, "app", service="service::app::api")
        assert api.unresolved() == []
        assert [r["path"] for r in api.readers("TOKEN")] == ["api/server.py"]
        assert api.readers("JOBS") == []
        assert db.fetch_all(
            "MATCH (k:ConfigKey)-[:DEFINES_ENV]->(:Resource) RETURN k.key AS name"
        ) == [{"name": "TOKEN"}]


def test_an_unmatched_image_does_not_hide_local_injections(tmp_path: Path) -> None:
    from codebase_rag.deployment.inventory import Inventory
    from codebase_rag.deployment.reports import Reports

    files = {
        "compose.yaml": "services:\n  task: {image: other, environment: [TOKEN=1]}\n",
        "run.py": "import os\ndef run(): return os.getenv('TOKEN'),os.getenv('EXTRA')\n",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", _CAPTURE, files)
        view = Reports(Inventory(db.fetch_all), "app")
        assert view.services()[0]["builds"] is None
        assert [(r["environment"], r["key"]) for r in view.unresolved()] == [
            ("compose:default", "EXTRA")
        ]


def test_targeted_code_sync_preserves_service_and_relinks_read(tmp_path: Path) -> None:
    from codebase_rag.graph_updater import GraphUpdater

    with _db(tmp_path) as db:
        root = tmp_path / "app"
        updater = _build(
            root,
            db,
            "app",
            _CAPTURE,
            {
                "compose.yml": "services:\n  app: {build: ., environment: [TOKEN=yes]}\n",
                "run.py": "def run(): pass\n",
            },
        )
        target = root / "run.py"
        target.write_text("import os\ndef run(): return os.getenv('TOKEN')\n")
        GraphUpdater(
            ingestor=db,
            repo_path=target,
            project_name="app",
            parsers=updater.parsers,
            queries=updater.queries,
            capture=updater.capture,
        ).run()
        assert db.fetch_all(
            "MATCH (s:Service)-[:INJECTS]->(:ConfigKey)-[:DEFINES_ENV]->(r:Resource) RETURN s.name AS service, r.name AS variable"
        ) == [{"service": "app", "variable": "TOKEN"}]


def test_deleting_the_last_manifest_retracts_host_evidence(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _stack(tmp_path, db)
        _build(tmp_path / "api", db, "api", _CAPTURE, _API)
        assert db.fetch_all(_RESOLUTION) == [_EXACT]
        assert not db.delete_project("infra", expected_root=str(tmp_path / "another"))
        assert db.fetch_all(_RESOLUTION) == [_EXACT]
        assert db.delete_project(
            "infra", expected_root=str((tmp_path / "infra").resolve())
        )
        assert db.fetch_all(_RESOLUTION) == [{**_GUESS, "project": "api"}]
        assert not db.fetch_all("MATCH (s:Service) RETURN s.name AS service")


def test_removing_the_last_reader_unanchors_a_configured_variable(
    tmp_path: Path,
) -> None:
    with _db(tmp_path) as db:
        _stack(tmp_path, db)
        assert db.delete_project("backend")
        assert db.delete_project("site")
        assert not db.fetch_all(
            "MATCH (r:Resource {kind:'ENV'}) RETURN r.name AS variable"
        )
        assert db.fetch_all("MATCH (s:Service) RETURN s.name AS service")


def test_unmapped_image_follows_only_matching_variables_in_scope(
    tmp_path: Path,
) -> None:
    from codebase_rag.deployment.inventory import Inventory
    from codebase_rag.deployment.reports import Reports

    with _db(tmp_path) as db:
        _build(
            tmp_path / "infra",
            db,
            "infra",
            _CAPTURE,
            {
                "compose.yaml": "services:\n  task: {image: other, environment: [TOKEN=1]}\n",
            },
        )
        _build(
            tmp_path / "app",
            db,
            "app",
            _CAPTURE,
            {
                "run.py": "import os\ndef run(): return os.getenv('TOKEN'),os.getenv('EXTRA')\n",
            },
        )
        index = Inventory(db.fetch_all)
        view = Reports(index, "infra")
        assert not view.definitions(unused=True)
        assert [use["caller"] for use in view.readers("TOKEN")] == ["app.run.run"]
        assert not view.readers("EXTRA")
        restricted = Reports(index, "infra", allowed=frozenset({"infra"}))
        assert not restricted.readers("TOKEN")
        assert [d["key"] for d in restricted.definitions(unused=True)] == ["TOKEN"]
