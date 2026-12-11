"""Issue #2412: a project name never contains the qualified-name separator.

Qualified names are `<project>.<package path>.<module>.<symbol>`, and nodes
MERGE on `qualified_name`. A project named `acme.web` and a project `acme`
with a `web/` package therefore produced the same `acme.web.views` Module:
one node owned by two repositories, carrying whichever path was written last
and DEFINING functions from both. The default name was sanitised; an explicit
`--project-name` was stored verbatim.
"""

from __future__ import annotations

import json
import re
from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from loguru import logger
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import logs as ls
from codebase_rag.cli import app
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.structural_check import indexed_scope
from codebase_rag.types_defs import PropertyDict, ResultRow
from codebase_rag.utils.path_utils import derive_project_name, project_name_error
from codebase_rag.workspaces import (
    WorkspaceError,
    add_repo,
    create_workspace,
    load_workspace,
)
from codebase_rag.workspaces.models import WorkspaceRepo
from evals import cgr_graph
from evals.cgr_graph import _StatefulIngestor

runner = CliRunner()


@pytest.fixture(autouse=True)
def _temp_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from codebase_rag.config import settings

    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cgr-home")
    return tmp_path / "cgr-home"


@pytest.fixture
def sync() -> Generator[MagicMock, None, None]:
    with (
        patch("codebase_rag.cli.connect_memgraph") as connect,
        patch("codebase_rag.cli._update_and_validate_models"),
        patch("codebase_rag.cli.main_single_query"),
        patch("codebase_rag.cli._run_graph_sync") as run_graph_sync,
    ):
        connect.return_value.__enter__ = MagicMock(return_value=MagicMock())
        connect.return_value.__exit__ = MagicMock(return_value=False)
        yield run_graph_sync


def _start(repo: Path, *extra: str) -> list[str]:
    return ["start", "--repo-path", str(repo), "--no-start-stack", *extra]


def test_project_name_validation_and_cli_refusal(
    sync: MagicMock, tmp_path: Path
) -> None:
    for bad, suggestion in (
        ("acme.web", "acme_web"),
        ("a..b.", "a_b"),
        (".hidden", "hidden"),
    ):
        err = project_name_error(bad)
        assert err is not None
        assert f"'{suggestion}'" in err
    for ok in ("acme", "acme_web", "my-repo__4bd9a922"):
        assert project_name_error(ok) is None

    for extra in (
        ("--update-graph", "--project-name", "acme.web"),
        ("--project-name", "acme.web", "--ask-agent", "hi"),
    ):
        res = runner.invoke(app, _start(tmp_path, *extra))
        assert res.exit_code == 2, res.output
        assert "acme_web" in res.output, res.output
        sync.assert_not_called()

    for name in ("acme", "acme_web", "acme-web", "Acme2"):
        res = runner.invoke(
            app, _start(tmp_path, "--update-graph", "--project-name", name)
        )
        assert res.exit_code == 0, res.output
        assert sync.call_args.kwargs["project_name"] == name

    dotted_repo = tmp_path / "acme.web"
    dotted_repo.mkdir()
    res = runner.invoke(app, _start(dotted_repo, "--update-graph"))
    assert res.exit_code == 0, res.output
    assert sync.call_args.kwargs["project_name"] == derive_project_name(dotted_repo)


def test_workspace_refuses_dotted_project_names_and_syncs_plain(
    sync: MagicMock, tmp_path: Path
) -> None:
    create_workspace("mono")
    with pytest.raises(WorkspaceError, match="acme_web"):
        add_repo("mono", str(tmp_path), project_name="acme.web")
    assert load_workspace("mono").repos == []

    cli_res = runner.invoke(
        app, ["workspace", "add-repo", "mono", str(tmp_path), "-p", "acme.web"]
    )
    assert cli_res.exit_code == 1
    assert "acme_web" in cli_res.output

    _, kept = add_repo("mono", str(tmp_path), project_name="acme_web")
    assert kept.project_name == "acme_web"

    plain, dotted = tmp_path / "plain", tmp_path / "frontend"
    plain.mkdir()
    dotted.mkdir()
    create_workspace(
        "legacy",
        repos=[
            WorkspaceRepo(path=str(plain), project_name="acme"),
            WorkspaceRepo(path=str(dotted), project_name="acme.web"),
        ],
    )
    legacy_res = runner.invoke(
        app, _start(plain, "--workspace", "legacy", "--ask-agent", "hi")
    )
    assert legacy_res.exit_code == 1
    assert "acme.web" in legacy_res.output
    assert "acme_web" in legacy_res.output
    sync.assert_not_called()

    create_workspace("clean")
    add_repo("clean", str(plain), project_name="acme")
    add_repo("clean", str(dotted), project_name="acme_web")
    ok_res = runner.invoke(
        app, _start(plain, "--workspace", "clean", "--ask-agent", "hi")
    )
    assert ok_res.exit_code == 0, ok_res.output
    assert sync.call_count == 2


def _index(root: Path, store: _StatefulIngestor, name: str | None) -> None:
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=name,
    ).run(force=True)


def _defined_by(store: _StatefulIngestor, module_qn: str) -> set[str]:
    return {
        str(edge[4])
        for edge in store.keyed_edges
        if edge[2] == "DEFINES" and edge[1] == module_qn
    }


def test_dotted_directory_default_naming_avoids_collisions(tmp_path: Path) -> None:
    frontend = tmp_path / "acme.web"
    frontend.mkdir()
    (frontend / "views.py").write_text("def render_page():\n    return 1\n")
    underscored = tmp_path / "acme_web"
    underscored.mkdir()
    (underscored / "views.py").write_text("def list_users():\n    return 1\n")
    monorepo = tmp_path / "monorepo"
    (monorepo / "web").mkdir(parents=True)
    (monorepo / "web" / "__init__.py").write_text("")
    (monorepo / "web" / "views.py").write_text("def start_server():\n    return 2\n")
    billing = tmp_path / "billing"
    billing.mkdir()
    (billing / "views.py").write_text("def charge():\n    return 1\n")

    store = _StatefulIngestor()
    _index(frontend, store, None)
    _index(underscored, store, None)
    _index(monorepo, store, "acme")
    _index(billing, store, None)

    frontend_name = derive_project_name(frontend)
    projects = {uid for label, uid in store.nodes if label == cs.NodeLabel.PROJECT}
    assert projects == {frontend_name, "acme_web", "acme", "billing"}
    assert _defined_by(store, "acme.web.views") == {"acme.web.views.start_server"}
    assert _defined_by(store, f"{frontend_name}.views") == {
        f"{frontend_name}.views.render_page"
    }
    assert _defined_by(store, "acme_web.views") == {"acme_web.views.list_users"}


def _module_qns(store: _StatefulIngestor) -> set[str]:
    return {
        str(uid) for label, uid in store.nodes if label == cs.NodeLabel.MODULE.value
    }


class _Retiring(_StatefulIngestor):
    """Records the projects a run retires, and the modules present then."""

    def __init__(self) -> None:
        super().__init__()
        self.deleted: list[str] = []
        self.calls: list[str] = []
        self.modules_at_retirement: set[str] = set()

    def _record(self, project_name: str) -> None:
        self.deleted.append(project_name)
        self.calls.append("graph")
        self.modules_at_retirement = _module_qns(self)

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        if query == cq.CYPHER_RETIRE_PROJECT and params is not None:
            self._record(str(params[cs.KEY_PROJECT_NAME]))
        super().execute_write(query, params)

    def delete_project(self, project_name: str) -> None:
        self._record(project_name)
        project = (cs.NodeLabel.PROJECT.value, project_name)
        doomed = {project} | self._reachable(
            project, cgr_graph._PROJECT_CONTAINMENT_RELS
        )
        for node in set(doomed):
            doomed |= self._reachable(node, cgr_graph._PROJECT_DEFINED_RELS)
        self._detach_delete(doomed)


def _legacy_project(store: _StatefulIngestor, name: str, root: Path | None) -> None:
    properties: dict[str, str] = {cs.KEY_NAME: name}
    if root is not None:
        properties[cs.KEY_ROOT_PATH] = str(root.resolve())
    store.nodes[(cs.NodeLabel.PROJECT, name)] = properties


@pytest.fixture
def dotted_checkout(tmp_path: Path) -> Path:
    root = tmp_path / "acme.web"
    root.mkdir()
    (root / "views.py").write_text("def render_page():\n    return 1\n")
    return root


def test_legacy_dotted_project_retirement_and_ownership_guards(
    dotted_checkout: Path, tmp_path: Path
) -> None:
    store = _Retiring()
    _legacy_project(store, "acme.web", dotted_checkout)
    _index(dotted_checkout, store, None)
    assert store.deleted == ["acme.web"]
    assert (cs.NodeLabel.PROJECT, derive_project_name(dotted_checkout)) in store.nodes

    elsewhere = tmp_path / "elsewhere" / "acme.web"
    elsewhere.mkdir(parents=True)
    for owner in (elsewhere, None):
        s = _Retiring()
        _legacy_project(s, "acme.web", owner)
        _index(dotted_checkout, s, None)
        assert s.deleted == []
        assert (cs.NodeLabel.PROJECT, "acme.web") in s.nodes

    named_store = _Retiring()
    _legacy_project(named_store, "acme.web", dotted_checkout)
    _index(dotted_checkout, named_store, "frontend")
    assert named_store.deleted == []

    shared_store = _Retiring()
    _legacy_project(shared_store, "acme.web", dotted_checkout)
    _legacy_project(shared_store, "acme", dotted_checkout.parent / "acme")
    records: list[str] = []
    sink = logger.add(records.append, level="WARNING", format="{message}")
    try:
        _index(dotted_checkout, shared_store, None)
    finally:
        logger.remove(sink)
    assert shared_store.deleted == []
    assert any("acme.web" in r and "cgr delete-project" in r for r in records)

    insync_store = _Retiring()
    parsers, queries = load_parsers()
    GraphUpdater(insync_store, dotted_checkout, parsers, queries).run()
    _legacy_project(insync_store, "acme.web", dotted_checkout)
    updater = GraphUpdater(insync_store, dotted_checkout, parsers, queries)
    updater.run()
    assert updater.skipped_because_in_sync
    assert insync_store.deleted == ["acme.web"]


def _with_folder(root: Path) -> Path:
    (root / "app").mkdir(exist_ok=True)
    (root / "app" / "routes.py").write_text("def list_pages():\n    return []\n")
    return root


class _FailingFlush(_Retiring):
    def flush_all(self) -> None:
        raise RuntimeError("flush failed")


def test_retirement_order_preserves_new_nodes_and_shared_folders(
    dotted_checkout: Path,
) -> None:
    store = _Retiring()
    _index(_with_folder(dotted_checkout), store, "acme.web")
    new = derive_project_name(dotted_checkout)

    _index(dotted_checkout, store, None)

    assert store.deleted == ["acme.web"]
    assert {f"{new}.views", f"{new}.app.routes"} <= store.modules_at_retirement
    assert _module_qns(store) == {f"{new}.views", f"{new}.app.routes"}
    assert _defined_by(store, f"{new}.app.routes") == {f"{new}.app.routes.list_pages"}
    assert (cs.NodeLabel.PROJECT, "acme.web") not in store.nodes
    folder = (dotted_checkout / "app").resolve().as_posix()
    assert (cs.NodeLabel.FOLDER.value, folder) in store.nodes

    failing = _FailingFlush()
    _legacy_project(failing, "acme.web", dotted_checkout)
    with pytest.raises(RuntimeError, match="flush failed"):
        _index(dotted_checkout, failing, None)
    assert failing.deleted == []
    assert (cs.NodeLabel.PROJECT, "acme.web") in failing.nodes


class _WithVectors(_Retiring):
    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        if query == cs.CYPHER_QUERY_PROJECT_NODE_IDS:
            assert params == {cs.KEY_PROJECT_NAME: "acme.web"}
            return [{cs.KEY_NODE_ID: 7}, {cs.KEY_NODE_ID: 9}]
        return super().fetch_all(query, params)


class _UnreadableVectors(_Retiring):
    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        if query == cs.CYPHER_QUERY_PROJECT_NODE_IDS:
            raise RuntimeError("graph read failed")
        return super().fetch_all(query, params)


@pytest.fixture
def vector_client() -> Generator[MagicMock, None, None]:
    from codebase_rag import vector_store

    client = MagicMock()
    with (
        patch.object(
            vector_store.settings,
            "VECTOR_STORE_BACKEND",
            cs.VectorStoreBackend.QDRANT,
        ),
        patch.object(vector_store, "has_qdrant_client", return_value=True),
        patch.object(vector_store, "get_qdrant_client", return_value=client),
        patch.object(vector_store, "_qdrant_keyed_points", return_value=()),
        patch.object(vector_store, "_qdrant_legacy_points", return_value=[]),
    ):
        yield client


def test_retirement_vector_cleanup_ordering_and_failure_guards(
    dotted_checkout: Path, vector_client: MagicMock
) -> None:
    ordered = _WithVectors()
    _legacy_project(ordered, "acme.web", dotted_checkout)

    def delete_vectors(project: str, node_ids: list[int]) -> bool:
        ordered.calls.append(f"vectors {project} {node_ids}")
        return True

    with patch(
        "codebase_rag.vector_store.delete_project_embeddings",
        side_effect=delete_vectors,
    ):
        _index(dotted_checkout, ordered, None)
    assert ordered.calls == ["vectors acme.web [7, 9]", "graph"]

    unreadable = _UnreadableVectors()
    _legacy_project(unreadable, "acme.web", dotted_checkout)
    records: list[str] = []
    sink = logger.add(records.append, level="WARNING", format="{message}")
    try:
        _index(dotted_checkout, unreadable, None)
    finally:
        logger.remove(sink)
    assert unreadable.deleted == []
    assert (cs.NodeLabel.PROJECT, "acme.web") in unreadable.nodes
    assert any("acme.web" in r and "graph read failed" in r for r in records)

    retrying = _WithVectors()
    _legacy_project(retrying, "acme.web", dotted_checkout)
    vector_client.delete.side_effect = RuntimeError("vector store down")
    warn_recs: list[str] = []
    sink = logger.add(warn_recs.append, level="WARNING", format="{message}")
    try:
        _index(dotted_checkout, retrying, None)
    finally:
        logger.remove(sink)
    assert retrying.deleted == []
    assert (cs.NodeLabel.PROJECT, "acme.web") in retrying.nodes
    assert ls.LEGACY_DOTTED_PROJECT_VECTORS_KEPT.format(legacy="acme.web") in [
        r.rstrip("\n") for r in warn_recs
    ]

    vector_client.delete.side_effect = None
    vector_client.delete.reset_mock()
    parsers, queries = load_parsers()
    GraphUpdater(retrying, dotted_checkout, parsers, queries).run()
    assert retrying.deleted == ["acme.web"]
    assert (cs.NodeLabel.PROJECT, "acme.web") not in retrying.nodes
    assert vector_client.delete.call_count == 1
    assert vector_client.delete.call_args.kwargs["points_selector"] == [7, 9]


def _qns_of(store: _StatefulIngestor, project: str) -> set[str]:
    return {
        qn
        for props in store.nodes.values()
        if isinstance(qn := props.get(cs.KEY_QUALIFIED_NAME), str)
        and (qn == project or qn.startswith(f"{project}{cs.SEPARATOR_DOT}"))
    }


def _rels_in(query: str, anchor: str) -> frozenset[str]:
    match = re.search(rf"{re.escape(anchor)}-\[:([A-Z_|]+)\*", query)
    assert match is not None, query
    return frozenset(match.group(1).split("|"))


def test_retirement_descendant_prefix_and_root_package_isolation(
    tmp_path: Path,
) -> None:
    web = tmp_path / "acme.web"
    (web / "api").mkdir(parents=True)
    (web / "api" / "__init__.py").write_text("")
    (web / "api" / "views.py").write_text("def web_view():\n    return 1\n")
    api = tmp_path / "acme.web.api"
    api.mkdir()
    (api / "views.py").write_text("def api_view():\n    return 2\n")
    desc_store = _Retiring()
    _index(web, desc_store, "acme.web")
    _index(api, desc_store, "acme.web.api")
    info_recs: list[str] = []
    sink = logger.add(info_recs.append, level="INFO", format="{message}")
    try:
        _index(web, desc_store, None)
    finally:
        logger.remove(sink)
    assert desc_store.deleted == []
    assert "acme.web.api.views.api_view" in _defined_by(
        desc_store, "acme.web.api.views"
    )
    assert ls.LEGACY_DOTTED_PROJECT_KEPT_FOR_DESCENDANTS.format(
        legacy="acme.web",
        project=derive_project_name(web),
        descendants="acme.web.api",
    ) in [r.rstrip("\n") for r in info_recs]

    root = tmp_path / "root_case" / "acme.web"
    nested = root / "plugins"
    (nested / "app").mkdir(parents=True)
    (root / "__init__.py").write_text("def root_helper():\n    return 0\n")
    (root / "views.py").write_text("def render_page():\n    return 1\n")
    (nested / "app" / "hooks.py").write_text("def on_load():\n    return 1\n")
    prefix_store = _Retiring()
    _index(nested, prefix_store, "acme.webapp")
    _index(root, prefix_store, "acme.web")
    kept = _qns_of(prefix_store, "acme.webapp")
    assert "acme.webapp.app.hooks.on_load" in kept
    assert {"acme.web", "acme.web.root_helper"} <= _qns_of(prefix_store, "acme.web")
    new = derive_project_name(root)

    _index(root, prefix_store, None)
    assert prefix_store.deleted == ["acme.web"]
    assert _qns_of(prefix_store, "acme.web") == set()
    assert {new, f"{new}.root_helper"} <= _qns_of(prefix_store, new)
    assert _qns_of(prefix_store, "acme.webapp") == kept

    query = cq.CYPHER_RETIRE_PROJECT
    assert _rels_in(query, "(p)") == cgr_graph._PROJECT_CONTAINMENT_RELS
    assert _rels_in(query, "(container)") == cgr_graph._PROJECT_DEFINED_RELS
    assert _rels_in(cq.CYPHER_DELETE_PROJECT, "(p)") == _rels_in(query, "(p)")


def test_check_reads_new_and_legacy_dotted_exclusion_stamps(tmp_path: Path) -> None:
    root = tmp_path / "new_stamp" / "acme.web"
    root.mkdir(parents=True)
    (root / "views.py").write_text("def render_page():\n    return 1\n")
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=_StatefulIngestor(),
        repo_path=root,
        parsers=parsers,
        queries=queries,
        exclude_paths=frozenset({"gen"}),
    ).run(force=True)
    assert indexed_scope(root, derive_project_name(root)) == (frozenset({"gen"}), None)

    legacy = tmp_path / "old_stamp" / "acme.web"
    legacy.mkdir(parents=True)
    (legacy / cs.EXCLUSION_STATE_FILENAME).write_text(
        json.dumps({"project": "acme.web", "exclude": ["gen"], "unignore": []})
    )
    assert indexed_scope(legacy, derive_project_name(legacy)) == (
        frozenset({"gen"}),
        None,
    )
