# The CLI command and MCP tool that expose change_signature (issue #1533):
# argument parsing, the JSON payload, exit codes, refusals as payloads, and
# the graph invalidation after a rollback whose re-ingest failed. The graph
# is the in-memory stateful ingestor over a real index of a fixture repo.

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner, Result

from codebase_rag import config as cgr_config
from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.cli import app
from codebase_rag.editing.signature_spec import SignatureReport
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyDict, ResultRow
from evals.cgr_graph import _StatefulIngestor

PROJECT = "sigwire"
UTIL = "pkg/util.py"
APP = "pkg/app.py"
HELPER = f"{PROJECT}.pkg.util.helper"
FILES: dict[str, str] = {
    "pkg/__init__.py": "",
    UTIL: "def helper(a: int, b: str = 'x') -> str:\n    return b * a\n",
    APP: (
        "from pkg.util import helper\n\n\n"
        "def run():\n    return helper(2)\n\n\n"
        "def run_both():\n    return helper(3, 'z')\n"
    ),
}

Indexed = tuple[Path, _StatefulIngestor, GraphUpdater]


@pytest.fixture
def repo(temp_repo: Path) -> Indexed:
    root = temp_repo / PROJECT
    for rel, text in FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    return root, store, updater


def _read(root: Path, rel: str) -> str:
    return (root / rel).read_text(encoding="utf-8")


# --- the CLI ---------------------------------------------------------------------


def _cli(repo: Indexed, *args: str) -> tuple[Result, MagicMock]:
    root, store, updater = repo
    # The connection the command reads and writes the incomplete-run marker
    # through: no run is outstanding.
    connection = MagicMock(**{"fetch_all.return_value": []})
    project_and_fetch = MagicMock(return_value=(PROJECT, store.fetch_all, connection))
    with (
        patch("codebase_rag.graph_cli._project_and_fetch", project_and_fetch),
        patch("codebase_rag.graph_updater.GraphUpdater", return_value=updater),
    ):
        result = CliRunner().invoke(
            app,
            ["change-signature", *args, "--repo-path", str(root)],
        )
    return result, project_and_fetch


def test_cli_dry_run_refusals_rollback_and_apply(repo: Indexed, tmp_path: Path) -> None:
    root, store, updater = repo

    # Dry run prints plan and writes nothing.
    r_dry, _ = _cli(repo, HELPER, "a", "n: int", "b", "--map", "n==1", "--dry-run")
    assert r_dry.exit_code == 0, r_dry.output
    dry = json.loads(r_dry.stdout)
    assert dry["applied"] is False
    assert dry["new_params"] == ["a", "n", "b"]
    assert dry["verdict"] is None
    assert dry["unmapped"] == []
    assert [s["kind"] for s in dry["sites"]] == ["definition", "call", "call"]
    assert "+    return helper(2, 1)" in dry["diff"]
    assert _read(root, APP) == FILES[APP]

    # Bad mapping fails before touching graph; unknown definition refused.
    r_bad, fetch = _cli(repo, HELPER, "a", "--map", "nosep")
    assert r_bad.exit_code == 1
    assert "NEW=SOURCE" in r_bad.stderr
    fetch.assert_not_called()

    r_miss, _ = _cli(repo, f"{PROJECT}.pkg.util.nothing", "a")
    assert r_miss.exit_code == 1
    assert "No definition named" in r_miss.stderr

    # Refuses another checkout.
    other = tmp_path / "other"
    for rel, text in FILES.items():
        path = other / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    paf = MagicMock(return_value=(PROJECT, store.fetch_all, MagicMock()))
    with (
        patch("codebase_rag.graph_cli._project_and_fetch", paf),
        patch("codebase_rag.graph_updater.GraphUpdater", return_value=updater),
    ):
        r_other = CliRunner().invoke(
            app,
            [
                "change-signature",
                HELPER,
                "a",
                "n: int",
                "b",
                "--map",
                "n==1",
                "--repo-path",
                str(other),
            ],
        )
    assert r_other.exit_code == 1
    assert "was not indexed from" in r_other.stderr
    assert _read(other, APP) == FILES[APP]
    assert _read(root, APP) == FILES[APP]

    # Syntax-breaking literal rolls back and exits nonzero.
    r_fail, _ = _cli(repo, HELPER, "a", "n", "b", "--map", "n==)")
    assert r_fail.exit_code == 1
    fail = json.loads(r_fail.stdout)
    assert fail["applied"] is False
    assert fail["message"] == cs.SIGNATURE_PARSE_FAILED.format(files=APP)
    assert _read(root, APP) == FILES[APP]

    # Valid apply writes and passes verdict.
    r_ok, _ = _cli(repo, HELPER, "a", "n: int", "b", "--map", "n==1")
    assert r_ok.exit_code == 0, r_ok.output
    ok = json.loads(r_ok.stdout)
    assert ok["applied"] is True
    assert ok["verdict"]["ok"] is True
    assert "return helper(3, 1, 'z')" in _read(root, APP)


def _registry(repo: Indexed, root_path: str | None = None) -> MCPToolsRegistry:
    root, store, updater = repo
    ingestor = MagicMock()

    def fetch_all(query: str, params: PropertyDict | None = None) -> list[ResultRow]:
        if root_path is not None and query == cq.CYPHER_PROJECT_ROOT_PATH:
            return [{cs.KEY_ROOT_PATH: root_path}]
        return store.fetch_all(query, params)

    ingestor.fetch_all = fetch_all
    ingestor.list_projects.return_value = [PROJECT]
    registry = MCPToolsRegistry(
        project_root=str(root), ingestor=ingestor, cypher_gen=MagicMock()
    )
    registry._live_updater = updater
    return registry


@pytest.mark.asyncio
async def test_mcp_schema_dry_run_refusals_and_apply(repo: Indexed) -> None:
    root = repo[0]
    registry = _registry(repo)
    schema = next(
        s
        for s in registry.get_tool_schemas()
        if s.name == cs.MCPToolName.CHANGE_SIGNATURE
    )
    assert set(schema.inputSchema["required"]) == {
        cs.MCPParamName.QUALIFIED_NAME,
        cs.MCPParamName.NEW_PARAMS,
    }
    assert schema.inputSchema["properties"][cs.MCPParamName.NEW_PARAMS]["items"] == {
        "type": "string"
    }

    entry = registry.get_tool_handler(cs.MCPToolName.CHANGE_SIGNATURE)
    assert entry is not None
    dry = await entry[0](
        qualified_name=HELPER,
        new_params=["b: str", "a: int"],
        dry_run=True,
        project=PROJECT,
    )
    assert isinstance(dry, dict)
    assert dry["applied"] is False
    assert dry[cs.KEY_UNMAPPED] == [
        {
            "owner": f"{PROJECT}.pkg.app.run",
            "path": APP,
            "line": 5,
            "col": 11,
            "reason": cs.SIGNATURE_SITE_NO_VALUE.format(name="b"),
        }
    ]
    assert dry[cs.KEY_VERDICT] is None
    assert _read(root, UTIL) == FILES[UTIL]

    dup = await registry.change_signature(
        qualified_name=HELPER, new_params=["a", "a"], project=PROJECT
    )
    assert dup == {cs.DICT_KEY_ERROR: cs.SIGNATURE_DUPLICATE_NEW.format(name="a")}

    wrong = await _registry(
        repo, root_path="/elsewhere/other-checkout"
    ).change_signature(
        qualified_name=HELPER, new_params=["b: str", "a: int"], project=PROJECT
    )
    assert wrong == {cs.DICT_KEY_ERROR: cs.RENAME_WRONG_ROOT.format(project=PROJECT)}

    applied = await registry.change_signature(
        qualified_name=HELPER,
        new_params=["a", "n: int", "b"],
        mapping={"n": "=1"},
        project=PROJECT,
    )
    assert isinstance(applied, dict)
    assert applied["applied"] is True
    assert applied[cs.KEY_VERDICT]["ok"] is True
    assert cs.DICT_KEY_ERROR not in applied
    assert "def helper(a: int, n: int, b: str = 'x') -> str:" in _read(root, UTIL)


def _incomplete_report() -> SignatureReport:
    return SignatureReport(
        qualified_name=HELPER,
        old_params=("a", "b"),
        new_params=("b", "a"),
        applied=False,
        transaction_id="t1",
        files=(UTIL,),
        sites=(),
        unmapped=(),
        hierarchy=(HELPER,),
        diff="",
        message="rolled back, graph not re-ingested",
        graph_incomplete=True,
    )


def test_mcp_rollback_without_reingest_invalidates_the_graph(repo: Indexed) -> None:
    for marker_error in (None, "marker could not be written"):
        registry = _registry(repo)
        invalidate = MagicMock()
        require_marker = MagicMock(return_value=marker_error)
        with (
            patch(
                "codebase_rag.editing.signature.change_signature",
                return_value=_incomplete_report(),
            ),
            patch.object(registry, "_invalidate_graph_for", invalidate),
            patch.object(registry, "_require_marker", require_marker),
        ):
            payload = registry._run_change_signature(
                PROJECT, HELPER, ["b", "a"], None, False, False
            )
        assert isinstance(payload, dict)
        invalidate.assert_called_once_with(PROJECT)
        require_marker.assert_called_once_with(PROJECT, writing=True)
        assert registry._live_updater is None
        assert payload["graph_incomplete"] is True
        assert payload.get(cs.DICT_KEY_ERROR) == marker_error


def _cold_registry(repo: Indexed) -> MCPToolsRegistry:
    root, store, _updater = repo
    store.list_projects = lambda: [PROJECT]  # type: ignore[attr-defined]
    store.ensure_constraints = lambda: None  # type: ignore[attr-defined]
    registry = MCPToolsRegistry(
        project_root=str(root), ingestor=store, cypher_gen=MagicMock()
    )
    marked: dict[str, bool] = {}

    def persist(project_name: str, incomplete: bool, *, writing: bool = True) -> bool:
        marked[project_name] = incomplete
        return True

    registry._persist_incomplete = persist  # type: ignore[method-assign]
    registry._persisted_incomplete = lambda name: marked.get(name, False)  # type: ignore[method-assign]
    assert registry._live_updater is None
    return registry


@pytest.mark.asyncio
async def test_mcp_cold_registry_dry_run_refusal_unlisted_and_apply(
    repo: Indexed, temp_repo: Path
) -> None:
    root = repo[0]
    registry = _cold_registry(repo)

    dry = await registry.change_signature(
        qualified_name=HELPER,
        new_params=["a", "n: int", "b"],
        mapping={"n": "=1"},
        dry_run=True,
        project=PROJECT,
    )
    assert isinstance(dry, dict)
    assert dry["applied"] is False
    assert "+    return helper(2, 1)" in dry["diff"]
    assert registry._live_updater is None
    assert not registry._persisted_incomplete(PROJECT)

    refused = await registry.change_signature(
        qualified_name=HELPER, new_params=["a", "a"], project=PROJECT
    )
    assert refused == {cs.DICT_KEY_ERROR: cs.SIGNATURE_DUPLICATE_NEW.format(name="a")}
    assert not registry._persisted_incomplete(PROJECT)

    applied = await registry.change_signature(
        qualified_name=HELPER,
        new_params=["a", "n: int", "b"],
        mapping={"n": "=1"},
        project=PROJECT,
    )
    assert isinstance(applied, dict)
    assert applied["applied"] is True
    assert applied[cs.KEY_VERDICT]["ok"] is True
    assert "return helper(3, 1, 'z')" in _read(root, APP)
    assert registry._live_updater is not None
    assert Path(registry._live_updater.repo_path).resolve() == root.resolve()
    assert not registry._persisted_incomplete(PROJECT)

    # Unlisted project skips contract measurement.
    root2 = temp_repo / "unlisted"
    for rel, text in FILES.items():
        path = root2 / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    store2 = _StatefulIngestor()
    u2 = GraphUpdater(store2, root2, parsers, queries, project_name=PROJECT)
    u2.run(force=True)
    reg2 = _cold_registry((root2, store2, u2))
    store2.list_projects = lambda: []  # type: ignore[attr-defined]
    unlisted = reg2._run_change_signature(
        PROJECT, HELPER, ["a", "b", "c=None"], None, False, False
    )
    assert isinstance(unlisted, dict)
    assert unlisted["applied"] is True
    assert unlisted[cs.KEY_VERDICT] is None
    assert reg2._live_updater is None
    assert not reg2._persisted_incomplete(PROJECT)
    assert "c=None" in _read(root2, UTIL)


@pytest.mark.asyncio
async def test_mcp_short_name_and_compact_body_transaction(repo: Indexed) -> None:
    root = repo[0]
    payload = await _registry(repo).change_signature(
        qualified_name="helper",
        new_params=["a", "b", "*", "pad: str"],
        mapping={"pad": '=""'},
        body_replacements={"return b * a": "return b * a + pad"},
        include_details=False,
        project=PROJECT,
    )
    assert isinstance(payload, dict), payload
    assert payload["applied"], payload
    assert payload["compact"]
    assert payload["transaction_id"]
    assert payload["verdict"]["ok"]
    assert payload["unmapped_count"] == 0
    assert "diff" not in payload
    assert "return b * a + pad" in _read(root, UTIL)


@pytest.mark.asyncio
async def test_mcp_change_signature_honors_allow_sensitive_writes(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / PROJECT
    src = (
        "def secret_helper(a: int) -> int:\n"
        '    """-- fake header"""\n'
        "    return a\n\n"
        "def call_star(vals: list[int]) -> int:\n"
        "    return secret_helper(*vals)\n\n"
        "def clean_helper(a: int) -> int:\n"
        "    return a\n\n"
        "class Vault:\n"
        '    def auth(self, token: str = "SECRET_TOKEN_999") -> str:\n'
        "        return token\n"
    )
    for rel, text in {"pkg/__init__.py": "", "pkg/app.tfstate.py": src}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    updater = GraphUpdater(store, root, parsers, queries, project_name=PROJECT)
    updater.run(force=True)
    registry = _registry((root, store, updater))
    target = f"{PROJECT}.pkg.app.tfstate.secret_helper"
    clean_target = f"{PROJECT}.pkg.app.tfstate.clean_helper"
    method_target = f"{PROJECT}.pkg.app.tfstate.Vault.auth"

    monkeypatch.setattr(cgr_config.settings, "ALLOW_SENSITIVE_WRITES", False)
    monkeypatch.setattr(cgr_config.settings, "ALLOW_SENSITIVE_READS", False)
    refused_hit = await registry.change_signature(
        qualified_name=target,
        new_params=["*", "a"],
        body_replacements={"return a": "return a + 1"},
        project=PROJECT,
    )
    refused_miss = await registry.change_signature(
        qualified_name=target,
        new_params=["*", "a"],
        body_replacements={"not_in_file": "return a + 1"},
        project=PROJECT,
    )
    assert isinstance(refused_hit, dict), refused_hit
    assert isinstance(refused_miss, dict), refused_miss
    assert "CGR_ALLOW_SENSITIVE_WRITES" in refused_hit.get(cs.DICT_KEY_ERROR, ""), (
        refused_hit
    )
    assert refused_hit == refused_miss
    assert _read(root, "pkg/app.tfstate.py") == src

    monkeypatch.setattr(cgr_config.settings, "ALLOW_SENSITIVE_WRITES", True)
    read_hit = await registry.change_signature(
        qualified_name=target,
        new_params=["*", "a"],
        body_replacements={"return a": "return a + 1"},
        dry_run=True,
        project=PROJECT,
    )
    read_miss = await registry.change_signature(
        qualified_name=target,
        new_params=["*", "a"],
        body_replacements={"not_in_file": "return a + 1"},
        dry_run=True,
        project=PROJECT,
    )
    assert isinstance(read_hit, dict), read_hit
    assert "CGR_ALLOW_SENSITIVE_READS" in read_hit.get(cs.DICT_KEY_ERROR, ""), read_hit
    assert read_hit == read_miss

    dup_recv = await registry.change_signature(
        qualified_name=method_target,
        new_params=["token", "self=None", "CGR_ALLOW_SENSITIVE_READS=None"],
        dry_run=True,
        project=PROJECT,
    )
    assert isinstance(dup_recv, dict), dup_recv
    assert "CGR_ALLOW_SENSITIVE_READS" in dup_recv.get(cs.DICT_KEY_ERROR, ""), dup_recv
    assert "SECRET_TOKEN_999" not in dup_recv.get(cs.DICT_KEY_ERROR, ""), dup_recv

    preview = await registry.change_signature(
        qualified_name=target,
        new_params=["*", "a"],
        dry_run=True,
        include_details=True,
        project=PROJECT,
    )
    expected_redacted = cs.MCP_DIFF_SENSITIVE_REDACTED.format(path="pkg/app.tfstate.py")
    assert isinstance(preview, dict), preview
    assert expected_redacted in preview.get("diff", ""), preview
    assert "fake header" not in preview.get("diff", ""), preview
    assert "return a" not in preview.get("diff", ""), preview
    unmapped = preview.get(cs.KEY_UNMAPPED, [])
    assert unmapped, preview
    assert all("*vals" not in str(item.get("reason", "")) for item in unmapped), preview
    assert all(expected_redacted in str(item.get("reason", "")) for item in unmapped)
    assert _read(root, "pkg/app.tfstate.py") == src

    monkeypatch.setattr(cgr_config.settings, "ALLOW_SENSITIVE_READS", True)
    allowed = await registry.change_signature(
        qualified_name=clean_target,
        new_params=["*", "a"],
        body_replacements={"return a": "return a + 1"},
        include_details=True,
        project=PROJECT,
    )
    assert isinstance(allowed, dict), allowed
    assert allowed["applied"], allowed
    assert "return a + 1" in _read(root, "pkg/app.tfstate.py")
