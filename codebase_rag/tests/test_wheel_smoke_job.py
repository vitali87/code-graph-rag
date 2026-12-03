"""Guards for the unlocked-resolution CI job (issue #1096).

Every other CI job installs from ``uv.lock``, so a dependency shipping a
breaking major inside our declared floors reaches PyPI unnoticed. The job and
its smoke script are the only thing standing between that and a user's
terminal, so both are pinned here.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest
import yaml

from codebase_rag import constants as cs
from codebase_rag import parser_loader
from codebase_rag.config import settings
from codebase_rag.mcp import server as mcp_server
from codebase_rag.tests.conftest import patch_active_model

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
SMOKE_SCRIPT = REPO_ROOT / "scripts" / "smoke_wheel.py"

JOB_ID = "wheel-fresh-resolution"
GATE_JOB_ID = "all-checks-pass"


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))


def _job_run_script(job: dict) -> str:
    return "\n".join(step.get("run", "") for step in job["steps"])


@pytest.fixture(scope="module")
def smoke_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("smoke_wheel", SMOKE_SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["smoke_wheel"] = module
    spec.loader.exec_module(module)
    return module


class TestWorkflowJob:
    def test_job_exists(self) -> None:
        assert JOB_ID in _workflow()["jobs"], (
            f"{JOB_ID} is the only CI job that resolves dependencies the way a "
            "fresh `pip install code-graph-rag` does"
        )

    def test_job_builds_a_wheel_and_installs_it_without_the_lock(self) -> None:
        script = _job_run_script(_workflow()["jobs"][JOB_ID])

        assert "uv build" in script
        assert "pip install dist/" in script
        assert "uv sync" not in script, (
            "uv sync installs from uv.lock, which is exactly the resolution "
            "this job exists to avoid"
        )
        assert "uv run" not in script, (
            "uv run resolves against uv.lock; the smoke must run from the "
            "freshly resolved venv's interpreter"
        )

    def test_checkout_does_not_persist_credentials(self) -> None:
        # The job installs freshly resolved third-party packages and then runs
        # repository code; a persisted workflow token would be readable by it.
        checkout = next(
            step
            for step in _workflow()["jobs"][JOB_ID]["steps"]
            if step.get("uses", "").startswith("actions/checkout")
        )

        assert checkout.get("with", {}).get("persist-credentials") is False

    def test_job_installs_into_an_isolated_venv(self) -> None:
        # The isolation is the point: the wheel must be exercised from a fresh
        # interpreter, not from the lock-synced dev environment.
        script = _job_run_script(_workflow()["jobs"][JOB_ID])

        assert "python -m venv" in script
        assert "./.fresh-venv/bin/python -m pip install dist/" in script
        assert "./.fresh-venv/bin/python" in script, (
            "the smoke must run on the fresh venv's interpreter"
        )

    def test_job_installs_the_crate_it_carries(self) -> None:
        # code-graph-rag requires cgr-graph-rs, so the job builds the crate in
        # this checkout and names its wheel in the unlocked install: a PR is
        # smoked with the library it changes, not whatever PyPI has.
        script = _job_run_script(_workflow()["jobs"][JOB_ID])

        assert "uv build --wheel rust/cgr_graph_rs --out-dir dist-rust" in script
        assert "pip install dist/*.whl dist-rust/*.whl" in script

    def test_job_runs_the_smoke_script(self) -> None:
        script = _job_run_script(_workflow()["jobs"][JOB_ID])

        assert "scripts/smoke_wheel.py" in script
        assert "cgr --version" in script

    def test_failure_blocks_the_aggregate_gate(self) -> None:
        gate = _workflow()["jobs"][GATE_JOB_ID]

        assert JOB_ID in gate["needs"], (
            f"{GATE_JOB_ID} must depend on {JOB_ID}, or the job can fail "
            "without blocking a merge"
        )
        assert f"needs.{JOB_ID}.result" in _job_run_script(gate), (
            f"{GATE_JOB_ID} lists {JOB_ID} but never checks its result"
        )


class TestSmokeScript:
    def test_script_exists_and_defines_checks(self, smoke_module: ModuleType) -> None:
        assert smoke_module.CHECKS, "the smoke script runs no checks"

    def test_usage_property_check_passes_on_the_installed_pydantic_ai(
        self, smoke_module: ModuleType
    ) -> None:
        # RED on pydantic-ai < 2.0, where `usage` is still callable (#964).
        smoke_module.check_agent_run_result_usage_is_a_property()

    def test_agent_loop_check_passes_on_the_installed_pydantic_ai(
        self, smoke_module: ModuleType
    ) -> None:
        smoke_module.check_agent_loop_reports_usage()

    def test_main_reports_failure_when_a_check_raises(
        self, smoke_module: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken() -> None:
            raise smoke_module.SmokeFailure("simulated dependency break")

        monkeypatch.setattr(smoke_module, "CHECKS", (broken,))

        assert smoke_module.main() == 1

    def test_main_succeeds_when_every_check_passes(
        self, smoke_module: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(smoke_module, "CHECKS", (lambda: None,))

        assert smoke_module.main() == 0


class _HandlerlessServer:
    """A ``Server`` whose constructor takes no ``on_*`` handlers, as mcp 1.x's
    did: the server registers its handlers through them since 2.x."""

    def __init__(self, name: str) -> None:
        self.name = name


class TestMcpServerSmokeCheck:
    """Issue #2519: importing the server module is not enough, since the SDK
    attribute that broke is only read while the server is built."""

    @pytest.fixture
    def isolated_server_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The check selects offline model roles on the process-wide settings;
        # restoring them keeps later tests on their own configuration.
        patch_active_model(
            monkeypatch, "_active_orchestrator", settings._active_orchestrator
        )
        patch_active_model(monkeypatch, "_active_cypher", settings._active_cypher)
        monkeypatch.setenv("TARGET_REPO_PATH", str(tmp_path))

    def test_the_check_runs_in_the_wheel_job(self, smoke_module: ModuleType) -> None:
        assert smoke_module.check_mcp_server_lists_tools in smoke_module.CHECKS

    def test_initialize_and_tools_list_round_trip_on_the_installed_sdk(
        self, smoke_module: ModuleType, isolated_server_config: None
    ) -> None:
        smoke_module.check_mcp_server_lists_tools()

    def test_an_sdk_without_the_handler_api_fails_the_smoke(
        self,
        smoke_module: ModuleType,
        isolated_server_config: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # RED without the check: an SDK that moves handler registration is
        # the break a fresh install hit with mcp 2.2.0 (#2519), and no
        # lock-synced CI job reported it.
        monkeypatch.setattr(mcp_server, "Server", _HandlerlessServer)

        with pytest.raises(smoke_module.SmokeFailure, match="on_list_tools"):
            smoke_module.check_mcp_server_lists_tools()

    def test_the_check_needs_no_graph_database(
        self,
        smoke_module: ModuleType,
        isolated_server_config: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Negative test. The wheel job runs no Memgraph service, so the round
        # trip must never open the ingestor's connection.
        def refuse_connection(self: mcp_server.MemgraphIngestor) -> None:
            raise AssertionError("the MCP smoke opened a Memgraph connection")

        monkeypatch.setattr(mcp_server.MemgraphIngestor, "__enter__", refuse_connection)

        smoke_module.check_mcp_server_lists_tools()

    def test_the_check_needs_no_reachable_llm(
        self,
        smoke_module: ModuleType,
        isolated_server_config: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Negative test. The wheel job has no model endpoint; the default
        # local provider would probe Ollama while the server is built (#2518).
        patch_active_model(monkeypatch, "_active_orchestrator", None)
        patch_active_model(monkeypatch, "_active_cypher", None)
        monkeypatch.setattr(settings, "OLLAMA_BASE_URL", "http://127.0.0.1:9")

        smoke_module.check_mcp_server_lists_tools()


class TestCrateGrammarSmokeCheck:
    """PHASE2_FRAME.md, section 11: the built wheels must parse C and C++ with
    the patched grammars compiled into cgr-graph-rs, even beside PyPI's
    upstream packages, which a PyPI install used to parse them with."""

    @pytest.fixture
    def fresh_store(self) -> Iterator[None]:
        parser_loader._reset_parser_cache()
        with patch.dict(parser_loader._loader_cache, clear=True):
            yield
        parser_loader._reset_parser_cache()

    def test_the_check_runs_in_the_wheel_job(self, smoke_module: ModuleType) -> None:
        assert (
            smoke_module.check_c_and_cpp_parse_with_the_crates_grammars
            in smoke_module.CHECKS
        )

    def test_the_job_installs_the_upstream_grammars_beside_the_crate(self) -> None:
        script = _job_run_script(_workflow()["jobs"][JOB_ID])

        assert 'pip install "$(echo dist/*.whl)[treesitter-full]"' in script

    def test_the_check_passes_on_this_install(
        self, smoke_module: ModuleType, fresh_store: None
    ) -> None:
        smoke_module.check_c_and_cpp_parse_with_the_crates_grammars()

    def test_c_loaded_from_elsewhere_fails_the_smoke(
        self, smoke_module: ModuleType, fresh_store: None
    ) -> None:
        # RED without the check: the loader before step 9 took C from the
        # tree-sitter-c package, upstream's on a PyPI install.
        tree_sitter_c = pytest.importorskip("tree_sitter_c")
        package_loaders = {cs.SupportedLanguage.C: tree_sitter_c.language}
        real = parser_loader.language_loader
        with (
            patch.object(
                parser_loader,
                "language_loader",
                lambda lang: package_loaders.get(lang) or real(lang),
            ),
            pytest.raises(smoke_module.SmokeFailure, match="did not take c"),
        ):
            smoke_module.check_c_and_cpp_parse_with_the_crates_grammars()


class TestLeanGrammarSmokeCheck:
    """Lean 4 has no grammar package (issue #3838): the built wheel must
    carry the grammar itself, with its layout scanner, and the loader must
    take it from there."""

    @pytest.fixture
    def fresh_store(self) -> Iterator[None]:
        parser_loader._reset_parser_cache()
        with patch.dict(parser_loader._loader_cache, clear=True):
            yield
        parser_loader._reset_parser_cache()

    def test_the_check_runs_in_the_wheel_job(self, smoke_module: ModuleType) -> None:
        assert smoke_module.check_lean_parses_with_the_crates_grammar in (
            smoke_module.CHECKS
        )

    def test_the_check_passes_on_this_install(
        self, smoke_module: ModuleType, fresh_store: None
    ) -> None:
        smoke_module.check_lean_parses_with_the_crates_grammar()

    def test_the_c_check_is_not_asked_about_lean(
        self, smoke_module: ModuleType, fresh_store: None
    ) -> None:
        # The commented macro is C's and C++'s test, not every crate grammar's.
        assert cs.SupportedLanguage.LEAN in cs.CRATE_GRAMMAR_LANGUAGES
        smoke_module.check_c_and_cpp_parse_with_the_crates_grammars()

    def test_a_wheel_that_compiles_no_lean_fails_the_smoke(
        self, smoke_module: ModuleType, fresh_store: None
    ) -> None:
        from codebase_rag import crate_grammars

        real = crate_grammars.crate_grammar

        def without_lean(name: str) -> crate_grammars.CrateGrammar | None:
            return None if name == cs.SupportedLanguage.LEAN else real(name)

        with (
            patch.object(crate_grammars, "crate_grammar", without_lean),
            pytest.raises(smoke_module.SmokeFailure, match="compiles no lean"),
        ):
            smoke_module.check_lean_parses_with_the_crates_grammar()

    def test_lean_loaded_from_elsewhere_fails_the_smoke(
        self, smoke_module: ModuleType, fresh_store: None
    ) -> None:
        import tree_sitter_python

        elsewhere = {cs.SupportedLanguage.LEAN: tree_sitter_python.language}
        real = parser_loader.language_loader
        with (
            patch.object(
                parser_loader,
                "language_loader",
                lambda lang: elsewhere.get(lang) or real(lang),
            ),
            pytest.raises(smoke_module.SmokeFailure, match="did not take lean"),
        ):
            smoke_module.check_lean_parses_with_the_crates_grammar()

    def test_a_grammar_without_its_scanner_fails_the_smoke(
        self, smoke_module: ModuleType, fresh_store: None
    ) -> None:
        # What a `do` block looks like when nothing splits its lines.
        with (
            patch.object(smoke_module, "LEAN_DO_KINDS", ["application"]),
            pytest.raises(smoke_module.SmokeFailure, match="layout scanner"),
        ):
            smoke_module.check_lean_parses_with_the_crates_grammar()
