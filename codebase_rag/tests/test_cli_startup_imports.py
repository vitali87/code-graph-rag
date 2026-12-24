"""Importing the CLI must not load the LLM or vector-store stack (issue #2253)."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from codebase_rag import cli

_LLM_PACKAGES = ("pydantic_ai", "anthropic", "openai", "google.genai")
_VECTOR_PACKAGES = ("qdrant_client", "pymilvus", "sqlite_vec")
_DEFERRED_MODULES = ("logfire", "prompt_toolkit", "codebase_rag.parsers")
_HEAVY_PACKAGES = _LLM_PACKAGES + _VECTOR_PACKAGES + _DEFERRED_MODULES
_PROVIDER_SDKS = ("anthropic", "openai", "google.genai")
_TIMEOUT_SECONDS = 120


def _loaded_by(
    statement: str, packages: tuple[str, ...] = _HEAVY_PACKAGES
) -> list[str]:
    probe = (
        f"import sys\n{statement}\n"
        f"print(','.join(m for m in {packages!r} if m in sys.modules))"
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYDANTIC_DISABLE_PLUGINS", "PYDANTIC_AI_NO_BANNER")
    }
    res = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=_TIMEOUT_SECONDS,
        check=True,
        env=env,
    )
    loaded = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
    return [m for m in loaded.split(",") if m]


def test_probe_detects_heavy_and_deferred_packages() -> None:
    statement = (
        "import importlib.util\n"
        "import pydantic_ai.models.anthropic, pydantic_ai.models.google, pydantic_ai.models.openai\n"
        "import codebase_rag.main, codebase_rag.graph_updater\n"
        "if importlib.util.find_spec('qdrant_client'): import codebase_rag.vector_store\n"
        "if importlib.util.find_spec('logfire'):\n"
        "    from pydantic_settings import BaseSettings\n"
        "    class S(BaseSettings): x: int = 1\n"
        "    S()\n"
    )
    loaded = _loaded_by(statement)
    for pkg in (*_LLM_PACKAGES, "prompt_toolkit", "codebase_rag.parsers"):
        assert pkg in loaded, pkg


def test_cli_startup_version_graph_query_and_env_defaults() -> None:
    # Importing CLI, invoking --version, and connecting graph_cli load no heavy packages and set banner off.
    statement = (
        "import os\n"
        "from pathlib import Path\n"
        "from unittest.mock import patch\n"
        "from typer.testing import CliRunner\n"
        "assert 'PYDANTIC_AI_NO_BANNER' not in os.environ\n"
        "import codebase_rag.cli\n"
        "assert os.environ['PYDANTIC_AI_NO_BANNER'] == '1'\n"
        "res = CliRunner().invoke(codebase_rag.cli.app, ['--version'])\n"
        "assert res.exit_code == 0 and 'code-graph-rag version' in res.output\n"
        "from codebase_rag import graph_cli\n"
        "with patch('codebase_rag.cli_runtime.MemgraphIngestor') as ing:\n"
        "    graph_cli._project_and_fetch('proj', Path('.'))\n"
        "assert ing.called\n"
    )
    assert _loaded_by(statement) == []

    # User-supplied plugin/banner env vars are preserved by CLI import.
    _loaded_by(
        "import os\n"
        "os.environ['PYDANTIC_DISABLE_PLUGINS'] = 'my-plugin'\n"
        "os.environ['PYDANTIC_AI_NO_BANNER'] = ''\n"
        "import codebase_rag.cli\n"
        "assert os.environ['PYDANTIC_DISABLE_PLUGINS'] == 'my-plugin'\n"
        "assert os.environ['PYDANTIC_AI_NO_BANNER'] == ''\n"
    )

    # Importing library config alone leaves both env vars untouched.
    _loaded_by(
        "import os, codebase_rag.config\n"
        "assert 'PYDANTIC_DISABLE_PLUGINS' not in os.environ\n"
        "assert 'PYDANTIC_AI_NO_BANNER' not in os.environ\n"
    )

    # CLI wrapper delegates to codebase_rag.main.
    sentinel = object()
    with patch("codebase_rag.main.main_single_query", return_value=sentinel) as real:
        assert cli.main_single_query("repo", 7, "q", active_projects=["p"]) is sentinel
    real.assert_called_once_with("repo", 7, "q", active_projects=["p"])


def test_provider_module_defers_sdk_imports() -> None:
    assert _loaded_by("import codebase_rag.providers.base", _PROVIDER_SDKS) == []
    assert _loaded_by(
        "from codebase_rag.providers.base import OpenAIProvider\n"
        "OpenAIProvider(api_key='sk-test').create_model('gpt-4o')",
        _PROVIDER_SDKS,
    ) == ["openai"]


# A local provider, so the models validate without a key of the developer's.
_LOCAL_MODELS = (
    "import os\n"
    "for role in ('ORCHESTRATOR', 'CYPHER'):\n"
    "    os.environ[f'{role}_PROVIDER'] = 'ollama'\n"
    "    os.environ[f'{role}_MODEL'] = 'llama3.2'\n"
)
_CHAT_PACKAGES = (*_LLM_PACKAGES, "prompt_toolkit", "codebase_rag.main")


def test_a_sync_loads_no_chat_package(tmp_path: Path) -> None:
    # The provider registry asked whether a submodule of pydantic_ai exists,
    # which imports pydantic_ai, on every `start --update-graph`.
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("def core():\n    return 1\n", encoding="utf-8")
    statement = (
        f"{_LOCAL_MODELS}"
        f"os.environ['CGR_HOME'] = {str(tmp_path / 'home')!r}\n"
        "os.environ['GRAPH_BACKEND'] = 'sqlite'\n"
        "os.environ['CGR_SKIP_EMBEDDINGS'] = 'true'\n"
        "from typer.testing import CliRunner\n"
        "from codebase_rag.cli import app\n"
        "res = CliRunner().invoke(\n"
        f"    app, ['start', '--update-graph', '--repo-path', {str(repo)!r}])\n"
        "assert res.exit_code == 0, res.output\n"
    )
    assert _loaded_by(statement, _CHAT_PACKAGES) == []


def test_a_model_flag_is_still_applied_and_a_bad_one_refused() -> None:
    # Skipping the chat module is for a run that names no model.
    statement = (
        f"{_LOCAL_MODELS}"
        "import typer\n"
        "from codebase_rag import cli\n"
        "cli._update_and_validate_models('ollama:chosen', None)\n"
        "assert cli.settings.active_orchestrator_config.model_id == 'chosen'\n"
        "try:\n"
        "    cli._update_and_validate_models(None, 'nosuch:model')\n"
        "except typer.Exit as e:\n"
        "    assert e.exit_code == 1\n"
        "else:\n"
        "    raise AssertionError('an unknown provider was accepted')\n"
    )
    assert "codebase_rag.main" in _loaded_by(statement, _CHAT_PACKAGES)


def test_the_provider_registry_loads_no_llm_package() -> None:
    statement = (
        "from codebase_rag.providers.base import unknown_provider_message\n"
        "assert unknown_provider_message('litellm_proxy') is None\n"
        "assert unknown_provider_message('litelm_proxy') is not None\n"
    )
    assert _loaded_by(statement, _LLM_PACKAGES) == []


def test_embedder_and_vector_store_defer_heavy_ml_and_backend_imports() -> None:
    heavy = (
        "torch",
        "transformers",
        "qdrant_client",
        "pymilvus",
        "grpc",
        "pandas",
        "pyarrow",
    )
    assert (
        _loaded_by(
            "import codebase_rag.embedder\n"
            "import codebase_rag.vector_store\n"
            "import codebase_rag.tests.test_unixcoder_unit\n",
            heavy,
        )
        == []
    )
    # Empty indexing runs (such as unit tests with mock ingestors) must not
    # load torch or optional vector-store client SDKs during the embeddings pass.
    assert (
        _loaded_by(
            "import tempfile\n"
            "from pathlib import Path\n"
            "from unittest.mock import MagicMock\n"
            "from codebase_rag.graph_updater import GraphUpdater\n"
            "from codebase_rag.parser_loader import load_parsers\n"
            "parsers, queries = load_parsers()\n"
            "with tempfile.TemporaryDirectory() as tmp:\n"
            "    root = Path(tmp)\n"
            "    (root / 'a.py').write_text('x = 1\\n', encoding='utf-8')\n"
            "    ing = MagicMock()\n"
            "    ing.fetch_all.return_value = []\n"
            "    GraphUpdater(ingestor=ing, repo_path=root, parsers=parsers, queries=queries).run()\n",
            heavy,
        )
        == []
    )
    # Accessing optional attributes lazily still resolves them when installed
    # (and returns None cleanly when absent), while unknown names still raise.
    _loaded_by(
        "import codebase_rag.embedder as emb\n"
        "import codebase_rag.vector_store as vs\n"
        "from codebase_rag.utils.dependencies import (\n"
        "    has_pymilvus, has_qdrant_client, has_torch, has_transformers\n"
        ")\n"
        "assert (vs.QdrantClient is not None) == has_qdrant_client()\n"
        "assert (vs.MilvusClient is not None) == has_pymilvus()\n"
        "if has_torch() and has_transformers():\n"
        "    assert emb.torch is not None and emb.UniXcoder is not None\n"
        "for mod in (emb, vs):\n"
        "    try:\n"
        "        getattr(mod, '_nonexistent_lazy_attr')\n"
        "    except AttributeError:\n"
        "        pass\n"
        "    else:\n"
        "        raise AssertionError('expected AttributeError')\n",
        (),
    )
    # Concurrent cold Milvus initialization must serialize the temporary
    # MILVUS_URI mask so the original environment value is always restored.
    _loaded_by(
        "import os, threading\n"
        "os.environ['MILVUS_URI'] = './concurrent_milvus.db'\n"
        "import codebase_rag.vector_store as vs\n"
        "barrier = threading.Barrier(4)\n"
        "errors = []\n"
        "def worker():\n"
        "    try:\n"
        "        barrier.wait()\n"
        "        _ = vs.MilvusClient\n"
        "    except Exception as exc:\n"
        "        errors.append(exc)\n"
        "threads = [threading.Thread(target=worker) for _ in range(4)]\n"
        "for t in threads: t.start()\n"
        "for t in threads: t.join()\n"
        "assert not errors, errors\n"
        "assert os.environ.get('MILVUS_URI') == './concurrent_milvus.db'\n",
        (),
    )
    # Device selection in a cold process must only import torch (never
    # transformers / torch._dynamo), even when torch.backends.mps.is_available
    # is mocked by a caller or test.
    assert (
        _loaded_by(
            "from unittest.mock import patch\n"
            "from codebase_rag.utils.dependencies import has_torch, has_transformers\n"
            "if has_torch() and has_transformers():\n"
            "    import torch\n"
            "    from codebase_rag import constants as cs\n"
            "    from codebase_rag.embedder import _select_device\n"
            "    with (\n"
            "        patch.object(torch.cuda, 'is_available', return_value=False),\n"
            "        patch.object(torch.backends.mps, 'is_available', return_value=False),\n"
            "    ):\n"
            "        assert _select_device() == cs.EmbeddingDevice.CPU\n",
            ("transformers",),
        )
        == []
    )
    # In-process check so coverage observes the unknown-attribute error path
    # without triggering any heavy lazy import.
    import pytest

    from codebase_rag import embedder, vector_store

    for mod in (embedder, vector_store):
        with pytest.raises(AttributeError):
            getattr(mod, "_nonexistent_lazy_attr")
