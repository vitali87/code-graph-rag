"""`server.json` must stay aligned with `AppConfig` and declare no removed LLM vars."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from codebase_rag.config import AppConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "server.json"

REMOVED_LLM_VARS = frozenset(
    {
        "ORCHESTRATOR_PROVIDER",
        "ORCHESTRATOR_MODEL",
        "ORCHESTRATOR_API_KEY",
        "CYPHER_PROVIDER",
        "CYPHER_MODEL",
        "CYPHER_API_KEY",
    }
)


def _manifest_env() -> dict[str, dict[str, Any]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {
        var["name"]: var
        for package in manifest["packages"]
        for var in package.get("environmentVariables", [])
    }


def test_manifest_has_no_required_env_vars_or_llm_keys() -> None:
    env = _manifest_env()

    assert not (set(env) & REMOVED_LLM_VARS)
    for name, var in env.items():
        assert not var.get("isRequired", False), (
            f"{name} is declared required in server.json, but the MCP server "
            "runs with zero required configuration"
        )


def test_manifest_defaults_match_app_config() -> None:
    config = AppConfig(_env_file=None)
    env = _manifest_env()

    for name, var in env.items():
        assert hasattr(config, name), f"{name} in server.json is not on AppConfig"
        if "default" in var:
            assert str(getattr(config, name)) == str(var["default"])
