"""`server.json` must stay aligned with `AppConfig` and declare no removed LLM vars."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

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


# (minLength, maxLength) in the schema server.json names. The registry refuses
# a release outside them after PyPI already has it.
REGISTRY_LENGTHS = {"name": (3, 200), "title": (1, 100), "description": (1, 100)}


def _outside_registry_lengths(texts: dict[str, str]) -> list[str]:
    return [
        field
        for field, (low, high) in REGISTRY_LENGTHS.items()
        if not low <= len(texts[field]) <= high
    ]


def test_manifest_texts_fit_the_registry() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    texts = {field: str(manifest[field]) for field in REGISTRY_LENGTHS}
    assert _outside_registry_lengths(texts) == []


@pytest.mark.parametrize(
    ("description", "refused"),
    [("", True), ("x", False), ("x" * 100, False), ("x" * 101, True)],
)
def test_a_description_outside_the_registry_limits_is_caught(
    description: str, refused: bool
) -> None:
    texts = {"name": "a/b", "title": "t", "description": description}
    assert _outside_registry_lengths(texts) == (["description"] if refused else [])
