import os
import subprocess
import sys
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import (
    API_KEY_INFO,
    ModelConfig,
    format_missing_api_key_errors,
)


def _run_py(
    cwd: Path, code: str, *, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=False,
    )


def test_validate_api_key_providers_and_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    for info in API_KEY_INFO.values():
        monkeypatch.delenv(info["env_var"], raising=False)

    # Local Ollama and Google Vertex skip key validation; Google GLA requires a key.
    ModelConfig(provider=cs.Provider.OLLAMA, model_id="llama3").validate_api_key()
    ModelConfig(
        provider=cs.Provider.GOOGLE,
        model_id="gemini-pro",
        provider_type=cs.GoogleProviderType.VERTEX,
    ).validate_api_key()
    _target = ModelConfig(
        provider=cs.Provider.GOOGLE,
        model_id="gemini-pro",
        provider_type=cs.GoogleProviderType.GLA,
    )
    with pytest.raises(ValueError, match="API Key Missing"):
        _target.validate_api_key()

    # Absent, empty, whitespace, or placeholder keys raise and forward role.
    for kw in (
        {},
        {"api_key": ""},
        {"api_key": "   "},
        {"api_key": cs.DEFAULT_API_KEY},
    ):
        _target = ModelConfig(provider=cs.Provider.OPENAI, model_id="gpt-4", **kw)
        with pytest.raises(ValueError, match="API Key Missing"):
            _target.validate_api_key()
    _target = ModelConfig(provider=cs.Provider.OPENAI, model_id="gpt-4")
    with pytest.raises(ValueError, match="cypher"):
        _target.validate_api_key(role="cypher")
    ModelConfig(
        provider=cs.Provider.OPENAI, model_id="gpt-4", api_key="sk-real-key-123"
    ).validate_api_key()

    # Every provider in API_KEY_INFO names its env var on refusal and accepts it when set.
    for provider, info in API_KEY_INFO.items():
        env_var = info["env_var"]
        cfg = ModelConfig(provider=provider, model_id="m")
        with pytest.raises(ValueError, match=env_var):
            cfg.validate_api_key(role="orchestrator")
        with monkeypatch.context() as mp:
            mp.setenv(env_var, "provider-variable-key")
            cfg.validate_api_key(role="orchestrator")

    # Unknown provider is refused even when matching env var exists.
    monkeypatch.setenv("MADEUP_API_KEY", "k")
    _target = ModelConfig(provider="madeup", model_id="m")
    with pytest.raises(ValueError, match="Unknown provider 'madeup'"):
        _target.validate_api_key()


def test_format_missing_api_key_errors() -> None:
    openai_msg = format_missing_api_key_errors(cs.Provider.OPENAI)
    assert "OPENAI_API_KEY" in openai_msg
    assert API_KEY_INFO[cs.Provider.OPENAI]["url"] in openai_msg
    assert "OpenAI" in openai_msg
    assert "for model" not in openai_msg

    assert "ANTHROPIC_API_KEY" in format_missing_api_key_errors(cs.Provider.ANTHROPIC)
    mm_msg = format_missing_api_key_errors(cs.Provider.MINIMAX)
    assert "MINIMAX_API_KEY" in mm_msg
    assert API_KEY_INFO[cs.Provider.MINIMAX]["url"] in mm_msg
    assert "MiniMax" in mm_msg

    generic = format_missing_api_key_errors("deepseek")
    assert "DEEPSEEK_API_KEY" in generic
    assert "Deepseek" in generic
    assert "for cypher" in format_missing_api_key_errors(
        cs.Provider.OPENAI, role="cypher"
    )
    assert "OPENAI_API_KEY" in format_missing_api_key_errors("OpenAI")


def test_dotenv_not_walked_from_parent_and_extra_keys_ignored(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    child = parent / "child"
    child.mkdir(parents=True)
    (parent / ".env").write_text("GOOGLE_API_KEY=parent-secret\n", encoding="utf-8")

    env = os.environ.copy()
    env.pop("GOOGLE_API_KEY", None)
    env.pop("CRATES_API_TOKEN", None)
    env.pop("MEMGRAPH_PORT", None)

    res_parent = _run_py(
        child,
        "import os; import codebase_rag.config; print(os.environ.get('GOOGLE_API_KEY', 'missing'))",
        env=env,
    )
    assert res_parent.returncode == 0
    assert res_parent.stdout.strip() == "missing"

    # Foreign .env key doesn't break AppConfig, doesn't leak secret, and isn't stored on model_extra.
    (child / ".env").write_text("CRATES_API_TOKEN=project-secret\n", encoding="utf-8")
    res_extra = _run_py(
        child,
        "from codebase_rag.config import AppConfig; c = AppConfig(); "
        "assert not hasattr(c, 'CRATES_API_TOKEN'); assert not c.model_extra; print('loaded')",
        env=env,
    )
    assert res_extra.returncode == 0
    assert "loaded" in res_extra.stdout
    assert "project-secret" not in res_extra.stderr

    # Declared setting with invalid value in .env is still refused.
    (child / ".env").write_text("MEMGRAPH_PORT=not-a-port\n", encoding="utf-8")
    res_bad = _run_py(
        child, "from codebase_rag.config import AppConfig; AppConfig()", env=env
    )
    assert res_bad.returncode != 0
    assert "MEMGRAPH_PORT" in res_bad.stderr
    assert "int_parsing" in res_bad.stderr


def test_all_provider_keys_in_dotenv_satisfy_gate(tmp_path: Path) -> None:
    lines = [f"{info['env_var']}=dotenv-secret" for info in API_KEY_INFO.values()]
    (tmp_path / ".env").write_text("\n".join(lines) + "\n", encoding="utf-8")
    env = os.environ.copy()
    for info in API_KEY_INFO.values():
        env.pop(info["env_var"], None)

    checks = "; ".join(
        f"ModelConfig(provider={str(p)!r}, model_id='m').validate_api_key()"
        for p in API_KEY_INFO
    )
    res = _run_py(
        tmp_path,
        f"from codebase_rag.config import AppConfig, ModelConfig; AppConfig(); {checks}; print('loaded')",
        env=env,
    )
    assert res.returncode == 0, res.stderr
    assert "loaded" in res.stdout
