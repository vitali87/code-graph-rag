"""A blank or sentinel credential is no credential, whatever its source (#2119).

`validate_api_key` already stripped the role's own `api_key` and rejected the
`ollama` placeholder, but the environment was read raw in three places: the
start-up gate, `_resolve_api_key`, and the OpenAI embedding client. So `"  "`
or `"ollama"` in a provider variable passed the gate and failed later in the
provider call path, and the embedder sent `Authorization: Bearer   `.

Every site keeps two controls: a valid key is still accepted, and an unset
variable is still refused, so a green result cannot come from a site that
accepts or refuses everything.
"""

from __future__ import annotations

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import (
    API_KEY_INFO,
    ModelConfig,
    normalised_credential,
    settings,
)
from codebase_rag.embedder import _openai_client
from codebase_rag.providers.base import _resolve_api_key

NOT_A_KEY = ["", "   ", "\t\n", cs.DEFAULT_API_KEY, f"  {cs.DEFAULT_API_KEY} "]
REAL_KEY = "sk-real-key"

_ANTHROPIC_VAR = API_KEY_INFO[cs.Provider.ANTHROPIC]["env_var"]
_OPENAI_VAR = API_KEY_INFO[cs.Provider.OPENAI]["env_var"]


def test_normalised_credential_helper() -> None:
    for value in (None, *NOT_A_KEY):
        assert normalised_credential(value) is None, repr(value)
    assert normalised_credential(f"  {REAL_KEY}\n") == REAL_KEY


def test_startup_gate_refuses_blank_sentinel_or_unset_and_accepts_real(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _gate() -> None:
        ModelConfig(provider=cs.Provider.ANTHROPIC, model_id="m").validate_api_key()

    monkeypatch.delenv(_ANTHROPIC_VAR, raising=False)
    with pytest.raises(ValueError, match="API Key Missing"):
        _gate()
    for value in NOT_A_KEY:
        monkeypatch.setenv(_ANTHROPIC_VAR, value)
        with pytest.raises(ValueError, match="API Key Missing"):
            _gate()
    monkeypatch.setenv(_ANTHROPIC_VAR, REAL_KEY)
    _gate()


def test_provider_resolver_normalises_argument_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(_OPENAI_VAR, raising=False)
    assert _resolve_api_key(None, _OPENAI_VAR) is None
    for value in NOT_A_KEY:
        monkeypatch.setenv(_OPENAI_VAR, value)
        assert _resolve_api_key(None, _OPENAI_VAR) is None
        assert _resolve_api_key(cs.DEFAULT_API_KEY, _OPENAI_VAR) is None
    monkeypatch.setenv(_OPENAI_VAR, f" {REAL_KEY} ")
    assert _resolve_api_key("   ", _OPENAI_VAR) == REAL_KEY
    monkeypatch.setenv(_OPENAI_VAR, "from-the-environment")
    assert _resolve_api_key(REAL_KEY, _OPENAI_VAR) == REAL_KEY


def test_embedding_client_header_normalises_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _authorization() -> str | None:
        with _openai_client() as client:
            return client.headers.get("Authorization")

    monkeypatch.setattr(settings, "OPENAI_EMBEDDING_API_KEY", None)
    monkeypatch.delenv(_OPENAI_VAR, raising=False)
    assert _authorization() is None
    for value in NOT_A_KEY:
        monkeypatch.setattr(settings, "OPENAI_EMBEDDING_API_KEY", value)
        monkeypatch.setenv(_OPENAI_VAR, value)
        assert _authorization() is None
    monkeypatch.setattr(settings, "OPENAI_EMBEDDING_API_KEY", "   ")
    monkeypatch.setenv(_OPENAI_VAR, REAL_KEY)
    assert _authorization() == f"Bearer {REAL_KEY}"
    monkeypatch.setattr(settings, "OPENAI_EMBEDDING_API_KEY", f" {REAL_KEY} ")
    assert _authorization() == f"Bearer {REAL_KEY}"
