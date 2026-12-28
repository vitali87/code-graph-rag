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
from codebase_rag.config import normalised_credential, settings
from codebase_rag.embedder import _openai_client

NOT_A_KEY = ["", "   ", "\t\n", cs.DEFAULT_API_KEY, f"  {cs.DEFAULT_API_KEY} "]
REAL_KEY = "sk-real-key"

_OPENAI_VAR = cs.ENV_OPENAI_API_KEY


def test_normalised_credential_helper() -> None:
    for value in (None, *NOT_A_KEY):
        assert normalised_credential(value) is None, repr(value)
    assert normalised_credential(f"  {REAL_KEY}\n") == REAL_KEY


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
