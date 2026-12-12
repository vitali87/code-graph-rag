from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import main as m


def test_session_log_round_trips_non_ascii_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The log is read back as UTF-8, so it has to be written as UTF-8 even
    # where the platform's default encoding is something else (cp1252).
    monkeypatch.setattr(m.app_context.session, "log_file", None)
    m.init_session_log(tmp_path)

    m.log_session_event("café → 日本語 ✅")

    assert "café → 日本語 ✅" in m.get_session_context()
