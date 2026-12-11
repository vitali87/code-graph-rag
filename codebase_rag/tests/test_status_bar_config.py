from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from codebase_rag import constants as cs
from codebase_rag import main as main_mod


@pytest.fixture(autouse=True)
def reset_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_mod.app_context.session, "confirm_edits", True)
    monkeypatch.setattr(main_mod.app_context.session, "load_cgr_instructions", True)
    monkeypatch.setattr(main_mod.app_context.session, "target_repo", None)


def test_config_segments_and_abbreviated_repo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch("codebase_rag.main.settings") as mock_settings:
        mock_settings.active_orchestrator_config.model_id = "anthropic:claude-opus-4-7"
        mock_settings.active_cypher_config.model_id = "anthropic:claude-opus-4-7"
        monkeypatch.setattr(
            main_mod.app_context.session, "target_repo", Path("/tmp/myrepo")
        )

        seg = dict(main_mod._config_segments())
        assert seg[cs.STATUS_BAR_CONFIG_LABEL_O] == "claude-opus-4-7"
        assert seg[cs.STATUS_BAR_CONFIG_LABEL_C] == "claude-opus-4-7"
        assert seg[cs.STATUS_BAR_CONFIG_LABEL_EDIT] == cs.STATUS_BAR_EDIT_ON
        assert seg[cs.STATUS_BAR_CONFIG_LABEL_INSTRUCTIONS] == cs.STATUS_BAR_EDIT_ON
        assert seg[cs.STATUS_BAR_CONFIG_LABEL_REPO] == "/tmp/myrepo"

        html = main_mod._config_status_html()
        assert "claude-opus-4-7" in html and "/tmp/myrepo" in html
        assert (
            cs.STATUS_BAR_CONFIG_LABEL_O in html
            and cs.STATUS_BAR_CONFIG_LABEL_REPO in html
        )

        # Distinct models & toggled session flags.
        mock_settings.active_cypher_config.model_id = "anthropic:claude-haiku-4-5"
        monkeypatch.setattr(main_mod.app_context.session, "confirm_edits", False)
        monkeypatch.setattr(
            main_mod.app_context.session, "load_cgr_instructions", False
        )
        seg2 = dict(main_mod._config_segments())
        assert seg2[cs.STATUS_BAR_CONFIG_LABEL_C] == "claude-haiku-4-5"
        assert seg2[cs.STATUS_BAR_CONFIG_LABEL_EDIT] == cs.STATUS_BAR_EDIT_OFF
        assert seg2[cs.STATUS_BAR_CONFIG_LABEL_INSTRUCTIONS] == cs.STATUS_BAR_EDIT_OFF

    assert (
        main_mod._abbreviated_repo(Path.home() / "Documents" / "platform")
        == "~/Documents/platform"
    )
    assert main_mod._abbreviated_repo(Path("/etc/hosts")) == "/etc/hosts"
    assert main_mod._abbreviated_repo(None) == ""
    with patch.object(main_mod.Path, "home", side_effect=RuntimeError):
        assert main_mod._abbreviated_repo(Path("/etc/hosts")) == "/etc/hosts"


def test_status_bar_html_and_rich_wrapping_and_branch_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        main_mod.app_context.session, "target_repo", Path("/tmp/target")
    )
    with patch("codebase_rag.main.settings") as mock_settings:
        mock_settings.active_orchestrator_config.model_id = "anthropic:claude-opus-4-7"
        mock_settings.active_cypher_config.model_id = "anthropic:claude-opus-4-7"

        # Wide: config inline after body, no newline in rich bar.
        with (
            patch("codebase_rag.main._git_state", return_value=None),
            patch("codebase_rag.main._terminal_columns", return_value=200),
        ):
            html = main_mod._status_bar_label()
            rendered_html = str(html.value) if hasattr(html, "value") else str(html)
            assert rendered_html.index(
                cs.STATUS_BAR_CONFIG_LABEL_O + ":"
            ) > rendered_html.index(main_mod._permission_mode_label())
            rich_wide = main_mod._rich_status_bar().plain
            assert (
                "\n" not in rich_wide
                and (cs.STATUS_BAR_CONFIG_LABEL_O + ":") in rich_wide
            )

        # Narrow: config wraps above body in HTML and adds newline in rich bar.
        with (
            patch("codebase_rag.main._git_state", return_value=None),
            patch("codebase_rag.main._terminal_columns", return_value=30),
        ):
            html_n = main_mod._status_bar_label()
            rendered_n = str(html_n.value) if hasattr(html_n, "value") else str(html_n)
            assert rendered_n.index(
                cs.STATUS_BAR_CONFIG_LABEL_O + ":"
            ) < rendered_n.index(main_mod._permission_mode_label())
            assert "\n" in main_mod._rich_status_bar().plain

        # Inline with git branch: branch appears after repo and mode label in both renderers.
        with (
            patch("codebase_rag.main._git_state", return_value=("feature/x", True)),
            patch("codebase_rag.main._terminal_columns", return_value=400),
        ):
            rich_b = main_mod._rich_status_bar().plain
            repo_label = f"{cs.STATUS_BAR_CONFIG_LABEL_REPO}:/tmp/target"
            assert rich_b.index(repo_label) < rich_b.index("feature/x")
            assert rich_b.index(main_mod._permission_mode_label()) < rich_b.index(
                "feature/x"
            )
            html_b = main_mod._status_bar_label()
            rendered_b = str(html_b.value) if hasattr(html_b, "value") else str(html_b)
            assert rendered_b.index(
                f"{cs.STATUS_BAR_CONFIG_LABEL_REPO}:"
            ) < rendered_b.index("feature/x")


def test_git_state_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_mod.app_context.session, "target_repo", None)
    assert main_mod._git_state() is None

    monkeypatch.setattr(
        main_mod.app_context.session, "target_repo", tmp_path / "missing"
    )
    assert main_mod._git_state() is None

    target = tmp_path / "target-repo"
    target.mkdir()
    monkeypatch.setattr(main_mod.app_context.session, "target_repo", target)
    captured: dict[str, object] = {}

    class _FakeCompleted:
        stdout = "## feature/x\n M something.py\n"

    def fake_run(cmd: object, **kwargs: object) -> _FakeCompleted:
        captured["cwd"] = kwargs.get("cwd")
        return _FakeCompleted()

    monkeypatch.setattr(main_mod.subprocess, "run", fake_run)
    assert main_mod._git_state() == ("feature/x", True)
    assert captured["cwd"] == target
