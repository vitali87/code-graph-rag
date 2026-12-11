"""Editor link resolution: CGR_EDITOR, auto-detection, URL and diff templates."""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.editor_links import (
    EditorTemplateError,
    diff_command,
    diff_link,
    editor_url,
    resolve_editor,
    url_template_problem,
)


@pytest.fixture(autouse=True)
def _neutral_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(cs.ENV_CF_BUNDLE_ID, raising=False)
    monkeypatch.delenv(cs.ENV_TERM_PROGRAM, raising=False)
    monkeypatch.setattr(settings, "CGR_EDITOR", cs.EDITOR_AUTO)
    monkeypatch.setattr(settings, "CGR_EDITOR_URL_TEMPLATE", None)
    monkeypatch.setattr(settings, "CGR_DIFF_COMMAND", None)


class TestResolveEditor:
    def test_explicit_setting_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "CGR_EDITOR", "zed")
        monkeypatch.setenv(cs.ENV_CF_BUNDLE_ID, "com.todesktop.cursor")
        assert resolve_editor() == "zed"

    def test_auto_detects_host_bundle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(cs.ENV_CF_BUNDLE_ID, "com.todesktop.Cursor")
        assert resolve_editor() == "cursor"

    def test_auto_falls_back_to_vscode(self) -> None:
        assert resolve_editor() == cs.EDITOR_VSCODE


class TestEditorUrl:
    def test_default_vscode_url_carries_path_and_line(self) -> None:
        url = editor_url(Path("/repo/pkg/mod.py"), 42)
        assert url == "vscode://file//repo/pkg/mod.py:42"

    def test_spaces_are_percent_encoded(self) -> None:
        url = editor_url(Path("/My Repo/mod.py"), 7)
        assert url == "vscode://file//My%20Repo/mod.py:7"

    def test_none_editor_wins_over_custom_template(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # CGR_EDITOR=none means "no links", full stop; a leftover custom
        # template must not resurrect them (diff_link already behaves so).
        monkeypatch.setattr(settings, "CGR_EDITOR_URL_TEMPLATE", "myed://{path}#{line}")
        monkeypatch.setattr(settings, "CGR_EDITOR", cs.EDITOR_NONE)
        assert editor_url(Path("/repo/mod.py"), 3) is None


class TestDiffCommand:
    # Diff argv paths are intentionally OS-native (str(Path), backslashes
    # on Windows): they go to the editor binary's argv, not into a URL.

    def test_paths_with_spaces_stay_single_arguments(self) -> None:
        argv = diff_command(Path("/My Repo/a.py"), Path("/My Repo/b.py"))
        assert argv == [
            "code",
            "--diff",
            str(Path("/My Repo/a.py")),
            str(Path("/My Repo/b.py")),
        ]

    def test_custom_command_template(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "CGR_DIFF_COMMAND", "meld {left} {right}")
        assert diff_command(Path("/r/a"), Path("/r/b")) == [
            "meld",
            str(Path("/r/a")),
            str(Path("/r/b")),
        ]


class TestDiffLink:
    def test_pair_link_encodes_both_locations(self) -> None:
        url = diff_link(Path("/repo/a.py"), 5, Path("/repo/b.py"), 8)
        assert url == "diff://open?left=%2Frepo%2Fa.py%3A5&right=%2Frepo%2Fb.py%3A8"


class TestMalformedTemplates:
    """User template typos degrade or error cleanly, never traceback."""

    def test_unknown_url_placeholder_disables_links_with_problem(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "CGR_EDITOR_URL_TEMPLATE", "ed://{unknown}")
        assert editor_url(Path("/r/a.py"), 1) is None
        problem = url_template_problem()
        assert problem is not None
        assert "{path}" in problem
        assert "{line}" in problem

    def test_unknown_diff_placeholder_raises_actionable_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "CGR_DIFF_COMMAND", "tool {oops}")
        with pytest.raises(EditorTemplateError, match=r"\{left\}"):
            diff_command(Path("/r/a"), Path("/r/b"))
