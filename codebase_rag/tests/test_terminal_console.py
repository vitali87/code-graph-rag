"""Issue #2397: output written to a file or pipe carries no escape codes.

The app console used to be built with ``force_terminal=True``, so every
line printed through it arrived in redirected logs wrapped in colour and
style sequences, ``NO_COLOR`` stripped only the colours, and long status
lines were hard-wrapped mid-sentence.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys

import pytest
from rich.panel import Panel

from codebase_rag import constants as cs
from codebase_rag.models import AppContext
from codebase_rag.utils.terminal_console import (
    TerminalAwareConsole,
    terminal_aware_console,
)

ESC = "\x1b["
STYLED_LINE = "[cyan]Knowledge graph sync done for 'pyproj'[/cyan] in 4.05s."
LONG_LINE = " ".join(
    ["Knowledge graph already in sync for 'x' (0.14s, no changes detected)."] * 3
)

_COLOUR_VARS = ("FORCE_COLOR", "NO_COLOR", "TTY_COMPATIBLE", "TERM", "COLUMNS")


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def _neutral_colour_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _COLOUR_VARS:
        monkeypatch.delenv(name, raising=False)


def test_terminal_console_styling_and_wrapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Plain file receives no ANSI escapes and does not hard-wrap plain messages.
    buf = io.StringIO()
    terminal_aware_console(file=buf).print(STYLED_LINE)
    assert ESC not in buf.getvalue()
    assert "4.05s" in buf.getvalue()

    long_buf = io.StringIO()
    terminal_aware_console(file=long_buf).print(LONG_LINE)
    assert long_buf.getvalue() == LONG_LINE + "\n"

    # Explicit soft_wrap=False wraps in a file; panels & mixed renderables wrap cleanly.
    nowrap_buf = io.StringIO()
    terminal_aware_console(file=nowrap_buf).print(LONG_LINE, soft_wrap=False)
    assert len(nowrap_buf.getvalue().splitlines()) > 1

    words = [f"w{i}" for i in range(60)]
    panel_buf = io.StringIO()
    panel_console = terminal_aware_console(file=panel_buf)
    panel_console.print(Panel(" ".join(words)))
    rendered = panel_buf.getvalue()
    assert all(word in rendered for word in words)
    assert max(len(line) for line in rendered.splitlines()) <= panel_console.width

    mixed_buf = io.StringIO()
    terminal_aware_console(file=mixed_buf).print("heading", Panel(" ".join(words)))
    assert all(word in mixed_buf.getvalue() for word in words)

    # FORCE_COLOR opts a file back into styling.
    with monkeypatch.context() as mp:
        mp.setenv("FORCE_COLOR", "1")
        forced = io.StringIO()
        terminal_aware_console(file=forced).print(STYLED_LINE)
        assert ESC in forced.getvalue()

    # Interactive terminal is styled and wraps long plain messages.
    tty = _FakeTTY()
    terminal_aware_console(file=tty).print(STYLED_LINE)
    assert ESC in tty.getvalue()

    wrap_tty = _FakeTTY()
    terminal_aware_console(file=wrap_tty).print(LONG_LINE)
    assert len(wrap_tty.getvalue().splitlines()) > 1

    # NO_COLOR drops colours; TERM=dumb writes no escapes on a terminal.
    with monkeypatch.context() as mp:
        mp.setenv("NO_COLOR", "1")
        nc_tty = _FakeTTY()
        terminal_aware_console(file=nc_tty).print(STYLED_LINE)
        assert "\x1b[36m" not in nc_tty.getvalue()

    with monkeypatch.context() as mp:
        mp.setenv("TERM", "dumb")
        dumb_tty = _FakeTTY()
        terminal_aware_console(file=dumb_tty).print(STYLED_LINE)
        assert ESC not in dumb_tty.getvalue()


def test_app_console_is_terminal_aware_and_pipe_clean() -> None:
    console = AppContext().console
    assert isinstance(console, TerminalAwareConsole)
    assert console.is_terminal == sys.stdout.isatty()

    env = {k: v for k, v in os.environ.items() if k not in _COLOUR_VARS}
    script = (
        "from codebase_rag.cli_runtime import app_context\n"
        f"app_context.console.print({STYLED_LINE!r})\n"
        f"app_context.console.print({LONG_LINE!r})\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        encoding=cs.ENCODING_UTF8,
        env=env,
        check=True,
        stdin=subprocess.DEVNULL,
    )
    assert ESC not in result.stdout
    assert LONG_LINE in result.stdout.splitlines()
