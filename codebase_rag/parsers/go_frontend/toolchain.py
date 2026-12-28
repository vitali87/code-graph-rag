"""The toolchain a Go module asks for, read as a `go` command selects it.

Unless GOTOOLCHAIN names one, Go runs the newest of the installed toolchain
and what the `go` and `toolchain` lines of the active go.work name, or of the
module's go.mod where no workspace is active (cmd/go/internal/toolchain,
`modGoToolchain`). A newer one sets newer release tags, which can give a build
other files, so a line that moves the choice changes what the type checker
says of files nobody edited.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from ... import constants as cs
from ...utils.path_utils import is_regular_file
from .go_env import go_setting

_SELECTING_LINE = re.compile(r"^[ \t]*(?:go|toolchain)[ \t]+([^\s/]+)", re.MULTILINE)
_VERSION = re.compile(r"\b(?:go)?1\.(\d+)(?:(beta|rc)(\d+)|\.(\d+))?")
# `1.22` is the language version, which every release of 1.22 comes after.
_STAGES = {None: 0, "beta": 1, "rc": 2}
_RELEASED = 3


def _version_key(text: str) -> tuple[int, int, int] | None:
    match = _VERSION.search(text)
    if match is None:
        return None
    minor, stage, candidate, patch = match.groups()
    if patch is not None:
        return int(minor), _RELEASED, int(patch)
    return int(minor), _STAGES[stage], int(candidate or 0)


def _selecting_file(module: str) -> Path:
    """The go.work or go.mod whose lines select the toolchain of a `go`
    command run in `module`."""
    chosen = go_setting(cs.GO_ENV_GOWORK, module)
    if chosen in cs.GO_WORK_SEARCH:
        for folder in (Path(module), *Path(module).parents):
            if is_regular_file(folder / cs.GO_WORK_FILENAME):
                return folder / cs.GO_WORK_FILENAME
    elif chosen != cs.GO_WORK_OFF:
        return Path(chosen)
    return Path(module) / cs.DEP_FILE_GOMOD


def requested_toolchain(module: str, installed: str) -> str | None:
    """The version `module` has Go run in place of the `installed` one, or
    None where that one runs."""
    setting = go_setting(cs.GO_ENV_GOTOOLCHAIN, module)
    if setting and setting.rpartition("+")[2] not in cs.GO_TOOLCHAIN_SELECTS:
        return None
    try:
        text = _selecting_file(os.path.abspath(module)).read_text(
            encoding=cs.ENCODING_UTF8, errors=cs.DECODE_ERRORS_REPLACE
        )
    except OSError:
        return None
    asked = [
        (key, version)
        for version in _SELECTING_LINE.findall(text)
        if (key := _version_key(version))
    ]
    if not asked:
        return None
    key, version = max((key, version.removeprefix("go")) for key, version in asked)
    have = _version_key(installed)
    return version if have is None or key > have else None
