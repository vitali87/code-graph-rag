# Gate: every frontend helper-tool subprocess call is bounded (issue #1462).
#
# `available()` protects against a toolchain that is ABSENT. It does nothing
# for one that is present but wedged -- a stale build artifact, a lock, a
# network-backed module fetch -- and an unbounded `subprocess.run` in a
# frontend then blocks indexing with no diagnostic and no bound.
#
# A gate rather than per-call fixes, because the two offending calls were
# written alongside six that DID pass a timeout: the convention already
# existed and was silently not followed, which is exactly the drift a
# structural assertion catches and a point fix does not.
from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from unittest.mock import patch

from codebase_rag.go_type_checker import engine_go_run
from codebase_rag.tests.fake_go_toolchain import (
    BUILD_HANGS,
    BUILD_OK,
    FakeGo,
    needs_posix,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FRONTEND_ROOT = _REPO_ROOT / "codebase_rag" / "parsers"

# Frontend packages that shell out to a compiler or language server.
_FRONTEND_DIRS = (
    "go_frontend",
    "java_frontend",
    "csharp_frontend",
    "py_frontend",
    "cpp_frontend",
)

# Parser helpers that also invoke external language tools but sit directly
# under `parsers/` rather than in a *_frontend package. Both are bounded today;
# they are scanned so that STAYS true, which is the point of a gate rather than
# a sweep. Greptile found them missing by adding an unbounded call to each and
# observing the test still passed.
_FRONTEND_FILES = (
    "java_lombok.py",
    "stdlib_extractor.py",
)


def _scanned_paths() -> list[Path]:
    """Every file the gate covers: the frontend packages plus the loose helpers."""
    paths = [
        p for d in _FRONTEND_DIRS for p in sorted((_FRONTEND_ROOT / d).rglob("*.py"))
    ]
    paths += [_FRONTEND_ROOT / name for name in _FRONTEND_FILES]
    return paths


def _unbounded_run_calls(tree: ast.AST) -> list[int]:
    """Lines of `*.run(...)` calls with no `timeout=`.

    Matches on the `run` attribute rather than on `subprocess.run`
    specifically, so a module-level `from subprocess import run` is still
    seen. Over-reporting is the safe direction: a false positive costs one
    explicit timeout, a false negative costs an unbounded hang.
    """
    found: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = node.func
        name = target.attr if isinstance(target, ast.Attribute) else None
        if name is None and isinstance(target, ast.Name):
            name = target.id
        if name != "run":
            continue
        timeout = next((kw for kw in node.keywords if kw.arg == "timeout"), None)
        # `timeout=None` is the same as no timeout at all: subprocess treats it
        # as "wait forever". A presence check would accept it and report the
        # call bounded, so an explicit literal None counts as unbounded.
        if timeout is None or (
            isinstance(timeout.value, ast.Constant) and timeout.value.value is None
        ):
            found.append(node.lineno)
    return found


def test_every_frontend_subprocess_call_is_bounded() -> None:
    """An unbounded helper-tool call can hang indexing indefinitely.

    The protocol's invariant is that a missing toolchain degrades to the
    tree-sitter backbone, never worse. A wedged toolchain must degrade the
    same way, and only a timeout makes that possible.
    """
    offenders: list[str] = []
    for path in _scanned_paths():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        rel = path.relative_to(_REPO_ROOT).as_posix()
        offenders.extend(f"{rel}:{line}" for line in _unbounded_run_calls(tree))

    assert not offenders, (
        "frontend helper-tool calls with no timeout (issue #1462); a wedged "
        "toolchain blocks indexing with no bound:\n" + "\n".join(offenders)
    )


def test_the_scan_reaches_the_frontend_packages() -> None:
    """A control: the gate above passes vacuously if it parses nothing.

    An empty file list and a clean tree are indistinguishable in that
    assertion, which is the failure mode this repo keeps meeting.
    """
    seen = _scanned_paths()

    assert len(seen) >= len(_FRONTEND_DIRS), f"only {len(seen)} files scanned"
    # Every named loose helper must actually exist, or a rename silently
    # removes it from the gate's coverage and nothing reports the hole.
    missing = [
        name for name in _FRONTEND_FILES if not (_FRONTEND_ROOT / name).is_file()
    ]
    assert not missing, f"scanned helpers that no longer exist: {missing}"


def test_the_detector_recognises_bounded_and_unbounded_calls() -> None:
    """A second control: the matcher must fire and stay quiet correctly.

    Proves the gate can fail, rather than being green because its detection
    is broken.
    """
    assert _unbounded_run_calls(ast.parse("subprocess.run(['x'])")) == [1]
    assert _unbounded_run_calls(ast.parse("run(['x'])")) == [1]
    # `timeout=None` means wait forever, so a presence check is not enough.
    assert _unbounded_run_calls(ast.parse("subprocess.run(['x'], timeout=None)")) == [1]
    assert _unbounded_run_calls(ast.parse("subprocess.run(['x'], timeout=5)")) == []
    # A named constant is accepted: the gate cannot evaluate it, and rejecting
    # every non-literal would make the established `timeout=_RUN_TIMEOUT`
    # convention unusable.
    assert _unbounded_run_calls(ast.parse("subprocess.run(['x'], timeout=T)")) == []


@needs_posix
def test_a_timed_out_go_build_degrades_rather_than_raising(
    tmp_path: Path, fake_go: FakeGo
) -> None:
    """A wedged `go build` must leave the run to the heuristics, not fail it.

    The timeout is only half the fix. An error escaping the build would turn
    a hung toolchain into a FAILED INDEX, which inverts the protocol's
    invariant that a missing toolchain degrades to the tree-sitter backbone and
    never worse. And a timeout says nothing about whether the helper builds,
    so it is not remembered as a failed build (PR #2417). The Rust engine's
    driver builds the helper, through a fake `go` whose build never ends.
    """
    fake_go.set(build=BUILD_HANGS)
    repo = _go_module(tmp_path)
    home = tmp_path / "home"

    facts, _events = engine_go_run(repo, cgr_home=home, limits={"build_timeout": 1})

    assert facts.analysed_modules == ()
    assert facts.call_sites == {}
    assert not list(home.rglob(_BUILD_FAILED_MARKER))


def test_a_timed_out_dotnet_build_degrades_rather_than_raising(
    tmp_path: Path,
) -> None:
    """The same for `dotnet build`, which restores packages over the network."""
    from codebase_rag.parsers.csharp_frontend import frontend as csf

    with patch.object(
        csf.subprocess, "run", side_effect=subprocess.TimeoutExpired("dotnet", 1)
    ):
        assert (
            csf._compile_tool("/usr/bin/dotnet", tmp_path / "s", tmp_path / "o")
            is False
        )


@needs_posix
def test_a_successful_build_still_reports_success(
    tmp_path: Path, fake_go: FakeGo
) -> None:
    """The control: without it, a driver that never built would pass.

    The assertions above are satisfied by an implementation that never
    succeeds, so the boundary has to be pinned from the other side too.
    """
    fake_go.set(build=BUILD_OK, helper="echo '{}'")
    repo = _go_module(tmp_path)

    facts, _events = engine_go_run(repo, cgr_home=tmp_path / "home")

    assert fake_go.builds() == 1
    assert facts.analysed_modules == (".",)


# What a failed build leaves in the helper's cache.
_BUILD_FAILED_MARKER = ".build-failed"


def _go_module(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    (repo / "go.mod").write_text("module example.com/x\n\ngo 1.22\n")
    return repo
