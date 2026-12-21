"""A -modfile in GOFLAGS and the go/types helper (issues #3805, #3806).

-modfile names the module file Go reads in place of the indexed module's
go.mod. go/packages asks Go its version with GO111MODULE=off before it loads
anything, and Go refuses -modfile outside module mode, so a helper that
inherited the flag failed every run (#3805). The helper's own build, run in
its source folder, took the flag as meant for the helper's module (#3806).

The driver is the Rust engine's (phase 3, step 5): the real one with the
real `go`, and through a fake `go` that records what each build and each
run of the helper is handed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.go_type_checker import engine_go_run
from codebase_rag.tests.fake_go_toolchain import (
    BUILD_OK,
    NOT_SET,
    RUN_ENV_RECORDER,
    FakeGo,
    needs_go_type_checker,
    needs_posix,
    records,
)
from codebase_rag.tests.test_symlink_policy import (
    _graph_lines,
    _stateful_updater,
    _write,
)
from evals.cgr_graph import _StatefulIngestor

# What a failed build leaves in the helper's cache, and the variable the
# driver hands the helper its module file in (#3805).
_BUILD_FAILED_MARKER = ".build-failed"
_MODFILE_ENV = "CGR_GO_MODFILE"
# A build that records the GOFLAGS and GOWORK it is handed, then builds with
# the real `go`, which the fake hands anything it does not answer itself.
_RECORD_THEN_BUILD = (
    f'printf "%s|%s\\n" "${{GOFLAGS-{NOT_SET}}}" "${{GOWORK-{NOT_SET}}}" '
    '>> "$fake/build-env"\n'
)
# The same, then the fake's own helper written in its place.
_RECORD_THEN_FAKE_BUILD = _RECORD_THEN_BUILD + BUILD_OK

# A -modfile by its path from the module, which Go reads from the folder the
# loads run in, and by an absolute path.
_MODFILE_GOFLAGS = ["-modfile=alt.mod", "-modfile={repo}/alt.mod"]

_REQUIRE_LIB = "module example.com/app\n\ngo 1.21\n\nrequire example.com/lib v0.0.0\n"

# Only the type checker proves that Loud implements Speaker through the Base
# it embeds, and that `lib.F()` leaves the module, where the name heuristics
# bind it to the local F. Both need `example.com/lib`, which only alt.mod's
# `replace` finds, so a load that reads go.mod instead checks nothing here.
_MAIN = """package main

import "example.com/lib"

type Speaker interface{ Speak() string }

type Base struct{}

func (Base) Speak() string { return "base" }

type Loud struct{ Base }

func F() {}

func main() {
\tlib.F()
\t_ = Loud{}.Speak()
}
"""


def _module_with_alt_mod(root: Path) -> Path:
    """A module whose module file is alt.mod: its go.mod, which Go needs to
    find the module's folder, requires `example.com/lib` but cannot find it."""
    repo = root / "repo"
    _write(root / "lib" / "go.mod", "module example.com/lib\n\ngo 1.21\n")
    _write(root / "lib" / "lib.go", "package lib\n\nfunc F() {}\n")
    _write(repo / "main.go", _MAIN)
    _write(repo / "alt.mod", f"{_REQUIRE_LIB}\nreplace example.com/lib => ../lib\n")
    _write(repo / "go.mod", _REQUIRE_LIB)
    return repo


def _graph(repo: Path) -> list[str]:
    store = _StatefulIngestor()
    _stateful_updater(repo, store).run(force=True)
    return _graph_lines(store)


def _keep_goflags(root: Path, monkeypatch: pytest.MonkeyPatch, goflags: str) -> None:
    """GOFLAGS kept in Go's settings file, named by GOENV, as `go env -w`
    keeps it, and left unset in the environment (PR #3807 review)."""
    monkeypatch.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    # Bytes with a bare newline, as `go env -w` writes them: a text-mode
    # write ends the line with CRLF on Windows, and Go, like the reader,
    # keeps the CR in the value.
    settings_file = root / "go-settings" / "env"
    settings_file.parent.mkdir(parents=True, exist_ok=True)
    settings_file.write_bytes(f"GOFLAGS={goflags}\n".encode())
    monkeypatch.setenv(cs.GO_ENV_GOENV, str(settings_file))


@pytest.fixture
def go_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """No GOFLAGS or GOWORK from the host, and no module fetched: a load
    that reads go.mod in alt.mod's place fails at once."""
    monkeypatch.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    monkeypatch.delenv(cs.GO_ENV_GOWORK, raising=False)
    monkeypatch.setenv("GOPROXY", "off")
    return monkeypatch


@pytest.mark.usefixtures("one_go_helper_per_session")
@pytest.mark.parametrize("kept", [False, True], ids=["environment", "settings-file"])
@pytest.mark.parametrize("goflags", _MODFILE_GOFLAGS)
def test_a_module_whose_modfile_is_named_gets_the_type_checkers_graph(
    tmp_path: Path, go_env: pytest.MonkeyPatch, goflags: str, kept: bool
) -> None:
    # GOFLAGS set in the environment, or kept in Go's settings file by `go
    # env -w`, which Go reads when the environment leaves it unset.
    needs_go_type_checker()
    go_env.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    repo = _module_with_alt_mod(tmp_path)
    if kept:
        _keep_goflags(tmp_path, go_env, goflags.format(repo=repo))
    else:
        go_env.setenv(cs.GO_ENV_GOFLAGS, goflags.format(repo=repo))

    with_modfile = _graph(repo)

    # alt.mod renamed to go.mod, and the go.mod it replaces kept as alt.mod,
    # so both runs list the same files.
    go_env.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    go_env.setenv(cs.GO_ENV_GOENV, cs.GO_ENV_FILE_OFF)
    (repo / "go.mod").rename(repo / "stub.mod")
    (repo / "alt.mod").rename(repo / "go.mod")
    (repo / "stub.mod").rename(repo / "alt.mod")
    renamed = _graph(repo)
    go_env.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    assert with_modfile == renamed != _graph(repo)


# Settings meant for the indexed module, which the helper's build must not
# read: a -modfile by its path from the module or an absolute one, vendoring,
# and the user's go.work, named by GOWORK or found above the helper's cache.
# Each with the GOFLAGS the build gets: -modcacherw alone is kept, so the
# module cache the build fills stays deletable.
_USER_MODULE_SETTINGS = [
    pytest.param({cs.GO_ENV_GOFLAGS: "-modfile=alt.mod"}, " ", id="relative-modfile"),
    pytest.param(
        {cs.GO_ENV_GOFLAGS: "-modfile={repo}/alt.mod"}, " ", id="absolute-modfile"
    ),
    pytest.param({cs.GO_ENV_GOFLAGS: "-mod=vendor"}, " ", id="vendor"),
    pytest.param(
        {cs.GO_ENV_GOFLAGS: "-mod=vendor -modcacherw"},
        "-modcacherw",
        id="vendor-modcacherw",
    ),
    pytest.param({cs.GO_ENV_GOWORK: "{root}/ws/go.work"}, " ", id="named-go-work"),
    pytest.param({}, " ", id="go-work-above-the-cache"),
]


@needs_posix
@pytest.mark.parametrize(("user_settings", "build_goflags"), _USER_MODULE_SETTINGS)
def test_a_cold_helper_cache_builds_the_helper_under_user_module_settings(
    tmp_path: Path,
    go_env: pytest.MonkeyPatch,
    fake_go: FakeGo,
    user_settings: dict[str, str],
    build_goflags: str,
) -> None:
    # The build runs in the helper's own folder, where a relative -modfile
    # names no file, an absolute one names the indexed module's, there is no
    # vendor folder, and no go.work of the user's uses the helper's module.
    needs_go_type_checker()
    fake_go.set(build=_RECORD_THEN_BUILD)
    repo = _module_with_alt_mod(tmp_path)
    _write(tmp_path / "ws" / "go.work", "go 1.21\n\nuse ../repo\n")
    if not user_settings:
        _write(tmp_path / "go.work", "go 1.21\n\nuse ./repo\n")
    cold = tmp_path / "cold-cgr-home"
    for name, value in user_settings.items():
        go_env.setenv(name, value.format(repo=repo, root=tmp_path))

    engine_go_run(repo, cgr_home=cold)

    assert fake_go.builds() == 1
    assert [path.name for path in cold.rglob("gotypes") if path.is_file()]
    assert not list(cold.rglob(_BUILD_FAILED_MARKER))
    assert records(fake_go.folder / "build-env") == [
        f"{build_goflags}|{cs.GO_WORK_OFF}"
    ]


@pytest.mark.usefixtures("one_go_helper_per_session")
@pytest.mark.parametrize(
    "goflags", ["-tags=cgrtag -modfile=alt.mod", "-modfile=alt.mod '-tags=cgrtag'"]
)
def test_the_loads_keep_the_other_goflags_beside_a_modfile(
    tmp_path: Path, go_env: pytest.MonkeyPatch, goflags: str
) -> None:
    needs_go_type_checker()
    repo = _module_with_alt_mod(tmp_path)
    _write(repo / "tagged.go", "//go:build cgrtag\n\npackage main\n\nfunc T() {}\n")
    go_env.setenv(cs.GO_ENV_GOFLAGS, goflags)

    facts, _events = engine_go_run(repo)

    assert facts.degraded_modules == ()
    assert {"main.go", "tagged.go"} <= facts.checked_files


# GOFLAGS, then the GOFLAGS and the module file the helper is handed. Every
# other field is kept as written. A GOFLAGS left empty stays a blank, which
# Go splits into no flags, as an empty one would make Go read GOFLAGS from
# its own settings file instead. The last -modfile wins, and an empty one is
# go.mod.
_HANDED = [
    ("-modfile=alt.mod", " ", "alt.mod"),
    ("-mod=mod --modfile=alt.mod", "-mod=mod", "alt.mod"),
    ("-tags=x '-modfile=alt b.mod' -mod=mod", "-tags=x -mod=mod", "alt b.mod"),
    ('-tags=x\t"-modfile=alt b.mod"', "-tags=x", "alt b.mod"),
    ("-modfile=other.mod -modfile=/abs/alt.mod", " ", "/abs/alt.mod"),
    ("-modfile=alt.mod -modfile=", " ", ""),
    ("-mod=mod", "-mod=mod", ""),
]


def _handed(root: Path, fake_go: FakeGo, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The GOFLAGS, the module file and the GOWORK of each helper run over a
    module at `root`, one `|`-joined line a run, as the fake's helper
    records them."""
    monkeypatch.delenv(cs.GO_ENV_GOWORK, raising=False)
    _write(root / "go.mod", "module example.com/app\n\ngo 1.21\n")
    record = fake_go.folder / "run-env"
    fake_go.set(helper=RUN_ENV_RECORDER.format(record=record, unset=NOT_SET))

    engine_go_run(root, cgr_home=root.parent / "cgr-home")
    return records(record)


@needs_posix
@pytest.mark.parametrize(("goflags", "handed", "modfile"), _HANDED)
def test_the_helper_is_handed_the_modfile_apart_from_its_goflags(
    tmp_path: Path,
    fake_go: FakeGo,
    monkeypatch: pytest.MonkeyPatch,
    goflags: str,
    handed: str,
    modfile: str,
) -> None:
    monkeypatch.setenv(cs.GO_ENV_GOFLAGS, goflags)

    runs = _handed(tmp_path / "module", fake_go, monkeypatch)

    assert runs == [f"{handed}|{modfile}|{NOT_SET}"]


# GOFLAGS kept in Go's settings file, and the GOFLAGS and the module file
# the helper is handed when the environment leaves GOFLAGS unset (None) or
# empty. A kept -modfile is cut out as one in the environment is, and the
# rest set, which keeps Go from reading the file's; a kept GOFLAGS without
# one is left as the environment had it, for Go to read itself.
_HANDED_FROM_FILE = [
    ("-tags=x -modfile=alt.mod", "-tags=x", "alt.mod"),
    ("'-modfile=alt b.mod'", " ", "alt b.mod"),
    ("-mod=mod", None, ""),
]


@needs_posix
@pytest.mark.parametrize("environment", [None, ""])
@pytest.mark.parametrize(("kept", "handed", "modfile"), _HANDED_FROM_FILE)
def test_the_helper_is_handed_a_kept_modfile_apart_from_its_goflags(
    tmp_path: Path,
    fake_go: FakeGo,
    monkeypatch: pytest.MonkeyPatch,
    environment: str | None,
    kept: str,
    handed: str | None,
    modfile: str,
) -> None:
    # Inherited, a kept -modfile reached go/packages' GO111MODULE=off query,
    # which Go refuses, and every run failed (PR #3807 review).
    _keep_goflags(tmp_path, monkeypatch, kept)
    if environment is not None:
        monkeypatch.setenv(cs.GO_ENV_GOFLAGS, environment)

    runs = _handed(tmp_path / "module", fake_go, monkeypatch)

    goflags = environment if handed is None else handed
    assert runs == [f"{NOT_SET if goflags is None else goflags}|{modfile}|{NOT_SET}"]


@needs_posix
def test_the_helpers_run_keeps_the_users_go_work(
    tmp_path: Path, fake_go: FakeGo, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unlike the build, the run loads the user's module, in their workspace.
    workfile = str(tmp_path / "go.work")
    monkeypatch.setenv(cs.GO_ENV_GOWORK, workfile)
    monkeypatch.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    _write(tmp_path / "module" / "go.mod", "module example.com/app\n\ngo 1.21\n")
    record = fake_go.folder / "run-env"
    fake_go.set(helper=RUN_ENV_RECORDER.format(record=record, unset=NOT_SET))

    engine_go_run(tmp_path / "module", cgr_home=tmp_path / "cgr-home")

    assert [run.split("|")[2] for run in records(record)] == [workfile]


# GOFLAGS, and the GOFLAGS the helper is built with: -modcacherw alone, as
# written, or a blank, which also keeps Go from reading GOFLAGS from its own
# settings file. None is GOFLAGS unset.
_BUILD_GOFLAGS = [
    (None, " "),
    ("", " "),
    ("-modfile=alt.mod", " "),
    ("-mod=vendor -tags=x", " "),
    ("-mod=vendor -modcacherw", "-modcacherw"),
    ("--modcacherw '-modfile=alt b.mod' -mod=mod", "--modcacherw"),
    ("'-modcacherw=false'\t-modfile=alt.mod", "'-modcacherw=false'"),
]


def _built_with(root: Path, fake_go: FakeGo) -> str:
    """The GOFLAGS and GOWORK the helper's one build is handed, `|`-joined,
    on a run over a module at `root`, its cache cold."""
    _write(root / "go.mod", "module example.com/app\n\ngo 1.21\n")
    fake_go.set(build=_RECORD_THEN_FAKE_BUILD, helper="echo '{}'")

    engine_go_run(root, cgr_home=root.parent / "cgr-home")
    [built] = records(fake_go.folder / "build-env")
    return built


@needs_posix
@pytest.mark.parametrize(("goflags", "built_with"), _BUILD_GOFLAGS)
def test_the_helper_is_built_outside_the_users_go_work_and_goflags(
    tmp_path: Path,
    fake_go: FakeGo,
    monkeypatch: pytest.MonkeyPatch,
    goflags: str | None,
    built_with: str,
) -> None:
    # Both name settings of the indexed module, never the helper's.
    monkeypatch.setenv(cs.GO_ENV_GOWORK, "/elsewhere/go.work")
    if goflags is None:
        monkeypatch.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    else:
        monkeypatch.setenv(cs.GO_ENV_GOFLAGS, goflags)

    built = _built_with(tmp_path / "module", fake_go)

    assert built == f"{built_with}|{cs.GO_WORK_OFF}"


@needs_posix
@pytest.mark.parametrize(
    ("kept", "built_with"), [case for case in _BUILD_GOFLAGS if case[0]]
)
def test_the_helper_is_built_with_a_kept_modcacherw_alone(
    tmp_path: Path,
    fake_go: FakeGo,
    monkeypatch: pytest.MonkeyPatch,
    kept: str,
    built_with: str,
) -> None:
    # `go env -w GOFLAGS=-modcacherw` is the usual way to keep it, and Go
    # reads it from the settings file when GOFLAGS is unset.
    _keep_goflags(tmp_path, monkeypatch, kept)

    built = _built_with(tmp_path / "module", fake_go)

    assert built.split("|")[0] == built_with
