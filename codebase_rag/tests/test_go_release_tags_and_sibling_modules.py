"""Go links that were labelled guesses although the build or the compiler
settles them.

A file under `//go:build go1.16` is in every build a supported Go makes, so
a call into it runs in all of them. And a repository can hold several
modules joined by a local `replace` or a `go.work`: the type checker reads
one module at a time, but it loads the sibling's packages from the
repository, so a call into them, and a type satisfying their interface, are
proved too.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.go_sources import built_apart
from codebase_rag.go_type_checker import engine_go_payload, engine_go_run
from codebase_rag.tests.conftest import get_relationships, run_updater
from codebase_rag.tests.fake_go_toolchain import needs_go_type_checker

pytestmark = pytest.mark.usefixtures(
    "one_go_helper_per_session", "fingerprint_inputs_once_per_session"
)


def _write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding=cs.ENCODING_UTF8)
    return root


# --- release tags ----------------------------------------------------------


# A file no build constraint holds, which is in every build.
_ALWAYS = None
# A build constraint Go refuses, so whether the file is built is unknown.
_UNREADABLE = "mine &&"


def _header(constraint: str | None) -> str:
    return "" if constraint is None else f"//go:build {constraint}\n\n"


def _certain(root: Path, *pairs: tuple[str | None, str | None]) -> list[bool]:
    """For each pair of build constraints, whether a call from a file under
    the first into a file under the second is labelled exact, not a guess:
    every build that holds the caller holds the callee."""
    files = {"go.mod": "module example.com/proj\n\ngo 1.24\n"}
    for number, (caller, callee) in enumerate(pairs):
        clause = f"package p{number}\n\n"
        files[f"p{number}/use.go"] = f"{_header(caller)}{clause}func Use() {{ Fn() }}\n"
        files[f"p{number}/def.go"] = f"{_header(callee)}{clause}func Fn() {{}}\n"
    ingestor = MagicMock()
    run_updater(_write(root / "proj", files), ingestor)
    labels = {
        call.args[0][2]: (call.kwargs.get("properties") or call.args[3])[
            cs.KEY_RESOLUTION
        ]
        for call in get_relationships(ingestor, cs.RelationshipType.CALLS)
    }
    found = [labels[f"proj.p{number}.use.Use"] for number in range(len(pairs))]
    assert set(found) <= {cs.EdgeResolution.EXACT, cs.EdgeResolution.HEURISTIC}
    return [label == cs.EdgeResolution.EXACT for label in found]


def test_every_supported_go_sets_an_old_release_tag(tmp_path: Path) -> None:
    tags = ["go1.1", "go1.9", "go1.16", "go1.20"]
    assert all(_certain(tmp_path / "plain", *((_ALWAYS, tag) for tag in tags)))
    both = [("linux", f"{tag} && linux") for tag in tags]
    assert all(_certain(tmp_path / "linux", *both))


def test_any_other_tag_is_not_in_every_build(tmp_path: Path) -> None:
    tags = ["go1.21", "go1.99", "go1.0", "go1.016", "go1", "go1.16x", "go2.1", "mine"]
    assert not any(_certain(tmp_path, *((_ALWAYS, tag) for tag in tags)))


def test_a_file_for_older_go_only_keeps_its_own_builds(tmp_path: Path) -> None:
    old, new = "!go1.16", "go1.16"
    # Neither calls the other's copy, and a file in every build does not
    # run the old one everywhere.
    assert _certain(
        tmp_path,
        (old, new),
        (new, old),
        (_ALWAYS, old),
        (old, old),
        (_ALWAYS, "go1.16 && linux"),
        (_UNREADABLE, new),
    ) == [False, False, False, True, False, False]


@pytest.mark.parametrize("claim", ["go1.20", "go1.16 || go1.20"])
def test_a_file_for_older_go_only_sets_no_newer_releases_tag(
    claim: str, tmp_path: Path
) -> None:
    assert _certain(
        tmp_path,
        ("!go1.16", claim),
        ("!go1.16 && linux", claim),
        ("go1.16", claim),
    ) == [False, False, True]


def test_old_and_new_copies_of_a_function_are_still_build_variants(
    tmp_path: Path,
) -> None:
    root = _write(
        tmp_path / "copies",
        {
            "a_old.go": "//go:build !go1.16\n\npackage p\n",
            "a_new.go": "//go:build go1.16\n\npackage p\n",
            "use.go": "package p\n",
        },
    )
    assert built_apart(root, "a_old.go", "a_new.go")
    assert not built_apart(root, "use.go", "a_new.go")
    assert _certain(tmp_path, (_ALWAYS, "go1.16"), (_ALWAYS, "!go1.16")) == [
        True,
        False,
    ]


# --- sibling modules -------------------------------------------------------

CORE = """package core

type Fs interface {
\tOpen(name string) error
}

type Mem struct{}

func (Mem) Open(name string) error { return nil }

func Use(fs Fs) error { return fs.Open("x") }

type File interface{ Close() error }

type Maker interface{ Make() File }

type Plain struct{}

func (Plain) Make() File { return nil }

func Produce(m Maker) File { return m.Make() }
"""
CLOUD = """package cloud

import "example.com/proj/core"

type Bucket struct{}

func (*Bucket) Open(name string) error { return nil }

type Closed struct{}

func (Closed) Open(name int) error { return nil }

func New() core.Fs { return &Bucket{} }

type Blob struct{}

func (*Blob) Close() error { return nil }

type Narrow struct{}

func (Narrow) Make() *Blob { return &Blob{} }

func Run() error { return core.Use(New()) }
"""
MODULES = {
    "go.mod": "module example.com/proj\n\ngo 1.24\n",
    "core/core.go": CORE,
    "cloud/cloud.go": CLOUD,
    "cloud/go.mod": (
        "module example.com/proj/cloud\n\ngo 1.24\n\n"
        "require example.com/proj v0.0.0\n\n"
        "replace example.com/proj => ../\n"
    ),
}
WORKSPACE = {
    **MODULES,
    "cloud/go.mod": "module example.com/proj/cloud\n\ngo 1.24\n",
    "go.work": "go 1.24\n\nuse (\n\t.\n\t./cloud\n)\n",
}


def _at(source: str, needle: str, name: str) -> tuple[int, int]:
    for number, line in enumerate(source.splitlines(), 1):
        if (column := line.find(needle)) >= 0:
            return number, column + needle.index(name)
    raise AssertionError(needle)


@pytest.fixture(params=["replace", "workspace"])
def repo(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    needs_go_type_checker()
    files = MODULES if request.param == "replace" else WORKSPACE
    return _write(tmp_path / "proj", files)


def test_a_call_and_a_pair_across_modules_are_compiler_facts(repo: Path) -> None:
    facts, _events = engine_go_run(repo)
    assert facts.degraded_modules == ()
    line, col = _at(CLOUD, "core.Use(", "Use")
    site = facts.call_sites[("cloud/cloud.go", line, col, "Use")]
    assert (site.target_file, site.target_line, site.target_col) == (
        "core/core.go",
        *_at(CORE, "func Use(", "Use"),
    )
    pairs = {
        ((p.impl_file, p.impl_line), (p.iface_file, p.iface_line, p.iface_col))
        for p in facts.implements
    }
    interface = ("core/core.go", *_at(CORE, "type Fs", "Fs"))
    bucket = _at(CLOUD, "type Bucket", "Bucket")[0]
    closed = _at(CLOUD, "type Closed", "Closed")[0]
    assert (("cloud/cloud.go", bucket), interface) in pairs
    # A method of the right name and the wrong type satisfies nothing.
    assert (("cloud/cloud.go", closed), interface) not in pairs


def test_no_guess_is_left_between_sibling_modules(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    ingestor = MagicMock()
    run_updater(repo, ingestor)
    calls = {
        (call.args[0][2], call.args[2][2]): (
            call.kwargs.get("properties") or call.args[3]
        )[cs.KEY_RESOLUTION]
        for call in get_relationships(ingestor, cs.RelationshipType.CALLS)
    }
    use = "proj.core.core.Use"
    assert calls[("proj.cloud.cloud.Run", use)] == cs.EdgeResolution.EXACT
    assert calls[(use, "proj.core.core.Fs.Open")] == cs.EdgeResolution.EXACT
    assert calls[(use, "proj.cloud.cloud.Bucket.Open")] == cs.EdgeResolution.OVERLOAD
    assert calls[(use, "proj.core.core.Mem.Open")] == cs.EdgeResolution.OVERLOAD
    assert (use, "proj.cloud.cloud.Closed.Open") not in calls
    # `Narrow.Make` has the name and the counts of `Maker.Make`, and returns
    # another type: the compiler refuses the pair, so nothing calls it.
    produce = "proj.core.core.Produce"
    assert (produce, "proj.core.core.Plain.Make") in calls
    assert (produce, "proj.cloud.cloud.Narrow.Make") not in calls
    assert ("proj.cloud.cloud.Narrow", "proj.core.core.Maker") not in {
        (call.args[0][2], call.args[2][2])
        for call in get_relationships(ingestor, cs.RelationshipType.IMPLEMENTS)
    }


def test_a_test_only_type_is_not_refused_a_siblings_interface(tmp_path: Path) -> None:
    # A test file inside package `a` makes Go compile `a` again for the test,
    # so `a.X` there is not the `a.X` that the plain `b` was compiled with.
    needs_go_type_checker()
    require = "\n\ngo 1.24\n\nrequire example.com/{0} v0.0.0\n\nreplace example.com/{0} => ../{0}\n"
    repo = _write(
        tmp_path / "proj",
        {
            "a/go.mod": f"module example.com/a{require.format('b')}",
            "a/a.go": "package a\n\ntype X struct{}\n",
            "a/inside_test.go": "package a\n\nfunc internalHelper() {}\n",
            "a/outside_test.go": """package a_test

import (
\t"example.com/a"
\t"example.com/b"
)

type T struct{}

func (T) M(a.X) {}

type J interface{ N(a.X) }

var _ b.I = T{}
var _ J = b.S{}
""",
            "a/consumer/consumer.go": """package consumer

import "example.com/b"

var _ b.I
""",
            "b/go.mod": f"module example.com/b{require.format('a')}",
            "b/b.go": """package b

import "example.com/a"

type I interface{ M(a.X) }

type S struct{}

func (S) N(a.X) {}
""",
        },
    )
    facts, _events = engine_go_run(repo)
    assert facts.degraded_modules == ()
    assert facts.refuted == ()


def test_a_published_copy_of_a_sibling_is_not_the_repositorys() -> None:
    # The module loaded from the module cache shares the sibling's path but
    # not its folder: its declarations are not in this repository.
    payload = (
        b'{"externals": [{"file": "a.go", "line": 1, "col": 2, "name": "F",'
        b' "module": "example.com/lib", "dir": "/cache/lib",'
        b' "tfile": "../lib/f.go", "tline": 3, "tcol": 5}],'
        b' "implements": [{"file": "a.go", "line": 7, "col": 5,'
        b' "ifile": "../lib/i.go", "iline": 2, "icol": 5,'
        b' "imodule": "example.com/lib", "idir": "/cache/lib"}]}'
    )
    here = {"example.com/lib": frozenset({Path("/repo/lib")})}
    facts, _events = engine_go_payload(payload, b"", here)
    assert facts is not None
    assert facts.call_sites == {}
    assert facts.implements == []
    assert facts.external_sites == {("a.go", 1, 2, "F")}
