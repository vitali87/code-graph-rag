# Go semantic frontend (issue #1179): a bundled go/packages tool that emits
# exact first-party call targets (embedded-struct method promotion and scope
# shadowing resolved by the real type rules) and external-site facts for callees
# that leave the module. The registry/adapter tests drive the wiring with
# synthetic facts and need no go toolchain; the end-to-end test runs the real
# bundled tool and skips when `go` is absent. The payload reader's tests are
# Rust's (`engine/go/gotypes/tests.rs`).
import json
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.go_type_checker import engine_go_run
from codebase_rag.parsers.frontends import FRONTENDS, SemanticFacts
from codebase_rag.parsers.frontends.go import GoFrontend, _adapt_go_semantic_facts
from codebase_rag.parsers.frontends.protocol import (
    ImplementsPair,
    LanguageFrontend,
    ResolvedCallSite,
)
from codebase_rag.parsers.go_frontend import (
    GoCallSite,
    GoImplements,
    GoSemanticFacts,
    find_go_module,
)
from codebase_rag.tests.fake_go_toolchain import (
    NOT_SET,
    FakeGo,
    needs_go_type_checker,
    needs_posix,
    records,
)

_FIXTURE = """package main

import "fmt"

type Base struct{}

func (b Base) Hello() string { return "hi" }

type Outer struct {
\tBase
}

func run(fn func() string) string { return fn() }

func main() {
\to := Outer{}
\ts := "café"; _ = o.Hello() + s
\t_ = run(greet)
\tfmt.Println("external")
}

func greet() string { return "greet" }
"""


def _byte_loc(source: str, needle: str) -> tuple[int, int]:
    # (1-based line, 0-based BYTE column) of the first occurrence of `needle`,
    # matching tree-sitter's start_point and the gotypes tool's emitted columns.
    for line_no, line in enumerate(source.splitlines(), 1):
        idx = line.find(needle)
        if idx >= 0:
            return line_no, len(line[:idx].encode("utf-8"))
    raise AssertionError(needle)


def test_go_frontend_is_registered() -> None:
    frontend = FRONTENDS.get(cs.SupportedLanguage.GO)
    assert frontend is not None
    assert frontend.language == cs.SupportedLanguage.GO
    assert isinstance(frontend, LanguageFrontend)
    assert isinstance(frontend.available(), bool)


def test_find_go_module_discovers_gomod(tmp_path: Path) -> None:
    assert find_go_module(tmp_path) is None
    (tmp_path / "go.mod").write_text("module example.com/x\n\ngo 1.23\n")
    found = find_go_module(tmp_path)
    assert found is not None
    assert found.name == "go.mod"


def test_applies_requires_a_go_module(tmp_path: Path) -> None:
    frontend = GoFrontend()
    assert frontend.applies(tmp_path) is False
    (tmp_path / "go.mod").write_text("module example.com/x\n\ngo 1.23\n")
    assert frontend.applies(tmp_path) is True


def test_adapter_maps_go_facts_to_semantic_facts() -> None:
    facts = GoSemanticFacts(
        call_sites={("a.go", 5, 8, "Handle"): GoCallSite("Handle", "b.go", 3, 4)},
        external_sites={("a.go", 11, 8, "Println")},
        implements=[GoImplements("a.go", 9, 5, "b.go", 5, 5)],
        checked_files=frozenset({"a.go", "b.go"}),
        compared_types=frozenset({("a.go", 9, 5)}),
    )
    adapted = _adapt_go_semantic_facts(facts)
    assert isinstance(adapted, SemanticFacts)
    assert adapted.resolved_call_sites[("a.go", 5, 8, "Handle")] == ResolvedCallSite(
        "Handle", "b.go", 3, 4
    )
    assert adapted.external_sites == {("a.go", 11, 8, "Println")}
    # GoImplements maps 1:1 onto the generic implements_pairs family.
    assert adapted.implements_pairs == [ImplementsPair("a.go", 9, 5, "b.go", 5, 5)]
    assert adapted.checked_files == {"a.go", "b.go"}
    assert adapted.compared_types == {("a.go", 9, 5)}
    # The Go frontend leaves the C#-specific families empty.
    assert adapted.base_kinds == {}
    assert adapted.partial_groups == []
    assert adapted.query_calls == []


def test_adapter_of_empty_facts_is_empty() -> None:
    assert _adapt_go_semantic_facts(GoSemanticFacts({}, set(), [])).is_empty()


@pytest.mark.usefixtures(
    "one_go_helper_per_session", "fingerprint_inputs_once_per_session"
)
def test_gotypes_tool_emits_call_and_external_facts(tmp_path: Path) -> None:
    # End-to-end against the real bundled tool: the compiled gotypes frontend
    # must resolve an embedded-struct PROMOTED method call to its exact
    # declaration (a bind the name trie cannot make), report a stdlib call as
    # an external site (never a first-party fact), and emit 0-based BYTE
    # columns even past a multibyte prefix on the call line.
    # Probe the build explicitly: an offline/deps-missing failure is a legitimate
    # environment skip, but once the tool builds the fixture ALWAYS contains
    # Hello and Println, so empty facts below are a real regression, not a skip.
    needs_go_type_checker()
    (tmp_path / "go.mod").write_text("module example.com/fix\n\ngo 1.23\n")
    (tmp_path / "main.go").write_text(_FIXTURE, encoding="utf-8")

    facts, _events = engine_go_run(tmp_path)

    # The call site is on the unique multibyte ("café") line; the target is the
    # method declaration ("Hello() string" appears only there).
    call_line = next(
        i for i, line in enumerate(_FIXTURE.splitlines(), 1) if "café" in line
    )
    call_text = _FIXTURE.splitlines()[call_line - 1]
    hello_col = len(call_text[: call_text.index("Hello")].encode("utf-8"))
    target_line, target_col = _byte_loc(_FIXTURE, "Hello() string")
    assert facts.call_sites[("main.go", call_line, hello_col, "Hello")] == GoCallSite(
        "Hello", "main.go", target_line, target_col
    )

    println_line, println_col = _byte_loc(_FIXTURE, "Println")
    assert ("main.go", println_line, println_col, "Println") in facts.external_sites
    assert not any(key[3] == "Println" for key in facts.call_sites)


_IMPLEMENTS_FIXTURE = """package main

type Speaker interface{ Speak() string }

type Dog struct{}

func (d Dog) Speak() string { return "woof" }

type Box[T any] struct{ v T }

func (b Box[T]) Speak() string { return "box" }

func main() {
\t_ = Dog{}
\t_ = Box[int]{}
}
"""


@pytest.mark.usefixtures(
    "one_go_helper_per_session", "fingerprint_inputs_once_per_session"
)
def test_gotypes_tool_emits_implements_and_skips_generics(tmp_path: Path) -> None:
    # End-to-end: the tool must emit the Dog -> Speaker pair proven by
    # types.Implements, keyed on both declaring NAME tokens, AND must SKIP the
    # generic Box[T] even though it structurally satisfies Speaker --
    # types.Implements is not contractually specified for uninstantiated
    # generics, so the frontend degrades to tree-sitter there rather than emit a
    # version-dependent edge (must not crash on the generic, either).
    needs_go_type_checker()
    (tmp_path / "go.mod").write_text("module example.com/impl\n\ngo 1.23\n")
    (tmp_path / "main.go").write_text(_IMPLEMENTS_FIXTURE, encoding="utf-8")

    facts, _events = engine_go_run(tmp_path)

    dog_line, dog_col = _byte_loc(_IMPLEMENTS_FIXTURE, "Dog struct")
    iface_line, iface_col = _byte_loc(_IMPLEMENTS_FIXTURE, "Speaker interface")
    # Exactly one pair: Dog -> Speaker. The generic Box[T] structurally
    # satisfies Speaker too, so its absence here proves the generic skip.
    assert facts.implements == [
        GoImplements("main.go", dog_line, dog_col, "main.go", iface_line, iface_col)
    ]


def _answer_each_anchor(
    fake_go: FakeGo, repo: Path, payloads: dict[str, dict], root_runs: str = ""
) -> Path:
    """The fake's helper records each anchor it is run on, by its path from
    `repo` (`.` for the root), and prints the payload `payloads` holds for
    it, or an empty one; `root_runs`, when given, runs in place of the
    root's answer. Returns the record."""
    record = fake_go.folder / "invoked"
    answers = []
    for index, (rel, payload) in enumerate(sorted(payloads.items())):
        answer = fake_go.folder / f"answer-{index}.json"
        answer.write_text(json.dumps(payload), encoding="utf-8")
        answers.append(f'"{repo / rel}") cat "{answer}" ;;')
    if root_runs:
        answers.insert(0, f'"{repo}") {root_runs} ;;')
    fake_go.set(
        helper=(
            f'printf "%s\\n" "${{1#{repo}}}" >> "{record}"\n'
            'case "$1" in\n' + "\n".join(answers) + "\n*) echo '{}' ;;\nesac\n"
        )
    )
    return record


def _invoked(record: Path) -> list[str]:
    return [line.lstrip("/") or "." for line in records(record)]


@needs_posix
def test_nested_modules_each_get_a_tool_run_with_reanchored_paths(
    tmp_path: Path, fake_go: FakeGo
) -> None:
    # Issue #1227: `./...` never descends into a nested go.mod, so the tool
    # must run once per module root; each run emits module-relative paths
    # that re-anchor to the repo root before merging.
    repo = tmp_path / "repo"
    (repo / "sub" / "tool").mkdir(parents=True)
    (repo / "go.mod").write_text("module example.com/root\n\ngo 1.22\n")
    (repo / "sub" / "tool" / "go.mod").write_text(
        "module example.com/tool\n\ngo 1.22\n"
    )
    record = _answer_each_anchor(
        fake_go,
        repo,
        {
            ".": {
                "calls": [
                    {
                        "file": "main.go",
                        "line": 5,
                        "col": 2,
                        "name": "Run",
                        "tfile": "lib.go",
                        "tline": 3,
                        "tcol": 5,
                    }
                ],
                "externals": [],
                "checked": ["main.go", "lib.go"],
            },
            "sub/tool": {
                "calls": [
                    {
                        "file": "cmd.go",
                        "line": 8,
                        "col": 1,
                        "name": "Go",
                        "tfile": "cmd.go",
                        "tline": 2,
                        "tcol": 5,
                    }
                ],
                "externals": [
                    {"file": "cmd.go", "line": 9, "col": 1, "name": "Printf"}
                ],
                "implements": [
                    {
                        "file": "cmd.go",
                        "line": 12,
                        "col": 5,
                        "ifile": "iface.go",
                        "iline": 4,
                        "icol": 5,
                    }
                ],
                "checked": ["cmd.go", "iface.go"],
                "compared": [{"file": "cmd.go", "line": 12, "col": 5}],
            },
        },
    )

    facts, _events = engine_go_run(repo, cgr_home=tmp_path / "home")

    assert sorted(_invoked(record)) == [".", "sub/tool"]
    assert facts.call_sites[("main.go", 5, 2, "Run")] == GoCallSite(
        "Run", "lib.go", 3, 5
    )
    assert facts.call_sites[("sub/tool/cmd.go", 8, 1, "Go")] == GoCallSite(
        "Go", "sub/tool/cmd.go", 2, 5
    )
    assert facts.external_sites == {("sub/tool/cmd.go", 9, 1, "Printf")}
    assert facts.implements == [
        GoImplements("sub/tool/cmd.go", 12, 5, "sub/tool/iface.go", 4, 5)
    ]
    assert facts.checked_files == {
        "main.go",
        "lib.go",
        "sub/tool/cmd.go",
        "sub/tool/iface.go",
    }
    assert facts.compared_types == {("sub/tool/cmd.go", 12, 5)}


@needs_posix
def test_ignored_directories_never_get_a_tool_run(
    tmp_path: Path, fake_go: FakeGo
) -> None:
    repo = tmp_path / "repo"
    (repo / "vendor" / "dep").mkdir(parents=True)
    (repo / "go.mod").write_text("module example.com/root\n\ngo 1.22\n")
    (repo / "vendor" / "dep" / "go.mod").write_text(
        "module example.com/dep\n\ngo 1.22\n"
    )
    record = _answer_each_anchor(fake_go, repo, {})

    engine_go_run(repo, cgr_home=tmp_path / "home")

    assert _invoked(record) == ["."]


@needs_posix
def test_one_failing_module_degrades_only_itself(
    tmp_path: Path, fake_go: FakeGo
) -> None:
    # A per-module tool failure (timeout, crash) must drop only that
    # module's facts to tree-sitter; the sibling module's facts survive.
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    (repo / "go.mod").write_text("module example.com/root\n\ngo 1.22\n")
    (repo / "sub" / "go.mod").write_text("module example.com/sub\n\ngo 1.22\n")
    record = _answer_each_anchor(
        fake_go,
        repo,
        {
            "sub": {
                "calls": [
                    {
                        "file": "s.go",
                        "line": 3,
                        "col": 1,
                        "name": "Do",
                        "tfile": "s.go",
                        "tline": 1,
                        "tcol": 5,
                    }
                ],
                "externals": [],
            }
        },
        root_runs="exec sleep 60",
    )

    facts, _events = engine_go_run(
        repo, cgr_home=tmp_path / "home", limits={"run_timeout": 1}
    )

    assert facts.call_sites == {
        ("sub/s.go", 3, 1, "Do"): GoCallSite("Do", "sub/s.go", 1, 5)
    }
    assert facts.external_sites == set()
    assert facts.implements == []
    assert _invoked(record) == [".", "sub"]


# A build that records the GOOS, GOARCH and CGO_ENABLED it is handed.
_BUILD_TARGET_RECORDER = (
    f'printf "%s|%s|%s\\n" "${{GOOS-{NOT_SET}}}" "${{GOARCH-{NOT_SET}}}" '
    f'"${{CGO_ENABLED-{NOT_SET}}}" >> "$fake/build-target"\n'
    'cp "$fake/helper" "$3"; chmod +x "$3"; exit 0\n'
)


@needs_posix
def test_the_helper_is_built_for_the_host_whatever_goos_the_analysis_reads(
    tmp_path: Path, fake_go: FakeGo, monkeypatch: pytest.MonkeyPatch
) -> None:
    # GOOS=windows on Linux picks the build go/types reads; built under it,
    # the helper was a Windows binary this host cannot run (#3360 review).
    monkeypatch.setenv("GOOS", "windows")
    monkeypatch.setenv("GOARCH", "arm64")
    fake_go.set(build=_BUILD_TARGET_RECORDER, helper="echo '{}'")
    (tmp_path / "repo").mkdir()
    (tmp_path / "repo" / "go.mod").write_text("module example.com/x\n\ngo 1.22\n")

    engine_go_run(tmp_path / "repo", cgr_home=tmp_path / "home")

    assert records(fake_go.folder / "build-target") == [f"{NOT_SET}|{NOT_SET}|0"]
