# Go go/types frontend consumer (issue #1179, PR2): the resolver wiring that
# turns the producer's facts into graph edges -- exact first-party call binding
# (embedded promotion, scope shadowing) and external-site suppression. The
# synthetic-facts tests drive run_updater with a monkeypatched runner and need
# no go toolchain; the end-to-end test runs the real bundled tool and skips
# when `go` is absent. The join is location-keyed and degrades to the Go
# heuristics on any key miss, so the frontend-off graph is unchanged.
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.parsers.frontends.protocol import ImplementsPair
from codebase_rag.parsers.go_frontend import GoCallSite, GoImplements, GoSemanticFacts
from codebase_rag.tests.conftest import get_relationships, run_updater

# The tests that run the real go/types helper share its build, and the
# fingerprint's tool and grammar versions are read once (conftest).
pytestmark = pytest.mark.usefixtures(
    "one_go_helper_per_session", "fingerprint_inputs_once_per_session"
)

SKIP = "go"


def _byte_loc(source: str, needle: str) -> tuple[int, int]:
    # (1-based line, 0-based BYTE column) of the first occurrence of `needle`.
    for line_no, line in enumerate(source.splitlines(), 1):
        idx = line.find(needle)
        if idx >= 0:
            return line_no, len(line[:idx].encode("utf-8"))
    raise AssertionError(needle)


def _pairs(mock_ingestor: MagicMock, rel_type: str) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2]) for c in get_relationships(mock_ingestor, rel_type)
    }


def _has(pairs: set[tuple[str, str]], caller_suffix: str, callee_suffix: str) -> bool:
    return any(
        ca.endswith(caller_suffix) and ce.endswith(callee_suffix) for ca, ce in pairs
    )


def _gotypes(monkeypatch: pytest.MonkeyPatch, facts: GoSemanticFacts) -> None:
    # The Go frontend runs behind the LanguageFrontend registry, so patch the
    # toolchain gate and the runner where the ADAPTER binds them.
    from codebase_rag.parsers.frontends import go as go_fe

    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    monkeypatch.setattr(go_fe, "go_frontend_available", lambda: True)
    monkeypatch.setattr(go_fe, "run_go_frontend", lambda repo_path, ignored_dirs: facts)
    # The same answer from the engine's driver, which Go on Rust reads.
    monkeypatch.setattr(go_fe, "engine_go_facts", lambda repo_path, ignored_dirs: facts)


_AMBIGUOUS_SRC = """package sample

type A struct{}

func (a A) Handle() string { return "a" }

type B struct{}

func (b B) Handle() string { return "b" }

type Handler interface{ Handle() string }

func Run(h Handler) {
\t_ = h.Handle()
}
"""


def test_call_fact_overrides_heuristic_to_exact_implementation(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Synthetic call fact overrides heuristic to B.Handle; external-site fact
    # suppresses name-trie fallback onto Helper.Close while Ping() resolves.
    root = temp_repo / "goexact"
    root.mkdir()
    (root / "go.mod").write_text("module example.com/exact\n\ngo 1.23\n")
    (root / "sample.go").write_text(_AMBIGUOUS_SRC, encoding="utf-8")

    hcall_line, _ = _byte_loc(_AMBIGUOUS_SRC, "h.Handle()")
    hcall_text = _AMBIGUOUS_SRC.splitlines()[hcall_line - 1]
    hcall_col = len(hcall_text[: hcall_text.index("Handle")].encode("utf-8"))
    target_line, target_col = _byte_loc(_AMBIGUOUS_SRC, 'Handle() string { return "b"')
    _gotypes(
        monkeypatch,
        GoSemanticFacts(
            call_sites={
                ("sample.go", hcall_line, hcall_col, "Handle"): GoCallSite(
                    "Handle", "sample.go", target_line, target_col
                )
            },
            external_sites=set(),
            implements=[],
        ),
    )
    ingestor = MagicMock()
    run_updater(root, ingestor, skip_if_missing=SKIP)
    calls = _pairs(ingestor, "CALLS")
    assert _has(calls, "Run", "B.Handle"), calls
    assert not _has(calls, "Run", "A.Handle"), calls

    ext_root = temp_repo / "goexternal"
    ext_root.mkdir()
    (ext_root / "go.mod").write_text("module example.com/external\n\ngo 1.23\n")
    (ext_root / "sample.go").write_text(_EXTERNAL_SRC, encoding="utf-8")
    close_line, _ = _byte_loc(_EXTERNAL_SRC, "c.Close()")
    close_text = _EXTERNAL_SRC.splitlines()[close_line - 1]
    close_col = len(close_text[: close_text.index("Close")].encode("utf-8"))
    _gotypes(
        monkeypatch,
        GoSemanticFacts(
            call_sites={},
            external_sites={("sample.go", close_line, close_col, "Close")},
            implements=[],
        ),
    )
    ext_ingestor = MagicMock()
    run_updater(ext_root, ext_ingestor, skip_if_missing=SKIP)
    ext_calls = _pairs(ext_ingestor, "CALLS")
    assert not _has(ext_calls, "Run", "Helper.Close"), ext_calls
    assert _has(ext_calls, "Run", "Ping"), ext_calls


_EXTERNAL_SRC = """package sample

type Helper struct{}

func (h Helper) Close() {}

func Ping() {}

func Run(c interface{ Close() }) {
\tPing()
\tc.Close()
}
"""


def test_frontend_off_clears_stale_go_facts(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Turning frontend off clears stale Go facts; AUTO without toolchain yields
    # identical CALLS edges to frontend off.
    from codebase_rag.parser_loader import load_parsers
    from codebase_rag.parsers.frontends import go as go_fe
    from codebase_rag.parsers.frontends.protocol import ResolvedCallSite

    parsers, queries = load_parsers()
    updater = gu.GraphUpdater(
        ingestor=MagicMock(), repo_path=temp_repo, parsers=parsers, queries=queries
    )
    dp = updater.factory.definition_processor
    dp.go_call_sites[("stale.go", 1, 0, "Old")] = ResolvedCallSite(
        "Old", "stale.go", 2, 0
    )
    dp.go_external_sites.add(("stale.go", 3, 0, "Ext"))
    dp.go_implements.append(ImplementsPair("stale.go", 4, 0, "stale.go", 5, 0))
    dp.go_analysed_roots.add(".")
    dp.go_checked_files.add("stale.go")
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    updater._run_go_frontend()
    assert dp.go_call_sites == {}
    assert dp.go_external_sites == set()
    assert dp.go_implements == []
    assert dp.go_analysed_roots == set()
    assert dp.go_checked_files == set()

    auto_root = temp_repo / "goinvariant_auto"
    off_root = temp_repo / "goinvariant_off"
    for r in (auto_root, off_root):
        r.mkdir()
        (r / "go.mod").write_text("module example.com/inv\n\ngo 1.23\n")
        (r / "sample.go").write_text(_AMBIGUOUS_SRC, encoding="utf-8")
    monkeypatch.setattr(go_fe, "go_frontend_available", lambda: False)
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.AUTO)
    ingestor_auto = MagicMock()
    run_updater(auto_root, ingestor_auto, skip_if_missing=SKIP)

    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    ingestor_off = MagicMock()
    run_updater(off_root, ingestor_off, skip_if_missing=SKIP)

    def _local(pairs: set[tuple[str, str]]) -> set[tuple[str, str]]:
        return {(a.split(".", 1)[-1], b.split(".", 1)[-1]) for a, b in pairs}

    assert _local(_pairs(ingestor_auto, "CALLS")) == _local(
        _pairs(ingestor_off, "CALLS")
    )


_E2E_SRC = """package sample

import "fmt"

type Base struct{}

func (b Base) Do() string { return "base" }

type Outer struct {
\tBase
}

func Run() {
\to := Outer{}
\t_ = o.Do()
\tfmt.Println("x")
}
"""


_IMPLEMENTS_SRC = """package sample

type Speaker interface{ Speak() string }

type Dog struct{}

func (d Dog) Speak() string { return "woof" }

func Run(s Speaker) {
\t_ = s.Speak()
}
"""


def _impl_facts(implements: list[GoImplements]) -> GoSemanticFacts:
    return GoSemanticFacts(
        call_sites={},
        external_sites=set(),
        implements=implements,
        analysed_modules=(".",),
        checked_files=frozenset({"sample.go"}),
        compared_types=frozenset(
            ("sample.go", *_byte_loc(_IMPLEMENTS_SRC, name))
            for name in ("Speaker interface", "Dog struct")
        ),
    )


def test_implements_fact_emits_edge_to_the_pass2_type_nodes(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Matching implements position emits IMPLEMENTS + sole-impl dispatch; a
    # position miss drops the edge instead of emitting a dangling edge.
    root = temp_repo / "goimpl"
    root.mkdir()
    (root / "go.mod").write_text("module example.com/impl\n\ngo 1.23\n")
    (root / "sample.go").write_text(_IMPLEMENTS_SRC, encoding="utf-8")

    dog_line, dog_col = _byte_loc(_IMPLEMENTS_SRC, "Dog struct")
    spk_line, spk_col = _byte_loc(_IMPLEMENTS_SRC, "Speaker interface")
    _gotypes(
        monkeypatch,
        _impl_facts(
            [
                GoImplements(
                    "sample.go", dog_line, dog_col, "sample.go", spk_line, spk_col
                )
            ]
        ),
    )
    ingestor = MagicMock()
    run_updater(root, ingestor, skip_if_missing=SKIP)
    assert _has(_pairs(ingestor, "IMPLEMENTS"), "Dog", "Speaker"), _pairs(
        ingestor, "IMPLEMENTS"
    )
    assert _has(_pairs(ingestor, "CALLS"), "Run", "Dog.Speak"), _pairs(
        ingestor, "CALLS"
    )

    miss_root = temp_repo / "goimplmiss"
    miss_root.mkdir()
    (miss_root / "go.mod").write_text("module example.com/miss\n\ngo 1.23\n")
    (miss_root / "sample.go").write_text(_IMPLEMENTS_SRC, encoding="utf-8")
    _gotypes(
        monkeypatch,
        _impl_facts(
            [GoImplements("sample.go", 999, 0, "sample.go", spk_line, spk_col)]
        ),
    )
    miss_ingestor = MagicMock()
    run_updater(miss_root, miss_ingestor, skip_if_missing=SKIP)
    assert not _has(_pairs(miss_ingestor, "IMPLEMENTS"), "Dog", "Speaker")


def test_gotypes_end_to_end_binds_promoted_call_through_real_facts(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # End-to-end with real go/types facts: promoted embedded call + implements.
    from codebase_rag.parsers.go_frontend import (
        go_frontend_available,
        run_go_frontend,
    )

    go = shutil.which("go")
    if go is None or not go_frontend_available():
        pytest.skip("go toolchain not available")
    root = temp_repo / "goe2e"
    root.mkdir()
    (root / "go.mod").write_text("module example.com/e2e\n\ngo 1.23\n")
    (root / "sample.go").write_text(_E2E_SRC, encoding="utf-8")

    facts = run_go_frontend(root)
    if not facts.call_sites:
        pytest.skip("gotypes frontend could not build in this environment")

    do_key = next(k for k in facts.call_sites if k[3] == "Do")
    do_target = facts.call_sites[do_key]
    name_line, name_col = _byte_loc(_E2E_SRC, "Do() string")
    assert (do_target.target_line, do_target.target_col) == (name_line, name_col)

    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    ingestor = MagicMock()
    run_updater(root, ingestor, skip_if_missing=SKIP)
    calls = _pairs(ingestor, "CALLS")
    assert _has(calls, "Run", "Base.Do"), calls
    assert not any(ce.endswith("Println") for _, ce in calls), calls

    impl_root = temp_repo / "goimple2e"
    impl_root.mkdir()
    (impl_root / "go.mod").write_text("module example.com/imple2e\n\ngo 1.23\n")
    (impl_root / "sample.go").write_text(_IMPLEMENTS_SRC, encoding="utf-8")
    impl_ingestor = MagicMock()
    run_updater(impl_root, impl_ingestor, skip_if_missing=SKIP)
    assert _has(_pairs(impl_ingestor, "IMPLEMENTS"), "Dog", "Speaker"), _pairs(
        impl_ingestor, "IMPLEMENTS"
    )
