"""A Rust match-arm binding takes the variant's declared payload type.

`Strategy::Literal(s)` binds `s: LiteralStrategy`, the type the enum
declares for the variant. The binding was typed by the variant's NAME, which
is only right for the newtype idiom (`Command::Get(Get)`); for an
enum-of-strategies every arm was untyped, and `ref s` / `ref mut s` / `&s`
bound nothing at all, so `s.hit()` fell to a name-only match on whichever
`hit` sorted first (issue #2923: 22 globset strategy methods in ripgrep
reported dead). The fixtures pass `cargo check`.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from evals.cgr_graph import _StatefulIngestor

_CARGO = '[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n'


_STRATEGIES = """\
pub struct LiteralStrategy;
impl LiteralStrategy { pub fn hit(&self) -> bool { true } }
pub struct PrefixStrategy;
impl PrefixStrategy { pub fn hit(&self) -> bool { false } }
pub struct Exact;
impl Exact { pub fn hit(&self) -> bool { true } }
"""


def _index(
    temp_repo: Path,
    mock_ingestor: MagicMock,
    name: str,
    lib_rs: str,
    modules: dict[str, str] | None = None,
    dependencies: str = "",
) -> str:
    project = temp_repo / name
    (project / "src").mkdir(parents=True)
    (project / "Cargo.toml").write_text(
        _CARGO.format(name=name) + dependencies, encoding="utf-8"
    )
    (project / "src" / "lib.rs").write_text(_STRATEGIES + lib_rs, encoding="utf-8")
    for module, source in (modules or {}).items():
        path = project / "src" / f"{module}.rs"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    return f"{name}.src.lib"


def _hit_edges(mock_ingestor: MagicMock, caller: str) -> dict[int, tuple[str, str]]:
    # {call line: (callee, resolution)} for the caller's `.hit()` calls.
    edges: dict[int, tuple[str, str]] = {}
    for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS.value):
        src, dst = str(call.args[0][2]), str(call.args[2][2])
        if src != caller or not dst.endswith(".hit"):
            continue
        props = call.kwargs.get("properties") or (
            call.args[3] if len(call.args) > 3 else {}
        )
        props = props or {}
        line = props.get(cs.KEY_LINE)
        assert isinstance(line, int), props
        edges[line] = (dst, str(props.get(cs.KEY_RESOLUTION)))
    return edges


def _line_of(source: str, needle: str) -> int:
    return (_STRATEGIES + source).splitlines().index(needle) + 1


_EXACT = cs.EdgeResolution.EXACT


def test_ref_bindings_take_each_variants_payload_type(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The issue's reproduction.
    source = """\
enum Strategy {
    Literal(LiteralStrategy),
    Prefix(PrefixStrategy),
}

impl Strategy {
    fn check(&self) -> bool {
        match *self {
            Strategy::Literal(ref s) => s.hit(),
            Strategy::Prefix(ref s) => s.hit(),
        }
    }
}
"""
    base = _index(temp_repo, mock_ingestor, "rs_match_ref", source)
    edges = _hit_edges(mock_ingestor, f"{base}.Strategy.check")
    assert edges == {
        _line_of(source, "            Strategy::Literal(ref s) => s.hit(),"): (
            f"{base}.LiteralStrategy.hit",
            _EXACT,
        ),
        _line_of(source, "            Strategy::Prefix(ref s) => s.hit(),"): (
            f"{base}.PrefixStrategy.hit",
            _EXACT,
        ),
    }, edges


def test_glob_imported_variant_resolves_through_its_enum(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """\
pub enum Strategy {
    Literal(LiteralStrategy),
    Prefix(PrefixStrategy),
}

use self::Strategy::*;

fn bare(strategy: &Strategy) -> bool {
    match strategy {
        Literal(s) => s.hit(),
        Prefix(p) => p.hit(),
    }
}
"""
    base = _index(temp_repo, mock_ingestor, "rs_match_glob", source)
    edges = _hit_edges(mock_ingestor, f"{base}.bare")
    assert sorted(edges.values()) == [
        (f"{base}.LiteralStrategy.hit", _EXACT),
        (f"{base}.PrefixStrategy.hit", _EXACT),
    ], edges


def test_newtype_variant_still_binds_its_payload(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Negative: the newtype idiom (variant named after its payload) kept
    # working on main by coincidence and must keep working on purpose.
    source = """\
enum Command {
    Exact(Exact),
}

fn run(cmd: Command) -> bool {
    match cmd {
        Command::Exact(e) => e.hit(),
    }
}
"""
    base = _index(temp_repo, mock_ingestor, "rs_match_newtype", source)
    edges = _hit_edges(mock_ingestor, f"{base}.run")
    assert list(edges.values()) == [(f"{base}.Exact.hit", _EXACT)], edges


_OWN_LITERAL = """\
pub struct LiteralStrategy;
impl LiteralStrategy { pub fn hit(&self) -> bool { true } }
"""


def test_imported_enum_payload_is_read_in_the_enums_module(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # PR #3014 review: a bare payload name means the type the enum's own
    # module has under it, not the caller's LiteralStrategy.
    source = """\
pub mod strategies;
use crate::strategies::Strategy;

fn run(strategy: Strategy) -> bool {
    match strategy {
        Strategy::Literal(s) => s.hit(),
    }
}
"""
    strategies = (
        _OWN_LITERAL + "pub enum Strategy {\n    Literal(LiteralStrategy),\n}\n"
    )
    base = _index(
        temp_repo,
        mock_ingestor,
        "rs_match_imported",
        source,
        {"strategies": strategies},
    )
    package = base.removesuffix(".lib")
    edges = _hit_edges(mock_ingestor, f"{base}.run")
    assert list(edges.values()) == [
        (f"{package}.strategies.LiteralStrategy.hit", _EXACT)
    ], edges


def _strategy_module(strat: str) -> str:
    return (
        f"pub struct {strat};\n"
        f"impl {strat} {{ pub fn hit(&self) -> bool {{ true }} }}\n"
        f"pub enum Strategy {{\n    Literal({strat}),\n}}\n"
    )


def test_a_used_reexport_of_the_enum_is_followed(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # PR #3014 review: a function's `use crate::facade::Strategy` names a
    # re-export, followed to the enum `inner` declares.
    source = """\
pub mod facade;
pub mod inner;

fn run(strategy: facade::Strategy) -> bool {
    use crate::facade::Strategy;
    match strategy {
        Strategy::Literal(s) => s.hit(),
    }
}
"""
    modules = {
        "inner": _strategy_module("IStrat"),
        "facade": "pub use crate::inner::Strategy;\n",
    }
    base = _index(temp_repo, mock_ingestor, "rs_match_reexport", source, modules)
    package = base.removesuffix(".lib")
    edges = _hit_edges(mock_ingestor, f"{base}.run")
    assert list(edges.values()) == [(f"{package}.inner.IStrat.hit", _EXACT)], edges


_INCREMENTAL = {
    "Cargo.toml": _CARGO.format(name="rs_match_incremental"),
    "src/lib.rs": "pub mod strategies;\npub mod run;\n",
    "src/strategies.rs": _STRATEGIES
    + "pub enum Strategy {\n    Literal(LiteralStrategy),\n"
    + "    Prefix(PrefixStrategy),\n}\n",
    "src/run.rs": """\
use crate::strategies::Strategy;

pub fn check(strategy: Strategy) -> bool {
    match strategy {
        Strategy::Literal(s) => s.hit(),
        Strategy::Prefix(s) => s.hit(),
    }
}
""",
}


def _check_calls(store: _StatefulIngestor) -> dict[tuple[str, str, int], str]:
    calls: dict[tuple[str, str, int], str] = {}
    for edge in store.edges:
        if edge[2] != cs.RelationshipType.CALLS.value or not str(edge[1]).endswith(
            ".run.check"
        ):
            continue
        props = store.props_for(edge)
        line = props.get(cs.KEY_LINE)
        assert isinstance(line, int), props
        calls[(str(edge[1]), str(edge[4]), line)] = str(props.get(cs.KEY_RESOLUTION))
    return calls


def test_editing_only_the_caller_keeps_the_payload_types(tmp_path: Path) -> None:
    # PR #3014 review: only parsing filled the payload map, so a sync that
    # re-parses the caller but not the enum's unchanged file typed each arm
    # by its variant name, losing the calls a full build binds.
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.RUST not in parsers:
        pytest.skip("rust parser not available")
    root = tmp_path / "rs_match_incremental"
    for rel, text in _INCREMENTAL.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    store = _StatefulIngestor()

    def sync(force: bool) -> dict[tuple[str, str, int], str]:
        GraphUpdater(
            ingestor=store, repo_path=root, parsers=parsers, queries=queries
        ).run(force=force)
        return _check_calls(store)

    fresh = sync(force=True)
    assert sorted(callee.rsplit(".", 2)[-2] for _, callee, _ in fresh) == [
        "LiteralStrategy",
        "PrefixStrategy",
    ], fresh
    assert set(fresh.values()) == {_EXACT}, fresh

    run_rs = root / "src" / "run.rs"
    run_rs.write_text(run_rs.read_text() + "// unrelated edit\n", encoding="utf-8")

    assert sync(force=False) == fresh


@pytest.mark.parametrize("variant", ["Literal", "*"])
def test_bare_variant_uses_innermost_block_then_file(
    temp_repo: Path, mock_ingestor: MagicMock, variant: str
) -> None:
    source = """\
pub mod left;
pub mod right;
use crate::left::Strategy::Literal;

pub fn run(a: right::Strategy, b: left::Strategy) -> bool {
    let first = {
        use crate::right::Strategy::VARIANT;
        match a { Literal(s) => s.hit() }
    };
    first && match b { Literal(s) => s.hit() }
}
""".replace("VARIANT", variant)
    modules = {"left": _strategy_module("Left"), "right": _strategy_module("Right")}
    base = _index(temp_repo, mock_ingestor, "rs_block_variant", source, modules)
    package = base.removesuffix(".lib")
    assert _hit_edges(mock_ingestor, f"{base}.run") == {
        _line_of(source, "        match a { Literal(s) => s.hit() }"): (
            f"{package}.right.Right.hit",
            _EXACT,
        ),
        _line_of(source, "    first && match b { Literal(s) => s.hit() }"): (
            f"{package}.left.Left.hit",
            _EXACT,
        ),
    }


@pytest.mark.parametrize("variant", ["Literal", "*"])
def test_bare_variant_uses_inline_modules_own_import(
    temp_repo: Path, mock_ingestor: MagicMock, variant: str
) -> None:
    source = """\
pub mod left;
pub mod right;
use crate::left::Strategy::Literal;

pub mod inner {
    use crate::right::Strategy::VARIANT;
    pub fn run(a: crate::right::Strategy) -> bool {
        match a { Literal(s) => s.hit() }
    }
}

pub fn outer(b: left::Strategy) -> bool {
    match b { Literal(s) => s.hit() }
}
""".replace("VARIANT", variant)
    modules = {"left": _strategy_module("Left"), "right": _strategy_module("Right")}
    base = _index(temp_repo, mock_ingestor, "rs_module_variant", source, modules)
    package = base.removesuffix(".lib")
    assert list(_hit_edges(mock_ingestor, f"{base}.inner.run").values()) == [
        (f"{package}.right.Right.hit", _EXACT)
    ]
    assert list(_hit_edges(mock_ingestor, f"{base}.outer").values()) == [
        (f"{package}.left.Left.hit", _EXACT)
    ]


def test_file_variant_import_does_not_cross_mod_boundary(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """\
pub mod left;
use crate::left::Strategy::Literal;

pub mod inner {
    pub struct Literal(pub crate::Exact);
    pub fn run(a: Literal) -> bool {
        match a { Literal(s) => s.hit() }
    }
}
"""
    base = _index(
        temp_repo,
        mock_ingestor,
        "rs_no_leak",
        source,
        {"left": _strategy_module("Left")},
    )
    edges = _hit_edges(mock_ingestor, f"{base}.inner.run")
    assert (f"{base.removesuffix('.lib')}.left.Left.hit", _EXACT) not in edges.values()


def test_parent_inline_mod_variant_import_does_not_cross_nested_mod_boundary(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Codex P2 / Greptile P1, PR #4048: a `use` inside `mod outer` must not
    # leak into nested `mod inner`, whose own tuple struct `Literal` is matched.
    source = """\
pub mod left;

pub mod outer {
    use crate::left::Strategy::Literal;

    pub mod inner {
        pub struct Literal(pub crate::Exact);
        pub fn run(a: Literal) -> bool {
            match a { Literal(s) => s.hit() }
        }
    }

    pub fn run_outer(b: crate::left::Strategy) -> bool {
        match b { Literal(s) => s.hit() }
    }
}
"""
    base = _index(
        temp_repo,
        mock_ingestor,
        "rs_nested_no_leak",
        source,
        {"left": _strategy_module("Left")},
    )
    package = base.removesuffix(".lib")
    inner_edges = _hit_edges(mock_ingestor, f"{base}.outer.inner.run")
    assert (f"{package}.left.Left.hit", _EXACT) not in inner_edges.values()
    outer_edges = _hit_edges(mock_ingestor, f"{base}.outer.run_outer")
    assert list(outer_edges.values()) == [(f"{package}.left.Left.hit", _EXACT)]
