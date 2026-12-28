"""Rust compiler facts and per-workspace fallback (#1182)."""

import json
import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.parsers.frontends import FRONTENDS, LanguageFrontend
from codebase_rag.parsers.rust_frontend import frontend as rust
from codebase_rag.parsers.rust_frontend.syntax import rust_facts
from codebase_rag.tests.conftest import get_nodes, get_relationships, run_updater
from codec import scip_pb2 as pb

_TOOL = FRONTENDS[cs.SupportedLanguage.RUST]
_MANIFEST = '[package]\nname="engine"\nversion="0.1.0"\nedition="2021"\n'
_LIB = "src/lib.rs"
_GENERATOR = """macro_rules! make { ($name:ident) => { pub fn $name() {} } }
make!(generated);
pub mod decoy { pub fn generated() {} pub fn len() {} }
fn run() { generated(); let _ = String::new().len(); let _ = generated; }
"""


def _repo(path: Path, lib: str = _GENERATOR) -> Path:
    (path / "src").mkdir(parents=True)
    (path / "Cargo.toml").write_text(_MANIFEST)
    (path / _LIB).write_bytes(lib.encode())
    return path


def _pairs(graph: MagicMock, rel: str) -> set[tuple[str, str]]:
    return {(c.args[0][2], c.args[2][2]) for c in get_relationships(graph, rel)}


def _graph(root: Path) -> MagicMock:
    graph = MagicMock()
    run_updater(root, graph, skip_if_missing="rust")
    return graph


def _output() -> bytes:
    index = pb.Index()
    doc = index.documents.add(relative_path=_LIB, position_encoding=pb.UTF8)
    sym = "rust-analyzer cargo engine 0.1.0 generated()."
    info = doc.symbols.add(
        symbol=sym, display_name="generated", kind=pb.SymbolInformation.Function
    )
    info.signature_documentation.text = "pub fn generated()"
    doc.occurrences.add(
        symbol=sym,
        symbol_roles=pb.Definition,
        range=[1, 6, 15],
        enclosing_range=[1, 0, 16],
    )
    line = _GENERATOR.splitlines()[-1]
    for col in (line.index("generated"), line.rindex("generated")):
        doc.occurrences.add(symbol=sym, range=[3, col, col + 9])
    col = line.index("len")
    doc.occurrences.add(
        symbol="rust-analyzer cargo alloc 1.0.0 len().", range=[3, col, col + 3]
    )
    return index.SerializeToString()


def test_default_disabled_and_broken_rustup_shim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _repo(tmp_path / "proj")
    assert isinstance(_TOOL, LanguageFrontend)
    assert _TOOL.applies(root)
    monkeypatch.setattr(settings, "RUST_FRONTEND", cs.RustFrontend.TREESITTER)
    monkeypatch.setattr(rust, "program_on_path", lambda name: name)
    run = MagicMock(side_effect=subprocess.CalledProcessError(1, "rust-analyzer"))
    monkeypatch.setattr(rust.subprocess, "run", run)
    assert _TOOL.run(root, []).is_empty()
    assert rust.rust_fingerprint(root) == ["RUST_FRONTEND=treesitter"]
    run.assert_not_called()
    monkeypatch.setattr(settings, "RUST_FRONTEND", cs.RustFrontend.AUTO)
    assert not _TOOL.available()
    assert rust.resolve_rust_frontend() == cs.RustFrontend.TREESITTER
    assert _TOOL.run(root, []).is_empty()
    assert run.call_args.args[0] == ["rust-analyzer", "--version"]
    monkeypatch.setattr(settings, "RUST_FRONTEND", cs.RustFrontend.SCIP)
    run.side_effect = subprocess.TimeoutExpired("cargo", 8)
    assert _TOOL.run(root, []).is_empty()
    assert rust.rust_fingerprint(root) == ["RUST_FRONTEND=treesitter"]


def test_cache_key_and_corrupt_index_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _repo(tmp_path / "proj")
    cache = tmp_path / "storage"
    monkeypatch.setattr(settings, "CGR_HOME", cache)
    monkeypatch.setattr(settings, "RUST_FRONTEND", cs.RustFrontend.AUTO)
    monkeypatch.setattr(
        rust, "_versions", lambda root=None: ("rust-analyzer 1", "cargo 1")
    )
    assert rust.resolve_rust_frontend() == cs.RustFrontend.SCIP
    start = rust.rust_fingerprint(root)
    selected = {_LIB: _GENERATOR.encode()}

    def scip(
        args: list[str],
        *,
        cwd: Path,
        timeout: int,
        check: bool,
        env: dict[str, str],
        capture_output: bool,
    ) -> None:
        assert cwd == root
        assert args[:3] == ["rust-analyzer", "scip", "."]
        assert Path(env["CARGO_TARGET_DIR"]).is_relative_to(cache)
        assert args[-2] == "--output"
        Path(args[-1]).write_bytes(_output())

    monkeypatch.setattr(rust, "program_on_path", lambda name: name)
    run = MagicMock(side_effect=scip)
    monkeypatch.setattr(rust.subprocess, "run", run)

    def read() -> None:
        facts = rust._workspace_facts(root, root, selected)
        assert facts.checked_files == {_LIB}
        assert (
            len(facts.invisible_constructs)
            == len(facts.resolved_call_sites)
            == len(facts.external_sites)
            == 1
        )

    read()
    read()
    assert run.call_count == 1
    next(cache.rglob("*.scip")).write_bytes(b"\xff")
    read()
    assert run.call_count == 2
    selected[_LIB] += b"\n"
    read()
    assert run.call_count == 3
    (root / "Cargo.lock").write_text("version = 4")
    assert rust.rust_fingerprint(root) != start
    read()
    assert run.call_count == 4
    assert len(list(cache.rglob("*.scip"))) == 1
    monkeypatch.setattr(
        rust, "_versions", lambda root=None: ("rust-analyzer 2", "cargo 1")
    )
    read()
    assert run.call_count == 5
    assert not list(root.rglob("*.scip"))


def test_workspaces_isolate_timeouts_and_parse_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    a, b, c, d = (_repo(root / name) for name in ("a", "b", "c", "d"))
    monkeypatch.setattr(settings, "RUST_FRONTEND", cs.RustFrontend.SCIP)
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "storage")
    monkeypatch.setattr(
        rust, "_versions", lambda root=None: ("rust-analyzer 1", "cargo 1")
    )

    def metadata(path: Path) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            ["cargo"],
            0,
            json.dumps(
                {
                    "workspace_root": str(path),
                    "packages": [{"manifest_path": str(path / "Cargo.toml")}],
                }
            ).encode(),
        )

    def good(
        args: list[str],
        *,
        cwd: Path,
        timeout: int,
        check: bool,
        env: dict[str, str],
        capture_output: bool,
    ) -> None:
        if cwd == a:
            raise subprocess.TimeoutExpired(args, 1)
        Path(args[-1]).write_bytes(_output() if cwd == b else b"\xff")

    with monkeypatch.context() as patch:
        # Metadata for the excluded crate d must never run.
        patch.setattr(
            rust,
            "_metadata",
            lambda path: rust._Metadata.model_validate_json(
                metadata(path.parent).stdout
            ),
        )
        patch.setattr(rust, "program_on_path", lambda name: name)
        patch.setattr(rust.subprocess, "run", good)
        facts = _TOOL.run(
            root,
            [a / _LIB, b / _LIB, c / _LIB, d / "Cargo.toml", tmp_path / "ignored.rs"],
        )
    assert facts.checked_files == {"b/src/lib.rs"}
    assert facts.analysed_roots == ("b",)
    assert facts.degraded_roots == ("a", "c")
    assert {site[0] for site in facts.resolved_call_sites} == {"b/src/lib.rs"}


def test_cargo_metadata_coalesces_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    a, b = (_repo(root / name) for name in ("a", "b"))
    data = json.dumps(
        {
            "workspace_root": str(root),
            "packages": [
                {"manifest_path": str(path / "Cargo.toml")} for path in (a, b)
            ],
        }
    ).encode()
    monkeypatch.setattr(rust, "program_on_path", lambda name: name)
    run = MagicMock(return_value=subprocess.CompletedProcess(["cargo"], 0, data))
    monkeypatch.setattr(rust.subprocess, "run", run)
    assert rust._workspaces(
        root, {"a/src/lib.rs": b"", "b/src/lib.rs": b""}, set()
    ) == {root}
    run.assert_called_once()
    assert "--no-deps" in run.call_args.args[0]
    assert "--offline" in run.call_args.args[0]


def test_generated_node_exact_call_and_external_veto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _repo(tmp_path / "proj")
    facts = rust_facts(_output(), {_LIB: _GENERATOR.encode()})
    assert len(facts.resolved_call_sites) == 1
    assert len(facts.external_sites) == 1
    assert facts.invisible_constructs[0].exported
    monkeypatch.setattr(settings, "RUST_FRONTEND", cs.RustFrontend.SCIP)
    monkeypatch.setattr(_TOOL, "run", MagicMock(return_value=facts))
    graph = _graph(root)
    calls = _pairs(graph, "CALLS")
    assert ("proj.src.lib.run", "proj.src.lib.generated") in calls
    assert not any(".decoy." in target for _, target in calls)
    assert ("proj.src.lib", "proj.src.lib.generated") in _pairs(graph, "DEFINES")
    generated = [
        c.args[1] for c in get_nodes(graph, "Function") if c.args[1].get("generated")
    ]
    assert len(generated) == 1
    assert (
        generated[0]["generator"],
        generated[0]["start_line"],
        generated[0]["start_col"],
    ) == ("make!", 2, 0)


def test_macro_declaration_is_not_a_call(tmp_path: Path) -> None:
    root = _repo(
        tmp_path / "proj",
        """pub fn f() {}
macro_rules! fixed { () => { fn /* name */ f() {} } }
""",
    )
    assert not any(target.endswith(".f") for _, target in _pairs(_graph(root), "CALLS"))


_MACROS = """pub struct Buffer;
impl Buffer {
    pub fn contains(&self, _x: u8) -> bool { true }
    pub fn grow<T>(&self) -> bool { true }
}
pub mod decoy { pub fn contains() {} pub fn len() {} pub fn grow() {} }
fn run(all: &[Buffer]) {
    let s = std::env::args().next().unwrap();
    let b = all.iter().next().unwrap();
    assert!(b.contains(1));
    assert!(s.contains("x"), "{}", s.len());
    assert!(b.grow::<u8>());
    assert!(matches!(Some(1), Some(_)));
    assert!(s.is_empty());
}
"""


def _macro_index(source: str) -> bytes:
    # What rust-analyzer 1.97.1 writes for `_MACROS`: a token inside a macro
    # call has the occurrence of the expression it expands to.
    index = pb.Index()
    doc = index.documents.add(relative_path=_LIB, position_encoding=pb.UTF8)
    local = "rust-analyzer cargo engine 0.1.0 impl#[Buffer]"
    lines = source.splitlines()

    def add(symbol: str, row: int, text: str, roles: int = 0) -> None:
        col = lines[row].index(text)
        doc.occurrences.add(
            symbol=symbol, symbol_roles=roles, range=[row, col, col + len(text)]
        )

    for name, row in (("contains", 2), ("grow", 3)):
        symbol = f"{local}{name}()."
        doc.symbols.add(
            symbol=symbol, display_name=name, kind=pb.SymbolInformation.Method
        )
        add(symbol, row, name, pb.Definition)
    add(f"{local}contains().", 9, "contains")
    std = "rust-analyzer cargo core 1.0.0 str/impl#[str]"
    add(f"{std}contains().", 10, "contains")
    add(f"{std}len().", 10, "len")
    add(f"{local}grow().", 11, "grow")
    add("rust-analyzer cargo core 1.0.0 option/Option#Some#", 12, "Some")
    return index.SerializeToString()


def _resolutions(graph: MagicMock, caller: str) -> set[tuple[str, str]]:
    return {
        (c.args[2][2], c.kwargs.get("properties", c.args[-1])["resolution"])
        for c in get_relationships(graph, "CALLS")
        if c.args[0][2] == caller
    }


def test_calls_inside_macros_take_the_compiler_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _repo(tmp_path / "proj", _MACROS)
    facts = rust_facts(_macro_index(_MACROS), {_LIB: _MACROS.encode()})
    monkeypatch.setattr(settings, "RUST_FRONTEND", cs.RustFrontend.SCIP)
    monkeypatch.setattr(_TOOL, "run", MagicMock(return_value=facts))
    assert _resolutions(_graph(root), "proj.src.lib.run") == {
        ("proj.src.lib.Buffer.contains", cs.EdgeResolution.EXACT),
        ("proj.src.lib.Buffer.grow", cs.EdgeResolution.EXACT),
    }


def test_a_call_through_a_local_value_binds_no_same_named_function(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = """mod decoy { pub fn at(_x: u8) -> u8 { 1 } pub fn cb(_x: u8) -> u8 { 1 } }
fn run(cb: impl Fn(u8) -> u8) {
    let at = |x: u8| x;
    assert_eq!(at(1), cb(1));
    fn nested(x: u8) -> u8 { x }
    assert_eq!(nested(1), 1);
}
"""
    index = pb.Index()
    doc = index.documents.add(relative_path=_LIB, position_encoding=pb.UTF8)
    lines = source.splitlines()
    for number, (name, row) in enumerate((("cb", 1), ("at", 2), ("nested", 4))):
        for line, roles in ((row, pb.Definition), (5 if name == "nested" else 3, 0)):
            col = lines[line].index(name)
            doc.occurrences.add(
                symbol=f"local {number}",
                symbol_roles=roles,
                range=[line, col, col + len(name)],
            )
    root = _repo(tmp_path / "proj", source)
    facts = rust_facts(index.SerializeToString(), {_LIB: source.encode()})
    monkeypatch.setattr(settings, "RUST_FRONTEND", cs.RustFrontend.SCIP)
    monkeypatch.setattr(_TOOL, "run", MagicMock(return_value=facts))
    assert _resolutions(_graph(root), "proj.src.lib.run") == {
        ("proj.src.lib.nested", cs.EdgeResolution.EXACT)
    }


def test_macro_tokens_that_are_not_calls_stay_unbound() -> None:
    source = """macro_rules! fixed { () => { fn made() {} helper(); } }
#[cfg(feature(made))]
fn run() { assert!(made::<u8>::other()); assert!(made); assert!(fine()); }
"""
    facts = rust_facts(
        _named_index(source, "made", "helper", "fine"), {_LIB: source.encode()}
    )
    assert {key[3] for key in facts.external_sites} == {"fine"}


def _named_index(source: str, *names: str) -> bytes:
    index = pb.Index()
    doc = index.documents.add(relative_path=_LIB, position_encoding=pb.UTF8)
    doc.symbols.add(symbol="rust-analyzer cargo engine 0.1.0 run().")
    for row, line in enumerate(source.splitlines()):
        for name in names:
            start = line.find(name)
            while start >= 0:
                doc.occurrences.add(
                    symbol=f"rust-analyzer cargo other 1.0.0 {name}().",
                    range=[row, start, start + len(name)],
                )
                start = line.find(name, start + 1)
    return index.SerializeToString()


def _pinned_toolchain(monkeypatch: pytest.MonkeyPatch, *pinned: Path) -> None:
    # A rustup shim runs the toolchain of its working directory, so it works
    # where rust-toolchain.toml adds rust-analyzer and fails elsewhere.
    def probe(args: list[str], *, cwd: Path | None, **_: bool | int) -> MagicMock:
        if cwd not in pinned:
            raise subprocess.CalledProcessError(1, args)
        return MagicMock(stdout=f"{args[0]} 1.97.1\n".encode())

    monkeypatch.setattr(rust, "program_on_path", lambda name: name)
    monkeypatch.setattr(rust.subprocess, "run", MagicMock(side_effect=probe))


@pytest.mark.parametrize("folder", [".", "native"])
def test_toolchain_is_probed_where_the_repository_pins_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str
) -> None:
    root = tmp_path / "proj"
    crate = _repo(root / folder)
    (crate / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "1.97.1"\n')
    monkeypatch.setattr(settings, "RUST_FRONTEND", cs.RustFrontend.SCIP)
    _pinned_toolchain(monkeypatch, crate)
    monkeypatch.setattr(rust, "_workspaces", lambda *_: {crate})
    facts = rust_facts(_output(), {_LIB: _GENERATOR.encode()})
    read = MagicMock(return_value=facts)
    monkeypatch.setattr(rust, "_workspace_facts", read)
    assert rust.run_rust_frontend(root, []).checked_files == {_LIB}
    read.assert_called_once()
    assert rust.rust_fingerprint(root)[0] == "RUST_FRONTEND=scip"


def test_no_working_toolchain_anywhere_in_the_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _repo(tmp_path / "proj")
    (root / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "stable"\n')
    monkeypatch.setattr(settings, "RUST_FRONTEND", cs.RustFrontend.SCIP)
    _pinned_toolchain(monkeypatch, tmp_path)
    read = MagicMock()
    monkeypatch.setattr(rust, "_workspace_facts", read)
    assert rust.run_rust_frontend(root, []).is_empty()
    read.assert_not_called()
    assert rust.rust_fingerprint(root) == ["RUST_FRONTEND=treesitter"]


def test_the_checkout_never_supplies_its_own_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # PR #4276 review: every probe and run starts inside the checkout, where a
    # relative PATH entry would name the checkout's own folder.
    root = _repo(tmp_path / "proj")
    for name in ("rust-analyzer", "cargo", "rust-analyzer.bat", "cargo.bat"):
        (root / name).write_text("")
        (root / name).chmod(0o755)
    monkeypatch.chdir(root)
    monkeypatch.setenv("PATH", os.pathsep.join(("", ".")))
    monkeypatch.setattr(settings, "RUST_FRONTEND", cs.RustFrontend.SCIP)
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "storage")
    run = MagicMock()
    monkeypatch.setattr(rust.subprocess, "run", run)
    assert not _TOOL.available()
    assert rust.rust_fingerprint(root) == ["RUST_FRONTEND=treesitter"]
    manifest, sources = root / "Cargo.toml", {_LIB: _GENERATOR.encode()}
    with pytest.raises(FileNotFoundError):
        rust._metadata(manifest)
    monkeypatch.setattr(rust, "_versions", lambda root=None: ("analyzer", "cargo"))
    with pytest.raises(FileNotFoundError):
        rust._workspace_facts(root, root, sources)
    run.assert_not_called()


@pytest.fixture
def analyzer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    binary = os.getenv("CGR_TEST_RUST_ANALYZER")
    if not binary:
        pytest.skip(
            "Set CGR_TEST_RUST_ANALYZER to the rust-analyzer binary for the Cargo fixture"
        )
    monkeypatch.setenv(
        "PATH", str(Path(binary).parent) + os.pathsep + os.environ["PATH"]
    )
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "storage")
    monkeypatch.setattr(settings, "RUST_FRONTEND", cs.RustFrontend.SCIP)
    assert _TOOL.available()
    return tmp_path / "proj"


def test_real_cargo_graph_and_call_oracle(analyzer: Path) -> None:
    from evals.oracles.rust_oracle import run_rust_call_oracle

    root = _repo(
        analyzer,
        """mod api;
pub mod exports { pub use super::api::*; }
pub use exports::*;

pub mod decoy {
    pub fn generated() {}
    pub fn work() {}
    pub fn clone() {}
    pub fn len() {}
}

macro_rules! make {
    ($name:ident) => {
        pub fn $name() -> usize { helper() }
    }
}
make!(generated);

macro_rules! fixed {
    () => { pub fn hidden() -> usize { 5 } }
}
fixed!();

#[derive(Debug, Clone, Default)]
pub struct User { pub number: usize }

impl Service for User {
    fn work(&self) -> usize { self.number }
}

pub struct Other;
impl Service for Other {
    fn work(&self) -> usize { 1 }
}

pub fn via_generic<T: Service>(x: &T) -> usize { x.work() + x.fallback() }
pub fn via_dyn(x: &dyn Service) -> usize { x.work() + x.fallback() }
pub fn via_real(x: &User) -> usize { let _s = "💡"; x.work() + x.fallback() }
pub fn via_derive(x: &User) -> User { x.clone() }
pub fn entry() -> usize {
    let x = User::default();
    generated() + hidden() + helper() + via_dyn(&x) + via_generic(&x) + String::new().len()
}

#[test]
fn test_entry() { assert_eq!(entry(), 13); }
""",
    )
    (root / "src/api.rs").write_text("""pub trait Service {
    fn work(&self) -> usize;
    fn fallback(&self) -> usize { helper() }
}
pub fn helper() -> usize { 2 }
""")
    graph = _graph(root)
    calls = _pairs(graph, "CALLS")
    lib = "proj.src.lib"
    api = "proj.src.api"
    assert {
        (f"{lib}.entry", f"{lib}.{name}")
        for name in ("generated", "hidden", "User.default")
    } <= calls
    assert (f"{lib}.via_derive", f"{lib}.User.clone") in calls
    assert (f"{lib}.via_real", f"{lib}.User.work") in calls
    assert not any(".decoy." in target for _, target in calls)
    for via in ("via_generic", "via_dyn"):
        for method in ("work", "fallback"):
            assert (f"{lib}.{via}", f"{api}.Service.{method}") in calls
    for owner in ("User", "Other"):
        assert (f"{lib}.{owner}", f"{api}.Service") in _pairs(graph, "IMPLEMENTS")
        assert (f"{lib}.{owner}.work", f"{api}.Service.work") in _pairs(
            graph, "OVERRIDES"
        )
    generated = {
        n.args[1]["qualified_name"]: n.args[1]["generator"]
        for label in ("Method", "Function")
        for n in get_nodes(graph, label)
        if n.args[1].get("generated")
    }
    assert generated == {
        f"{lib}.generated": "make!",
        f"{lib}.hidden": "fixed!",
        f"{lib}.User.clone": "Clone",
        f"{lib}.User.default": "Default",
    }
    oracle = run_rust_call_oracle(root)
    actual = {
        ("src/" + source.split(".")[2] + ".rs", target.split(".")[-1])
        for source, target in calls
    }
    # syn matches names against declarations. The unrelated decoy::len
    # would otherwise match String::len, which the compiler puts in alloc.
    assert oracle.edges - actual == {("src/lib.rs", "len")}


def test_real_impl_and_generated_type_owners(analyzer: Path) -> None:
    root = _repo(
        analyzer,
        """macro_rules! method { ($name:ident) => { pub fn $name(&self) -> u8 { 1 } } }
pub struct C;
impl C { method!(go); }
macro_rules! typ { ($name:ident) => { pub struct $name; } }
typ!(Token);
impl Token { method!(ask); }
macro_rules! make { ($name:ident) => { pub struct $name; impl $name { pub fn wow(&self) -> u8 { 1 } } } }
make!(Created);
macro_rules! classes { ($($ty:ident),*) => { $(pub struct $ty; impl $ty { pub fn val(&self) -> u8 { 1 } })* } }
classes!(First, Second);
pub fn first() -> u8 { First.val() }
pub fn second() -> u8 { Second.val() }
pub fn entry()-> u8 { C.go() + Token.ask() + Created.wow() }
#[test] fn result() { assert_eq!(entry(),3); }
""",
    )
    graph = _graph(root)
    lib = "proj.src.lib"
    for name in ("C.go", "Token.ask", "Created.wow"):
        assert (f"{lib}.entry", f"{lib}.{name}") in _pairs(graph, "CALLS")
        assert (f"{lib}.{name.split('.')[0]}", f"{lib}.{name}") in _pairs(
            graph, "DEFINES_METHOD"
        )
    for name in ("First", "Second"):
        caller = f"{lib}.{name.lower()}"
        assert {
            target for source, target in _pairs(graph, "CALLS") if source == caller
        } == {f"{lib}.{name}.val"}
    assert {
        n.args[1]["name"]
        for n in get_nodes(graph, "Class")
        if n.args[1].get("generated")
    } == {"Token", "Created", "First", "Second"}


@pytest.mark.parametrize("name", ["config.toml", "config"])
@pytest.mark.parametrize("place", ["above", "home"])
def test_a_cargo_config_outside_the_workspace_is_part_of_its_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, place: str, name: str
) -> None:
    # PR #4237 review: an old index was read under new build flags.
    outer = tmp_path / "outer"
    root = _repo(outer / "group/proj")
    home = tmp_path / "cargo"
    monkeypatch.setenv("CARGO_HOME", str(home))
    monkeypatch.setattr(settings, "RUST_FRONTEND", cs.RustFrontend.SCIP)
    monkeypatch.setattr(rust, "_versions", lambda root=None: ("analyzer", "cargo"))
    folder = outer / ".cargo" if place == "above" else home

    def state() -> tuple[str, list[str]]:
        return rust._cache_key(root, {}, ()), rust.rust_fingerprint(root)

    first = state()
    folder.mkdir()
    (folder / name).write_text('[build]\nrustflags = ["--cfg", "fast"]\n')
    second = state()
    (folder / name).write_text("")
    third = state()
    for one, other in ((first, second), (second, third), (first, third)):
        assert one[0] != other[0]
        assert one[1] != other[1]
    assert state() == third


@pytest.mark.parametrize(
    ("name", "counts"),
    [
        ("RUSTFLAGS", True),
        ("CARGO_BUILD_TARGET", True),
        ("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS", True),
        ("CARGO_TARGET_DIR", False),
        ("CARGO_REGISTRY_TOKEN", False),
    ],
)
def test_the_build_settings_of_the_environment_are_part_of_an_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, counts: bool
) -> None:
    root = _repo(tmp_path / "proj")
    monkeypatch.setattr(settings, "RUST_FRONTEND", cs.RustFrontend.SCIP)
    monkeypatch.setattr(rust, "_versions", lambda root=None: ("analyzer", "cargo"))
    monkeypatch.delenv(name, raising=False)
    key, fingerprint = rust._cache_key(root, {}, ()), rust.rust_fingerprint(root)
    monkeypatch.setenv(name, "--cfg fast")
    assert (rust._cache_key(root, {}, ()) != key) is counts
    assert (rust.rust_fingerprint(root) != fingerprint) is counts
    assert not any("fast" in entry for entry in rust.rust_fingerprint(root))


_TWO_METHODS = """pub mod a { pub trait A { fn run(&self) -> u8; } }
pub mod b { pub trait B { fn run(&self) -> u8; } }
#[derive(Clone)]
pub struct S<T>(T);
impl<T> a::A for S<T> { fn run(&self) -> u8 { 1 } }
impl<T> b::B for S<T> { fn run(&self) -> u8 { 2 } }
impl S<u8> { pub fn clone(&self) -> u8 { 1 } }
pub fn own(s: &S<u8>) -> u8 { s.clone() }
pub fn derived(s: &S<u16>) -> S<u16> { s.clone() }
pub mod user_a { use super::a::A; pub fn go(s: &super::S<u8>) -> u8 { s.run() } }
pub mod user_b { use super::b::B; pub fn go(s: &super::S<u8>) -> u8 { s.run() } }
"""


def test_real_same_named_methods_stay_apart(analyzer: Path) -> None:
    # PR #4237 review: the derived `clone` took the name of the type's own, and
    # a call bound to one trait's method reached the other's.
    graph = _graph(_repo(analyzer, _TWO_METHODS))
    lib = "proj.src.lib"
    calls = _pairs(graph, "CALLS")
    assert {
        (source.removeprefix(f"{lib}."), target.removeprefix(f"{lib}."))
        for source, target in calls
    } == {
        ("own", "S.clone"),
        ("derived", "S.clone@3"),
        ("user_a.go", "S.run"),
        ("user_b.go", "S.run@6"),
    }
    methods = {
        node.args[1]["qualified_name"]: node.args[1].get("generated", False)
        for node in get_nodes(graph, "Method")
    }
    assert methods[f"{lib}.S.clone"] is False
    assert methods[f"{lib}.S.clone@3"] is True
    assert (f"{lib}.S", f"{lib}.S.clone@3") in _pairs(graph, "DEFINES_METHOD")
