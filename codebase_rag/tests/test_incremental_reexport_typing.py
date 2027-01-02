"""An incremental sync must type receivers the way a clean index does (#2559)."""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater, _file_module_holding
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.rs import utils as rs_utils
from codebase_rag.tests.conftest import force_mtime_after_cache
from codebase_rag.tests.engine_modes import not_compared
from codebase_rag.types_defs import PropertyValue
from evals.cgr_graph import _StatefulIngestor

_CALLS = cs.RelationshipType.CALLS.value
_IMPORTS = cs.RelationshipType.IMPORTS.value
_INHERITS = cs.RelationshipType.INHERITS.value
_EXACT = cs.EdgeResolution.EXACT.value
_UNRELATED_FN = "\n\ndef test_other():\n    assert True\n"
_UNRELATED_RS_FN = "\npub fn unrelated() -> u32 {\n    0\n}\n"

PY_FIXTURE: dict[str, str] = {
    "pkg/__init__.py": (
        "from ._client import Client, AsyncClient\n"
        "from ._api import send\n"
        "from .factory import make\n"
    ),
    "pkg/_client.py": (
        "class Client:\n"
        "    def send(self, request: str) -> str:\n"
        "        return request\n\n\n"
        "class AsyncClient:\n"
        "    pass\n"
    ),
    "pkg/_api.py": "def send(request: str) -> str:\n    return request\n",
    "pkg/factory.py": (
        "from . import Client\n\n\ndef make() -> Client:\n    return Client()\n"
    ),
    "pkg/unrelated.py": (
        "from ._api import send\n\n\ndef relay():\n    return send('z')\n"
    ),
    "tests/test_client.py": (
        "from pkg import Client, make\n\n\n"
        "class Child(Client):\n    pass\n\n\n"
        "def test_send():\n    client = Client()\n    client.send('x')\n\n\n"
        "def test_factory():\n    client = make()\n    client.send('y')\n"
    ),
}
PY_CONSUMER = "tests/test_client.py"

PY_FACTORY_FIXTURE: dict[str, str] = {
    "pkg/__init__.py": "from ._client import Client\nfrom ._api import send\n",
    "pkg/_client.py": PY_FIXTURE["pkg/_client.py"],
    "pkg/_api.py": PY_FIXTURE["pkg/_api.py"],
    "pkg/factory.py": (
        "from pkg import Client\n\n\ndef make() -> Client:\n    return Client()\n"
    ),
    "tests/test_factory.py": (
        "from pkg.factory import make\n\n\n"
        "def test_factory():\n    client = make()\n    client.send('y')\n"
    ),
}

PY_STEM_SIBLING_FIXTURE: dict[str, str] = {
    "widgets.py": "class Widget:\n    def render(self) -> str:\n        return 'w'\n",
    "decoy.py": "def render() -> str:\n    return 'd'\n",
    "shim.py": "from widgets import Widget\n",
    "shim.js": "export function helper() {\n  return 1;\n}\n",
    "api.py": "from shim import Widget\n",
    "app.py": (
        "from api import Widget\n\n\n"
        "def main():\n    widget = Widget()\n    widget.render()\n"
    ),
}

LEAN_FIXTURE: dict[str, str] = {
    "A.lean": "namespace N\ndef f : Nat := 1\nend N\n",
    "B.lean": "import A\n",
    "C.lean": "def f : Nat := 2\n",
    "Main.lean": "import B\nimport C\n\nnamespace N\ndef g : Nat := f\nend N\n",
    "Unused.lean": "import A\ndef u : Nat := 3\n",
}

RS_FIXTURE: dict[str, str] = {
    "Cargo.toml": '[package]\nname = "rsreexp"\nversion = "0.1.0"\nedition = "2021"\n',
    "src/lib.rs": "pub mod client_b;\npub mod cmd;\npub mod db;\npub mod shutdown;\n",
    "src/cmd/mod.rs": "pub mod get;\npub use self::get::Get;\n",
    "src/cmd/get.rs": (
        "pub struct Get {\n    key: String,\n}\n\n"
        "impl Get {\n"
        "    pub fn new(key: &str) -> Get {\n        Get { key: key.to_string() }\n    }\n\n"
        "    pub fn into_frame(self) -> u32 {\n        1\n    }\n"
        "}\n"
    ),
    "src/shutdown.rs": (
        "pub struct Shutdown {\n    flag: bool,\n}\n\n"
        "pub trait Make {\n"
        "    fn make() -> Self;\n"
        "    fn peek(&self) -> Option<Shutdown> {\n        None\n    }\n"
        "}\n\n"
        "impl Make for Shutdown {\n"
        "    fn make() -> Self {\n        Shutdown { flag: false }\n    }\n"
        "}\n\n"
        "impl Shutdown {\n"
        "    pub fn is_shutdown(&self) -> bool {\n        self.flag\n    }\n\n"
        "    pub fn checked(&self) -> Result<Self, ()> {\n        Err(())\n    }\n"
        "}\n\n"
        "pub fn current() -> Shutdown {\n    Shutdown { flag: true }\n}\n"
    ),
    "src/db.rs": (
        "pub struct Shared;\n\n"
        "impl Shared {\n"
        "    pub fn is_shutdown(&self) -> bool {\n        false\n    }\n\n"
        "    pub fn into_frame(self) -> u32 {\n        2\n    }\n"
        "}\n"
    ),
    "src/client_b.rs": (
        "use crate::cmd::Get;\n\n"
        "pub fn chained(k: &str) -> u32 {\n    Get::new(k).into_frame()\n}\n\n"
        "pub fn local(k: &str) -> u32 {\n    let g = Get::new(k);\n    g.into_frame()\n}\n\n"
        "pub fn param(g: Get) -> u32 {\n    g.into_frame()\n}\n"
    ),
}
RS_INTO_FRAME = "proj.src.cmd.get.Get.into_frame"

RS_WORKSPACE: dict[str, str] = {
    "Cargo.toml": '[workspace]\nmembers = ["crates/app", "crates/alpha", "crates/beta"]\n',
    "crates/app/Cargo.toml": (
        '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n\n'
        '[dependencies]\nmy-beta = { path = "../beta" }\n'
    ),
    "crates/app/src/main.rs": (
        "use my_beta::Builder;\n\n"
        'fn main() {\n    let b = Builder::new();\n    println!("{}", b.build());\n}\n'
    ),
    "crates/alpha/Cargo.toml": '[package]\nname = "my-alpha"\nversion = "0.1.0"\nedition = "2021"\n',
    "crates/alpha/src/lib.rs": (
        "pub struct Builder;\n\nimpl Builder {\n"
        "    pub fn new() -> Self {\n        Builder\n    }\n\n"
        "    pub fn build(&self) -> u32 {\n        1\n    }\n}\n"
    ),
    "crates/beta/Cargo.toml": '[package]\nname = "my-beta"\nversion = "0.1.0"\nedition = "2021"\n',
    "crates/beta/src/lib.rs": (
        "pub struct Builder;\n\nimpl Builder {\n"
        "    pub fn new() -> Self {\n        Builder\n    }\n\n"
        "    pub fn build(&self) -> u32 {\n        2\n    }\n}\n"
    ),
}

_ANNOTATED_RUST = (
    "pub struct Frame;\n"
    "pub mod net { pub struct Conn; }\n"
    "pub struct Get;\n"
    "impl Get {\n"
    "    fn own(&self) -> Self { Get }\n"
    "    fn wrapped(&self) -> Result<Self, String> { Ok(Get) }\n"
    "    fn borrowed(&self) -> &Frame { &Frame }\n"
    "    fn scoped(&self) -> crate::net::Conn { crate::net::Conn }\n"
    "    fn boxed(&self) -> Option<Box<Frame>> { None }\n"
    "    fn generic(&self) -> Vec<Frame> { Vec::new() }\n"
    "    fn traited(&self) -> impl Iterator<Item = Frame> { std::iter::empty() }\n"
    "    fn pair(&self) -> (Frame, Get) { (Frame, Get) }\n"
    "    fn unit(&self) {}\n"
    "}\n"
)

RS_TWO_TRAIT_RUNS: dict[str, str] = {
    "Cargo.toml": '[package]\nname = "proj"\nversion = "0.1.0"\n',
    "src/lib.rs": "pub mod shapes;\npub mod app;\n",
    "src/shapes.rs": (
        "pub struct Alpha;\nimpl Alpha {\n    pub fn go(&self) -> u32 {\n        1\n    }\n}\n\n"
        "pub struct Beta;\nimpl Beta {\n    pub fn go(&self) -> u32 {\n        2\n    }\n}\n\n"
        "pub trait First {\n    fn run(&self) -> Alpha;\n}\n\n"
        "pub trait Second {\n    fn run(&self) -> Beta;\n}\n\n"
        "pub struct S;\n"
        "impl First for S {\n    fn run(&self) -> Alpha {\n        Alpha\n    }\n}\n"
        "impl Second for S {\n    fn run(&self) -> Beta {\n        Beta\n    }\n}\n"
    ),
    "src/app.rs": (
        "use crate::shapes::{First, Second, S};\n\n"
        "pub fn chained(s: S) -> u32 {\n    s.run().go()\n}\n"
    ),
}
RS_TWO_TRAIT_RUN_KEY = "proj.src.shapes.S.run"

_RS_SHAPES_THREE = (
    "pub struct Alpha;\nimpl Alpha {\n    pub fn go(&self) -> u32 {\n        1\n    }\n}\n\n"
    "pub struct Beta;\nimpl Beta {\n    pub fn go(&self) -> u32 {\n        2\n    }\n}\n\n"
    "pub struct Gamma;\nimpl Gamma {\n    pub fn go(&self) -> u32 {\n        3\n    }\n}\n\n"
    "pub trait First {\n    fn run(&self) -> Alpha;\n}\n"
    "pub trait Second {\n    fn run(&self) -> Beta;\n}\n"
    "pub trait Third {\n    fn run(&self) -> Gamma;\n}\n"
)
RS_TWINS_IN_TWO_FILES: dict[str, str] = {
    "Cargo.toml": '[package]\nname = "proj"\nversion = "0.1.0"\n\n[features]\ninline = []\n',
    "src/lib.rs": "pub mod shapes;\npub mod a;\npub mod app;\n",
    "src/shapes.rs": _RS_SHAPES_THREE,
    "src/a/mod.rs": (
        '#[cfg(feature = "inline")]\n'
        "pub mod b {\n    use crate::shapes::{Gamma, Third};\n    pub struct S;\n"
        "    impl Third for S {\n        fn run(&self) -> Gamma {\n            Gamma\n        }\n    }\n}\n\n"
        '#[cfg(not(feature = "inline"))]\npub mod b;\n'
    ),
    "src/a/b.rs": (
        "use crate::shapes::{Alpha, Beta, First, Second};\n\npub struct S;\n"
        "impl First for S {\n    fn run(&self) -> Alpha {\n        Alpha\n    }\n}\n"
        "impl Second for S {\n    fn run(&self) -> Beta {\n        Beta\n    }\n}\n"
    ),
    "src/app.rs": (
        "use crate::a::b::S;\nuse crate::shapes::{First, Second, Third};\n\n"
        "pub fn chained(s: S) -> u32 {\n    s.run().go()\n}\n"
    ),
}
RS_TWINS_KEY = "proj.src.a.b.S.run"

RS_INLINE_REEXPORT: dict[str, str] = {
    "Cargo.toml": '[package]\nname = "proj"\nversion = "0.1.0"\nedition = "2021"\n',
    "src/lib.rs": "pub mod api;\npub mod consumer;\npub mod decoy;\npub mod shim;\npub mod unrelated;\npub mod widget;\n",
    "src/widget.rs": (
        "pub struct Widget;\nimpl Widget {\n"
        "    pub fn new() -> Widget {\n        Widget\n    }\n"
        "    pub fn render(&self) -> u32 {\n        1\n    }\n}\n"
    ),
    "src/decoy.rs": "pub struct Other;\nimpl Other {\n    pub fn render(&self) -> u32 {\n        2\n    }\n}\n",
    "src/shim.rs": "pub use crate::widget::Widget;\n",
    "src/api.rs": "pub mod inner {\n    pub use crate::shim::Widget;\n}\n",
    "src/unrelated.rs": "pub mod hidden {\n    pub use crate::decoy::Other;\n}\n",
    "src/consumer.rs": (
        "use crate::api::inner::Widget;\n\n"
        "pub fn draw(w: Widget) -> u32 {\n    w.render()\n}\n"
        "pub fn chained() -> u32 {\n    Widget::new().render()\n}\n"
    ),
}


class _RelationshipRecorder(_StatefulIngestor):
    def __init__(self) -> None:
        super().__init__()
        self.written: list[tuple[str, str]] = []

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: dict[str, PropertyValue] | None = None,
    ) -> None:
        self.written.append((str(rel_type), str(from_spec[2])))
        super().ensure_relationship_batch(from_spec, rel_type, to_spec, properties)


def _materialise(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _updater(store: _StatefulIngestor, root: Path, language: str) -> GraphUpdater:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage(language) not in parsers:
        pytest.skip(f"{language} parser not available")
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    )


def _index_then_edit(
    store: _StatefulIngestor,
    root: Path,
    files: dict[str, str],
    edited: str,
    appended: str,
    language: str,
) -> None:
    _materialise(root, files)
    _updater(store, root, language).run()
    target = root / edited
    target.write_text(files[edited] + appended, encoding="utf-8")
    force_mtime_after_cache(root, target)


def _sync_after_edit(
    root: Path, files: dict[str, str], edited: str, appended: str, language: str
) -> tuple[_StatefulIngestor, GraphUpdater, _StatefulIngestor, GraphUpdater]:
    store = _StatefulIngestor()
    _index_then_edit(store, root, files, edited, appended, language)
    updater = _updater(store, root, language)
    updater.run()
    clean = _StatefulIngestor()
    clean_updater = _updater(clean, root, language)
    clean_updater.run(force=True)
    return store, updater, clean, clean_updater


def _calls_from(store: _StatefulIngestor, caller_qn: str) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for edge in store.edges:
        if edge[2] == _CALLS and edge[1] == caller_qn:
            res = store.props_for(edge).get(cs.KEY_RESOLUTION)
            out[str(edge[4])] = str(res) if res is not None else None
    return out


def _snapshot(store: _StatefulIngestor, root: Path) -> tuple[frozenset, frozenset]:
    prefix = root.resolve().as_posix() + "/"

    def norm(uid: object) -> str:
        t = str(uid)
        return t[len(prefix) :] if t.startswith(prefix) else t

    nodes = frozenset((label, norm(uid)) for (label, uid) in store.nodes)
    edges = frozenset(
        (
            str(fl),
            norm(fv),
            str(rel),
            str(tl),
            norm(tv),
            str(store.props_for((fl, fv, rel, tl, tv)).get(cs.KEY_RESOLUTION)),
        )
        for (fl, fv, rel, tl, tv) in store.edges
    )
    return nodes, edges


def _rust_row(
    qn: str, annotation: str, path: str = "src/shapes.rs"
) -> dict[str, PropertyValue]:
    return {
        cs.KEY_QUALIFIED_NAME: qn,
        cs.KEY_LABEL: cs.NodeLabel.METHOD.value,
        cs.KEY_PATH: path,
        cs.KEY_RETURN_TYPE: annotation,
    }


@not_compared()
def test_python_reexports_factory_and_stem_sibling_incremental_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Package re-export, factory return, INHERITS, unreached exclusion, clean parity.
    r1 = tmp_path / "pkg"
    store, updater, clean, _ = _sync_after_edit(
        r1, PY_FIXTURE, PY_CONSUMER, _UNRELATED_FN, "python"
    )
    for caller in (
        "proj.tests.test_client.test_send",
        "proj.tests.test_client.test_factory",
    ):
        calls = _calls_from(store, caller)
        assert calls.get("proj.pkg._client.Client.send") == _EXACT
        assert "proj.pkg._api.send" not in calls
    assert (
        cs.NodeLabel.CLASS.value,
        "proj.tests.test_client.Child",
        _INHERITS,
        cs.NodeLabel.CLASS.value,
        "proj.pkg._client.Client",
    ) in store.edges
    assert _snapshot(store, r1) == _snapshot(clean, r1)
    mapping = updater.factory.import_processor.import_mapping
    assert "proj.pkg" in mapping
    # The Rust engine hands on the imports of every file, which it has read.
    if cs.SupportedLanguage.PYTHON not in updater.rust_languages:
        assert "proj.pkg.unrelated" not in mapping

    # 2. Restored modules do not rewrite IMPORTS edges; scoped reingest stays exact; force build restores nothing.
    r2 = tmp_path / "rec"
    rec = _RelationshipRecorder()
    _index_then_edit(rec, r2, PY_FIXTURE, PY_CONSUMER, _UNRELATED_FN, "python")
    rec.written.clear()
    _updater(rec, r2, "python").run()
    importers = {src for rel, src in rec.written if rel == _IMPORTS}
    assert "proj.tests.test_client" in importers
    assert importers.isdisjoint(
        {"proj.pkg", "proj.pkg._client", "proj.pkg._api", "proj.pkg.factory"}
    )

    r3 = tmp_path / "reingest"
    st3 = _StatefulIngestor()
    _index_then_edit(st3, r3, PY_FIXTURE, PY_CONSUMER, _UNRELATED_FN, "python")
    _updater(st3, r3, "python").reingest([PY_CONSUMER])
    assert (
        _calls_from(st3, "proj.tests.test_client.test_send").get(
            "proj.pkg._client.Client.send"
        )
        == _EXACT
    )

    restored: list[str] = []
    orig = GraphUpdater._restore_module_imports
    monkeypatch.setattr(
        GraphUpdater,
        "_restore_module_imports",
        lambda u, qn, p: (restored.append(qn), orig(u, qn, p))[1],
    )
    r4 = tmp_path / "full"
    _materialise(r4, PY_FIXTURE)
    _updater(_StatefulIngestor(), r4, "python").run(force=True)
    assert restored == []
    monkeypatch.setattr(GraphUpdater, "_restore_module_imports", orig)

    # 3. Factory module re-export & stem-sibling suffixed module (`shim.py` vs `shim.js`).
    r5 = tmp_path / "factory"
    sf, _, cf, _ = _sync_after_edit(
        r5, PY_FACTORY_FIXTURE, "tests/test_factory.py", _UNRELATED_FN, "python"
    )
    assert (
        _calls_from(sf, "proj.tests.test_factory.test_factory").get(
            "proj.pkg._client.Client.send"
        )
        == _EXACT
    )
    assert _snapshot(sf, r5) == _snapshot(cf, r5)

    r6 = tmp_path / "stem"
    ss, _, cs_, _ = _sync_after_edit(
        r6, PY_STEM_SIBLING_FIXTURE, "app.py", _UNRELATED_FN, "javascript"
    )
    assert _calls_from(ss, "proj.app.main").get("proj.widgets.Widget.render") == _EXACT
    assert "proj.decoy.render" not in _calls_from(ss, "proj.app.main")
    assert _snapshot(ss, r6) == _snapshot(cs_, r6)


def test_lean_transitive_import_incremental_parity(tmp_path: Path) -> None:
    r1 = tmp_path / "lean1"
    store, updater, clean, _ = _sync_after_edit(
        r1, LEAN_FIXTURE, "Main.lean", "\ndef unrelated : Nat := 0\n", "lean"
    )
    calls = _calls_from(store, "proj.Main.N.g")
    assert "proj.A.N.f" in calls
    assert "proj.C.f" not in calls
    assert _snapshot(store, r1) == _snapshot(clean, r1)
    mapping = updater.factory.import_processor.import_mapping
    assert "proj.B" in mapping
    assert "proj.Unused" not in mapping

    r2 = tmp_path / "lean2"
    rec = _RelationshipRecorder()
    _index_then_edit(
        rec, r2, LEAN_FIXTURE, "Main.lean", "\ndef unrelated : Nat := 0\n", "lean"
    )
    rec.written.clear()
    _updater(rec, r2, "lean").run()
    importers = {src for rel, src in rec.written if rel == _IMPORTS}
    assert "proj.Main" in importers
    assert "proj.B" not in importers


def test_rust_reexport_and_workspace_incremental_parity(tmp_path: Path) -> None:
    for idx, edited in enumerate(("src/client_b.rs", "src/cmd/mod.rs")):
        root = tmp_path / f"rs_{idx}"
        store, updater, clean, clean_u = _sync_after_edit(
            root, RS_FIXTURE, edited, _UNRELATED_RS_FN, "rust"
        )
        for fn in ("chained", "local", "param"):
            calls = _calls_from(store, f"proj.src.client_b.{fn}")
            assert calls.get(RS_INTO_FRAME) == _EXACT
            assert "proj.src.db.Shared.into_frame" not in calls
        assert _snapshot(store, root) == _snapshot(clean, root)
        if edited == "src/client_b.rs":
            inc_rt = updater.factory.definition_processor.method_return_types
            clean_rt = clean_u.factory.definition_processor.method_return_types
            assert inc_rt == clean_rt
            assert inc_rt["proj.src.cmd.get.Get.new"] == "Get"
            assert inc_rt["proj.src.shutdown.Shutdown.make"] == "Shutdown"
            assert inc_rt["proj.src.shutdown.Shutdown.checked"] == "Shutdown"
            assert inc_rt["proj.src.shutdown.current"] == "Shutdown"
            assert "proj.src.shutdown.Make.make" not in inc_rt
            assert "proj.src.shutdown.Make.peek" not in inc_rt

    r_ws = tmp_path / "rs_ws"
    sw, _, cw, _ = _sync_after_edit(
        r_ws, RS_WORKSPACE, "crates/app/src/main.rs", _UNRELATED_RS_FN, "rust"
    )
    calls = _calls_from(sw, "proj.crates.app.src.main.main")
    assert calls.get("proj.crates.beta.src.lib.Builder.build") == _EXACT
    assert "proj.crates.alpha.src.lib.Builder.build" not in calls
    assert _snapshot(sw, r_ws) == _snapshot(cw, r_ws)


def test_rust_return_type_annotation_and_rehydration_rules(tmp_path: Path) -> None:
    parsers, _ = load_parsers()
    parser = parsers.get(cs.SupportedLanguage.RUST)
    if parser is None:
        pytest.skip("rust parser not available")
    root = parser.parse(_ANNOTATED_RUST.encode()).root_node
    impl = next(c for c in root.named_children if c.type == cs.TS_RS_IMPL_ITEM)
    body = impl.child_by_field_name("body")
    assert body is not None
    methods = [c for c in body.named_children if c.type == cs.TS_RS_FUNCTION_ITEM]
    assert len(methods) == 9
    for method in methods:
        node = method.child_by_field_name(cs.FIELD_RETURN_TYPE)
        expected = rs_utils.extract_return_type_name(method, "Get")
        if node is None:
            assert expected is None
        else:
            ann = node.text.decode() if node.text else ""
            assert (
                rs_utils.return_type_name_from_annotation(parser, ann, "Get")
                == expected
            )
    assert rs_utils.return_type_name_from_annotation(parser, "Self", None) is None
    assert (
        rs_utils.return_type_name_from_annotation(parser, "Result<Self, ()>", "W")
        == "W"
    )

    # Rehydration ordering (line/col, file walk order, parent before subdir, unit doesn't unset, reparsed kept).
    for reverse in (False, True):
        u = _updater(_StatefulIngestor(), tmp_path, "rust")
        rows = [
            _rust_row(RS_TWO_TRAIT_RUN_KEY, "Alpha"),
            _rust_row(f"{RS_TWO_TRAIT_RUN_KEY}@30", "Beta"),
            _rust_row(f"{RS_TWO_TRAIT_RUN_KEY}@9", "Gamma"),
            _rust_row(f"{RS_TWO_TRAIT_RUN_KEY}@30_4", "Delta"),
        ]
        u._rehydrate_rust_return_types(rows[::-1] if reverse else rows)
        assert (
            u.factory.definition_processor.method_return_types[RS_TWO_TRAIT_RUN_KEY]
            == "Delta"
        )

        u2 = _updater(_StatefulIngestor(), tmp_path, "rust")
        twin_rows = [
            _rust_row(RS_TWINS_KEY, "Alpha", "src/a/b.rs"),
            _rust_row(f"{RS_TWINS_KEY}@12", "Beta", "src/a/b.rs"),
            _rust_row(f"{RS_TWINS_KEY}@6", "Gamma", "src/a/mod.rs"),
        ]
        u2._rehydrate_rust_return_types(twin_rows[::-1] if reverse else twin_rows)
        assert (
            u2.factory.definition_processor.method_return_types[RS_TWINS_KEY] == "Gamma"
        )

        u3 = _updater(_StatefulIngestor(), tmp_path, "rust")
        dir_rows = [
            _rust_row(f"{RS_TWINS_KEY}@3", "Beta", "src/y/b.rs"),
            _rust_row(RS_TWINS_KEY, "Alpha", "src/z.rs"),
            _rust_row(f"{RS_TWINS_KEY}@40", "Gamma", "src/z.rs"),
        ]
        u3._rehydrate_rust_return_types(dir_rows[::-1] if reverse else dir_rows)
        assert (
            u3.factory.definition_processor.method_return_types[RS_TWINS_KEY] == "Beta"
        )

    u_unit = _updater(_StatefulIngestor(), tmp_path, "rust")
    u_unit._rehydrate_rust_return_types(
        [
            _rust_row(f"{RS_TWO_TRAIT_RUN_KEY}@30", "()"),
            _rust_row(RS_TWO_TRAIT_RUN_KEY, "Alpha"),
        ]
    )
    assert (
        u_unit.factory.definition_processor.method_return_types[RS_TWO_TRAIT_RUN_KEY]
        == "Alpha"
    )

    u_keep = _updater(_StatefulIngestor(), tmp_path, "rust")
    u_keep.factory.definition_processor.method_return_types[RS_TWO_TRAIT_RUN_KEY] = (
        "Parsed"
    )
    u_keep._rehydrate_rust_return_types(
        [_rust_row(f"{RS_TWO_TRAIT_RUN_KEY}@30", "Beta")]
    )
    assert (
        u_keep.factory.definition_processor.method_return_types[RS_TWO_TRAIT_RUN_KEY]
        == "Parsed"
    )


def test_rust_duplicate_methods_and_twins_across_files(tmp_path: Path) -> None:
    r_dup = tmp_path / "dup"
    sd, ud, cd, cud = _sync_after_edit(
        r_dup, RS_TWO_TRAIT_RUNS, "src/app.rs", _UNRELATED_RS_FN, "rust"
    )
    assert (
        cud.factory.definition_processor.method_return_types[RS_TWO_TRAIT_RUN_KEY]
        == "Beta"
    )
    assert (
        ud.factory.definition_processor.method_return_types[RS_TWO_TRAIT_RUN_KEY]
        == "Beta"
    )
    assert (
        _calls_from(sd, "proj.src.app.chained").get("proj.src.shapes.Beta.go") == _EXACT
    )
    assert "proj.src.shapes.Alpha.go" not in _calls_from(sd, "proj.src.app.chained")

    for idx, edited in enumerate(("src/app.rs", "src/a/b.rs", "src/a/mod.rs")):
        r_tw = tmp_path / f"tw_{idx}"
        st, ut, cl, _ = _sync_after_edit(
            r_tw, RS_TWINS_IN_TWO_FILES, edited, _UNRELATED_RS_FN, "rust"
        )
        assert (
            ut.factory.definition_processor.method_return_types[RS_TWINS_KEY] == "Gamma"
        )
        assert (
            _calls_from(st, "proj.src.app.chained").get("proj.src.shapes.Gamma.go")
            == _EXACT
        )
        assert "proj.src.shapes.Beta.go" not in _calls_from(st, "proj.src.app.chained")
        if edited != "src/app.rs":
            assert _snapshot(st, r_tw) == _snapshot(cl, r_tw)
            assert (cs.NodeLabel.MODULE.value, "proj.src.a.b.rs") not in st.nodes

    # Inline twin leaves the file module node its own path & metadata.
    r_mod = tmp_path / "tw_mod"
    _materialise(r_mod, RS_TWINS_IN_TWO_FILES)
    st_mod = _StatefulIngestor()
    _updater(st_mod, r_mod, "rust").run()
    module = st_mod.nodes[(cs.NodeLabel.MODULE.value, "proj.src.a.b")]
    assert module[cs.KEY_PATH] == "src/a/b.rs"
    assert module[cs.KEY_NAME] == "b.rs"
    assert cs.KEY_START_LINE not in module
    assert cs.KEY_DECORATORS not in module


def test_rust_inline_module_reexport_and_file_module_holder(tmp_path: Path) -> None:
    paths = {
        "p.a": Path("src/a.rs"),
        "p.a.inner": Path("src/a.rs"),
        "p.a.b": Path("src/a/b.rs"),
    }
    for name, expected in [
        ("p.a.inner.Widget", "p.a"),
        ("p.a.inner", "p.a"),
        ("p.a.b.Widget", "p.a.b"),
        ("p.a.Widget", "p.a"),
        ("q.Widget", None),
    ]:
        assert _file_module_holding(name, paths) == expected

    for idx, edited in enumerate(("src/consumer.rs", "src/api.rs", "src/shim.rs")):
        root = tmp_path / f"inl_{idx}"
        st, ut, cl, cl_u = _sync_after_edit(
            root, RS_INLINE_REEXPORT, edited, _UNRELATED_RS_FN, "rust"
        )
        for fn in ("draw", "chained"):
            assert (
                _calls_from(st, f"proj.src.consumer.{fn}").get(
                    "proj.src.widget.Widget.render"
                )
                == _EXACT
            )
            assert "proj.src.decoy.Other.render" not in _calls_from(
                st, f"proj.src.consumer.{fn}"
            )
        if edited == "src/consumer.rs":
            assert _snapshot(st, root) == _snapshot(cl, root)
            inc_map = ut.factory.import_processor.import_mapping
            cl_map = cl_u.factory.import_processor.import_mapping
            for scope in ("proj.src.api.inner", "proj.src.shim"):
                assert inc_map.get(scope) == cl_map.get(scope)
            assert "proj.src.api.inner.inner" not in inc_map
            assert "proj.src.unrelated.hidden" in cl_map
            assert "proj.src.unrelated.hidden" not in inc_map
            assert "proj.src.unrelated" not in inc_map


DART_FIXTURE = {
    "pubspec.yaml": "name: app\n",
    "lib/box.dart": """class Box {
  Box();
  Box.empty();
  factory Box.of(int n) => Box();
  static Box make() => Box();
  static String describe() => 'demo';
  int size() => 1;
}
class Crate {
  int size() => 2;
}
abstract class Shape {
  factory Shape.circle() => Circle();
  int area() => 3;
}
class Circle implements Shape {
  int area() => 4;
}
Box makeBox() => Box();
""",
    "lib/main.dart": """import 'box.dart';

int run() {
  final a = Box.empty();
  final b = Box.of(1);
  final c = Box.make();
  final d = Box.describe();
  final e = Box();
  final f = Shape.circle();
  final g = makeBox();
  return a.size() + b.size() + c.size() + e.size() + f.area() + g.size() + d.length;
}
""",
}


def test_dart_constructors_and_returns_survive_caller_edit(tmp_path: Path) -> None:
    root = tmp_path / "dart"
    store, updater, clean, clean_updater = _sync_after_edit(
        root, DART_FIXTURE, "lib/main.dart", "\n// comment only\n", "dart"
    )
    caller = "proj.lib.main.run"
    inc = updater.factory.definition_processor
    fresh = clean_updater.factory.definition_processor
    assert inc.method_return_types == fresh.method_return_types
    assert inc.dart_constructor_qns == fresh.dart_constructor_qns
    assert inc.method_return_types["proj.lib.box.Box.describe"] == "String"
    assert inc.method_return_types["proj.lib.box.Box.make"] == "Box"
    assert inc.method_return_types["proj.lib.box.makeBox"] == "Box"
    assert inc.method_return_types["proj.lib.box.Shape.circle"] == "Shape"
    assert {
        "proj.lib.box.Box.empty",
        "proj.lib.box.Box.of",
        "proj.lib.box.Shape.circle",
    } <= inc.dart_constructor_qns
    assert "proj.lib.box.Box.make" not in inc.dart_constructor_qns
    calls = _calls_from(store, caller)
    assert calls["proj.lib.box.Box.size"] == _EXACT
    assert "proj.lib.box.Crate.size" not in calls
    assert "proj.lib.box.Shape.area" in calls
    assert {
        edge[4]
        for edge in store.edges
        if edge[1] == caller and edge[2] == cs.RelationshipType.INSTANTIATES
    } == {"proj.lib.box.Box", "proj.lib.box.Shape"}

    def size_sites(
        graph: _StatefulIngestor,
    ) -> set[tuple[PropertyValue | None, PropertyValue | None]]:
        return {
            (
                graph.props_for(edge).get(cs.KEY_LINE),
                graph.props_for(edge).get(cs.KEY_COL),
            )
            for edge in graph.edge_props
            if edge[1] == caller
            and edge[2] == _CALLS
            and edge[4] == "proj.lib.box.Box.size"
        }

    # a, b, c and e are constructed through Box. The top-level factory
    # can also type g (#3136). Every site must survive the edit.
    assert {(11, 11), (11, 22), (11, 33), (11, 44)} <= size_sites(clean)
    assert size_sites(store) == size_sites(clean)
    for graph in (store, clean):
        assert (
            sum(
                edge[1] == caller
                and edge[2] == cs.RelationshipType.INSTANTIATES
                and edge[4] == "proj.lib.box.Box"
                for edge in graph.edge_props
            )
            == 3
        )
    assert _snapshot(store, root) == _snapshot(clean, root)


def test_dart_legacy_method_without_return_fact_keeps_receiver(tmp_path: Path) -> None:
    root = tmp_path / "legacy"
    files = {
        **DART_FIXTURE,
        "lib/main.dart": (
            "import 'box.dart';\nint run() {\n  final b = Box.make();\n  return b.size();\n}\n"
        ),
    }
    store = _StatefulIngestor()
    _index_then_edit(store, root, files, "lib/main.dart", "\n// edit\n", "dart")
    # Older graphs have the method but no persisted Dart return type.
    make = store.nodes[(cs.NodeLabel.METHOD, "proj.lib.box.Box.make")]
    make.pop(cs.KEY_RETURN_TYPE)
    make.pop(cs.KEY_CHAIN_RETURN_TYPE)
    _updater(store, root, "dart").run()
    assert _calls_from(store, "proj.lib.main.run")["proj.lib.box.Box.size"] == _EXACT


@pytest.mark.parametrize(
    "signature",
    ["static make() => Product();", "static T make<T>() => Product() as T;"],
)
def test_dart_method_without_a_known_return_stays_so_after_a_caller_edit(
    tmp_path: Path, signature: str
) -> None:
    root = tmp_path / "inferred"
    files = {
        "lib/maker.dart": (
            "class Product { void run() {} }\nclass T { void run() {} }\n"
            f"class Maker {{ void run() {{}} {signature} }}\n"
        ),
        "lib/main.dart": (
            "import 'maker.dart';\nvoid go() { final p = Maker.make(); p.run(); }\n"
        ),
    }
    store = _StatefulIngestor()
    _index_then_edit(store, root, files, "lib/main.dart", "\n// edit\n", "dart")
    _updater(store, root, "dart").run()
    called = _calls_from(store, "proj.lib.main.go")
    assert "proj.lib.maker.Maker.make" in called
    assert "proj.lib.maker.Maker.run" not in called
    assert "proj.lib.maker.T.run" not in called
    clean = _StatefulIngestor()
    _updater(clean, root, "dart").run(force=True)
    assert called == _calls_from(clean, "proj.lib.main.go")


def test_dart_type_parameter_is_no_class_of_its_name(tmp_path: Path) -> None:
    root = tmp_path / "generic"
    files = {
        "lib/box.dart": (
            "class T {}\nclass K {}\nT identity<T>(T value) => value;\n"
            "T make() => T();\n"
            "class Box<K> { K key; Box(this.key); K read() => key; T own() => T(); }\n"
        ),
        "lib/main.dart": "import 'box.dart';\nvoid go() { identity(1); }\n",
    }
    store = _StatefulIngestor()
    _index_then_edit(store, root, files, "lib/main.dart", "\n// edit\n", "dart")
    returned = {
        (str(edge[1]).removeprefix("proj.lib.box."), str(edge[4]))
        for edge in store.edges
        if edge[2] == cs.RelationshipType.RETURNS
    }
    assert returned == {
        ("make", "proj.lib.box.T"),
        ("Box.own", "proj.lib.box.T"),
        ("Box.Box", "proj.lib.box.Box"),
    }
    assert (
        store.nodes[(cs.NodeLabel.FUNCTION, "proj.lib.box.identity")][
            cs.KEY_RETURN_TYPE
        ]
        == "T"
    )
