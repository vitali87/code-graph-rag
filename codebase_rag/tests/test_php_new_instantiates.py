"""A PHP `new C(...)` records INSTANTIATES on the class it names and CALLS
its `__construct`, the class name resolved the way PHP resolves it: through
the file's namespace, its `use` imports and a leading `\\` (issue #2466).
A method called on the constructed object binds on that class."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

PROJECT = "phpnew"


BOX = """<?php
namespace App;
class Box {
    public function __construct(int $n = 0) {}
    public function bump(): int { return 1; }
}
"""


USE = """<?php
namespace App;
function viaVar(): int    { $b = new Box(1); return $b->bump(); }
function chained(): int   { return (new Box())->bump(); }
function qualified(): int { $b = new \\App\\Box(); return $b->bump(); }
echo viaVar() + chained() + qualified();
"""


BOX_QN = f"{PROJECT}.src.Box.Box"


CTOR_QN = f"{BOX_QN}.__construct"


BUMP_QN = f"{BOX_QN}.bump"


Edge = tuple[str, str, str, str]


def _graph(
    temp_repo: Path, mock_ingestor: MagicMock, files: dict[str, str]
) -> set[Edge]:
    root = temp_repo / PROJECT
    for rel_path, source in files.items():
        path = root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    create_and_run_updater(root, mock_ingestor, skip_if_missing="php")
    edges: set[Edge] = set()
    for rel in (cs.RelationshipType.CALLS, cs.RelationshipType.INSTANTIATES):
        for c in get_relationships(mock_ingestor, rel.value):
            props = c.kwargs.get("properties") or {}
            edges.add(
                (
                    str(c.args[0][2]),
                    rel.value,
                    str(c.args[2][2]),
                    str(props.get(cs.KEY_RESOLUTION)),
                )
            )
    return edges


def _targets(edges: set[Edge], caller: str, rel: str) -> dict[str, str]:
    return {dst: res for src, r, dst, res in edges if src == caller and r == rel}


_INST = cs.RelationshipType.INSTANTIATES.value


_CALLS = cs.RelationshipType.CALLS.value


def test_each_issue_construction_site_instantiates_box(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    edges = _graph(temp_repo, mock_ingestor, {"src/Box.php": BOX, "src/use.php": USE})
    for fn in ("viaVar", "chained", "qualified"):
        caller = f"{PROJECT}.src.use.{fn}"
        assert _targets(edges, caller, _INST) == {BOX_QN: "exact"}, (fn, edges)


def test_each_issue_construction_site_calls_construct(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    edges = _graph(temp_repo, mock_ingestor, {"src/Box.php": BOX, "src/use.php": USE})
    for fn in ("viaVar", "chained", "qualified"):
        calls = _targets(edges, f"{PROJECT}.src.use.{fn}", _CALLS)
        assert calls.get(CTOR_QN) == "exact", (fn, calls)


def test_method_on_constructed_object_binds_exactly(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    edges = _graph(temp_repo, mock_ingestor, {"src/Box.php": BOX, "src/use.php": USE})
    for fn in ("viaVar", "chained", "qualified"):
        calls = _targets(edges, f"{PROJECT}.src.use.{fn}", _CALLS)
        assert calls.get(BUMP_QN) == "exact", (fn, calls)


def test_use_import_alias_and_group_resolve_the_class(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    models = (
        "<?php\nnamespace App\\Models;\n"
        "class Box { public function __construct() {} }\n"
        "class Crate {}\n"
    )
    http = (
        "<?php\nnamespace App\\Http;\n"
        "use App\\Models\\Box as Parcel;\n"
        "use App\\{Models\\Crate};\n"
        "use App\\Models;\n"
        "function aliased() { return new Parcel(); }\n"
        "function grouped() { return new Crate(); }\n"
        "function viaNamespaceAlias() { return new Models\\Box(); }\n"
    )
    edges = _graph(
        temp_repo,
        mock_ingestor,
        {"src/Models/All.php": models, "src/Http/Ctl.php": http},
    )
    box = f"{PROJECT}.src.Models.All.Box"
    crate = f"{PROJECT}.src.Models.All.Crate"
    ctl = f"{PROJECT}.src.Http.Ctl"
    assert _targets(edges, f"{ctl}.aliased", _INST) == {box: "exact"}
    assert _targets(edges, f"{ctl}.grouped", _INST) == {crate: "exact"}
    assert _targets(edges, f"{ctl}.viaNamespaceAlias", _INST) == {box: "exact"}


def test_inherited_construct_is_called(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    sub = "<?php\nnamespace App;\nclass Sub extends Box {}\n"
    use = "<?php\nnamespace App;\nfunction make() { return new Sub(); }\n"
    edges = _graph(
        temp_repo,
        mock_ingestor,
        {"src/Box.php": BOX, "src/Sub.php": sub, "src/make.php": use},
    )
    caller = f"{PROJECT}.src.make.make"
    assert _targets(edges, caller, _INST) == {f"{PROJECT}.src.Sub.Sub": "exact"}
    assert _targets(edges, caller, _CALLS).get(CTOR_QN) == "exact"


def test_global_namespace_class_is_instantiated(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    widget = "<?php\nclass Widget { public function __construct() {} }\n"
    use = (
        "<?php\n"
        "class Local {}\n"
        "function local() { return new Local(); }\n"
        "function other() { return new Widget(); }\n"
        "function rooted() { return new \\Widget(); }\n"
    )
    edges = _graph(
        temp_repo, mock_ingestor, {"lib/Widget.php": widget, "app/use.php": use}
    )
    caller = f"{PROJECT}.app.use"
    widget_qn = f"{PROJECT}.lib.Widget.Widget"
    assert _targets(edges, f"{caller}.local", _INST) == {f"{caller}.Local": "exact"}
    assert set(_targets(edges, f"{caller}.other", _INST)) == {widget_qn}
    assert set(_targets(edges, f"{caller}.rooted", _INST)) == {widget_qn}
    assert f"{widget_qn}.__construct" in _targets(edges, f"{caller}.other", _CALLS)


def test_interface_and_dynamic_class_names_are_not_instantiated(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    iface = "<?php\nnamespace App;\ninterface Shape {}\n"
    use = (
        "<?php\nnamespace App;\n"
        "function iface() { return new Shape(); }\n"
        "function dynamic(string $cls) { return new $cls(); }\n"
    )
    edges = _graph(
        temp_repo,
        mock_ingestor,
        {"src/Box.php": BOX, "src/Shape.php": iface, "src/d.php": use},
    )
    for fn in ("iface", "dynamic"):
        caller = f"{PROJECT}.src.d.{fn}"
        assert _targets(edges, caller, _INST) == {}, fn
        assert _targets(edges, caller, _CALLS) == {}, fn


BRACED = """<?php
namespace Vendor {
    class Box { public function __construct() {} }
}
namespace {
    function make() { return new Box(); }
    function vendor() { return new Vendor\\Box(); }
}
"""


def test_namespaced_new_binds_a_class_declared_in_a_braced_namespace(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    caller = "<?php\nnamespace App;\nfunction far() { return new \\Vendor\\Box(); }\n"
    edges = _graph(
        temp_repo, mock_ingestor, {"src/braced.php": BRACED, "src/far.php": caller}
    )
    # A braced block names its classes: `Vendor\Box` registers as
    # `braced.Vendor.Box`.
    box = f"{PROJECT}.src.braced.Vendor.Box"
    for fn in (f"{PROJECT}.src.braced.vendor", f"{PROJECT}.src.far.far"):
        assert _targets(edges, fn, _INST) == {box: "exact"}, fn
        assert _targets(edges, fn, _CALLS) == {f"{box}.__construct": "exact"}, fn


LINEAGE = """<?php
namespace App;
class Base {
    public function __construct() {}
    public function bump(): int { return 1; }
}
class Child extends Base {
    public function __CONSTRUCT() {}
    public function BUMP(): int { return 2; }
}
class Solo { public function __Construct() {} }
"""


def test_constructor_declared_in_another_casing_is_the_one_called(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    caller = (
        "<?php\nnamespace App;\n"
        "function child() { return new Child(); }\n"
        "function solo() { return new Solo(); }\n"
    )
    edges = _graph(
        temp_repo, mock_ingestor, {"src/L.php": LINEAGE, "src/c.php": caller}
    )
    lineage = f"{PROJECT}.src.L"
    assert _targets(edges, f"{PROJECT}.src.c.child", _CALLS) == {
        f"{lineage}.Child.__CONSTRUCT": "exact"
    }
    assert _targets(edges, f"{PROJECT}.src.c.solo", _CALLS) == {
        f"{lineage}.Solo.__Construct": "exact"
    }
