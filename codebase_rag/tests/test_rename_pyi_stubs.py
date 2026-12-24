"""Tests for `.pyi` stub editing and `.rst` doc mentions in Python `rename` (#3333)."""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag.editing.rename import RenameRefused, rename
from codebase_rag.editing.transaction import undo_last
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

PROJECT = "stubproj"


def _index(
    temp_repo: Path, files: dict[str, str]
) -> tuple[Path, _StatefulIngestor, GraphUpdater]:
    root = temp_repo / PROJECT
    root.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    return root, store, updater


def test_rename_function_updates_sibling_pyi_stub_reexports_all_and_undoes(
    temp_repo: Path,
) -> None:
    root, store, updater = _index(
        temp_repo,
        {
            "pkg/__init__.py": "from .geo import distance\n__all__ = ['distance']\n",
            "pkg/__init__.pyi": (
                "from .geo import distance as distance\n__all__ = ['distance']\n"
            ),
            "pkg/geo.py": (
                "__all__ = ['distance']\n\ndef distance(a, b):\n    return abs(a - b)\n"
            ),
            "pkg/geo.pyi": (
                "from typing import overload\n\n"
                "__all__ = ['distance']\n\n"
                "@overload\n"
                "def distance(a: int, b: int) -> int: ...\n"
                "@overload\n"
                "def distance(a: float, b: float) -> float: ...\n"
            ),
            "app.py": (
                "from pkg.geo import distance\n\n"
                "def main() -> float:\n"
                "    return distance(3.0, 1.0)\n"
            ),
            "docs/api.rst": "See ``pkg.geo.distance`` for details.\n",
        },
    )

    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.geo.distance",
        "dist",
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    assert report.verdict is not None
    assert report.verdict.ok
    assert not report.graph_incomplete
    assert "pkg/geo.pyi" in report.files
    assert "pkg/__init__.pyi" in report.files
    assert any(s.kind == "stub" and s.path == "pkg/geo.pyi" for s in report.sites)
    assert "docs/api.rst:1" in report.doc_mentions

    geo_pyi = (root / "pkg/geo.pyi").read_text(encoding="utf-8")
    assert "def dist(a: int, b: int) -> int: ..." in geo_pyi
    assert "def dist(a: float, b: float) -> float: ..." in geo_pyi
    assert "__all__ = ['dist']" in geo_pyi
    assert "distance" not in geo_pyi

    init_pyi = (root / "pkg/__init__.pyi").read_text(encoding="utf-8")
    assert "from .geo import dist as dist" in init_pyi
    assert "__all__ = ['dist']" in init_pyi

    # Undo restores both `.py` and `.pyi` files atomically.
    undone = undo_last(root)
    assert undone
    assert undone[0].applied
    assert "def distance(a: int, b: int) -> int: ..." in (
        root / "pkg/geo.pyi"
    ).read_text(encoding="utf-8")
    assert "from .geo import distance as distance" in (
        root / "pkg/__init__.pyi"
    ).read_text(encoding="utf-8")


def test_rename_class_method_updates_class_in_pyi_and_init_pyi(
    temp_repo: Path,
) -> None:
    root, store, updater = _index(
        temp_repo,
        {
            "pkg/__init__.py": "def helper(x):\n    return x\n",
            "pkg/__init__.pyi": "def helper(x: int) -> int: ...\n",
            "pkg/shapes.py": ("class Point:\n    def norm(self):\n        return 1\n"),
            "pkg/shapes.pyi": (
                "import sys\n\n"
                "class Point:\n"
                "    if sys.version_info >= (3, 12):\n"
                "        def norm(self) -> float: ...\n"
            ),
        },
    )

    m_report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.shapes.Point.norm",
        "length",
        reingest=updater.reingest,
    )
    assert m_report.applied, m_report.message
    assert "def length(self) -> float: ..." in (root / "pkg/shapes.pyi").read_text(
        encoding="utf-8"
    )

    init_report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.helper",
        "assist",
        reingest=updater.reingest,
    )
    assert init_report.applied, init_report.message
    assert "def assist(x: int) -> int: ..." in (root / "pkg/__init__.pyi").read_text(
        encoding="utf-8"
    )


def test_standalone_pyi_without_py_implementation_still_renames(
    temp_repo: Path,
) -> None:
    root, store, updater = _index(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/ext.pyi": "def native_op(x: int) -> int: ...\n",
            "use.py": (
                "from pkg.ext import native_op\n\n"
                "def call() -> int:\n"
                "    return native_op(1)\n"
            ),
        },
    )

    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.ext.native_op",
        "fast_op",
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    assert "def fast_op(x: int) -> int: ..." in (root / "pkg/ext.pyi").read_text(
        encoding="utf-8"
    )
    assert "return fast_op(1)" in (root / "use.py").read_text(encoding="utf-8")


def test_stub_in_file_references_and_shadowing(temp_repo: Path) -> None:
    root, store, updater = _index(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/widget.py": "class Widget:\n    pass\n",
            "pkg/widget.pyi": (
                "import other\n\n"
                "class Widget:\n"
                "    self_ref: Widget\n\n"
                "class Sub(Widget):\n"
                "    def make(\n"
                "        self,\n"
                "        a: Widget = Widget,\n"
                "        *args: Widget,\n"
                "        **kw: Widget,\n"
                "    ) -> Widget: ...\n\n"
                "class ShadowClass:\n"
                "    Widget: int\n"
                "    other: int\n\n"
                "def shadowed_param(Widget: Widget) -> Widget:\n"
                "    return Widget\n\n"
                "def shadowed_local() -> Widget:\n"
                "    Widget = 1\n"
                "    return Widget\n\n"
                "def non_refs() -> list[Widget]:\n"
                "    fn = lambda x=Widget: x\n"
                "    comp = [Widget for _ in [1]]\n"
                "    return [other.Widget, fn(Widget=1), comp]\n"
            ),
        },
    )

    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.widget.Widget",
        "Gadget",
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    assert report.unplanned == ()
    pyi = (root / "pkg/widget.pyi").read_text(encoding="utf-8")
    assert "class Gadget:" in pyi
    assert "self_ref: Gadget" in pyi
    assert "class Sub(Gadget):" in pyi
    assert "a: Gadget = Gadget," in pyi
    assert "*args: Gadget," in pyi
    assert "**kw: Gadget," in pyi
    assert ") -> Gadget: ..." in pyi
    assert "class ShadowClass:\n    Widget: int" in pyi
    assert "def shadowed_param(Widget: Gadget) -> Gadget:\n    return Widget" in pyi
    assert "def shadowed_local() -> Gadget:\n    Widget = 1\n    return Widget" in pyi
    assert "fn = lambda x=Gadget: x" in pyi
    assert "comp = [Gadget for _ in [1]]" in pyi
    assert "other.Widget" in pyi
    assert "fn(Widget=1)" in pyi


def test_stub_quoted_forward_refs_pep695_type_params_and_latin1(
    temp_repo: Path,
) -> None:
    root, store, updater = _index(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/widget.py": "class Widget:\n    pass\n",
        },
    )
    stub_source = (
        "# -*- coding: latin-1 -*-\n"
        "import typing as t\n"
        "from typing import Annotated as A, Literal as L, TypeAlias as TA\n"
        "from typing import Annotated, Literal, TypeAlias\n\n"
        "class Widget:\n"
        '    def clone(self) -> "Widget": ...\n\n'
        'label: str = "é"; peer: Widget\n'
        'note: str = "é"; quoted_peer: "Widget"\n'
        'items: "list[Widget | None]"\n'
        'nested: list["Widget"]\n'
        'alias: TypeAlias = "Widget"\n'
        'alias_short: TA = "Widget"\n'
        'alias_mod: t.TypeAlias = "Widget"\n'
        'lit: Literal["Widget"]\n'
        'lit_alias: L["Widget"]\n'
        'lit_mod: t.Literal["Widget"]\n'
        "lit_quoted: \"L['Widget']\"\n"
        'ann: Annotated[Widget, "Widget"]\n'
        'ann_alias: A[Widget, "Widget"]\n'
        'ann_mod: t.Annotated["Widget", "Widget"]\n'
        'default_str: str = "Widget"\n'
        'qualified_str: "other.Widget"\n\n'
        "def identity[Widget](x: Widget) -> Widget: ...\n"
        "def bounded[T: Widget](x: T) -> Widget: ...\n"
        "class Box[Widget]:\n"
        "    item: Widget\n"
        "type Alias[Widget] = list[Widget]\n"
        "type BoundAlias[T: Widget] = list[Widget]\n"
    )
    (root / "pkg/widget.pyi").write_bytes(stub_source.encode("latin-1"))

    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.widget.Widget",
        "Gadget",
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    assert report.unplanned == ()

    pyi = (root / "pkg/widget.pyi").read_bytes().decode("latin-1")
    assert "class Gadget:" in pyi
    assert 'def clone(self) -> "Gadget": ...' in pyi
    assert 'label: str = "é"; peer: Gadget' in pyi
    assert 'note: str = "é"; quoted_peer: "Gadget"' in pyi
    assert 'items: "list[Gadget | None]"' in pyi
    assert 'nested: list["Gadget"]' in pyi
    assert 'alias: TypeAlias = "Gadget"' in pyi
    assert 'alias_short: TA = "Gadget"' in pyi
    assert 'alias_mod: t.TypeAlias = "Gadget"' in pyi
    assert 'lit: Literal["Widget"]' in pyi
    assert 'lit_alias: L["Widget"]' in pyi
    assert 'lit_mod: t.Literal["Widget"]' in pyi
    assert "lit_quoted: \"L['Widget']\"" in pyi
    assert 'ann: Annotated[Gadget, "Widget"]' in pyi
    assert 'ann_alias: A[Gadget, "Widget"]' in pyi
    assert 'ann_mod: t.Annotated["Gadget", "Widget"]' in pyi
    assert 'default_str: str = "Widget"' in pyi
    assert 'qualified_str: "other.Widget"' in pyi
    assert "def identity[Widget](x: Widget) -> Widget: ..." in pyi
    assert "def bounded[T: Gadget](x: T) -> Gadget: ..." in pyi
    assert "class Box[Widget]:\n    item: Widget" in pyi
    assert "type Alias[Widget] = list[Widget]" in pyi
    assert "type BoundAlias[T: Gadget] = list[Gadget]" in pyi


def test_stub_refusals_for_ambiguous_typing_dynamic_all_nested_concat_and_collisions(
    temp_repo: Path,
) -> None:
    files = {
        "pkg/__init__.py": "",
        # 1. Ambiguous typing alias across branches after conditional.
        "pkg/amb.py": "class Widget:\n    pass\n",
        "pkg/amb.pyi": (
            "import sys\n"
            "from typing import Literal as L\n"
            "class Widget: ...\n"
            'if sys.platform == "win32":\n'
            "    L = list\n"
            "else:\n"
            "    from typing import Literal as L\n"
            'value: L["Widget"]\n'
        ),
        # 2. Nested quoted concatenated string `ref: "list['Wid' 'get']"`.
        "pkg/nested.py": "class Widget:\n    pass\n",
        "pkg/nested.pyi": ("class Widget: ...\nref: \"list['Wid' 'get']\"\n"),
        # 3. Dynamic `__all__ = ["Widget"] + []` with wildcard re-exporter refuses.
        "pkg/dynall_core.py": 'class Widget:\n    pass\n\n__all__ = ["Widget"] + []\n',
        "pkg/dynall_core.pyi": '__all__ = ["Widget"] + []\nclass Widget: ...\n',
        "pkg/dynall_api.py": "from .dynall_core import *\n",
        "pkg/dynall_api.pyi": "from .dynall_core import *\ndef get() -> Widget: ...\n",
        # 4. Private replacement `_assist` through wildcard without `__all__` refuses.
        "pkg/priv_core.py": "def helper() -> None:\n    pass\n",
        "pkg/priv_core.pyi": "def helper() -> None: ...\n",
        "pkg/priv_api.py": "from .priv_core import *\n__all__ = ['helper']\n",
        "pkg/priv_api.pyi": "from .priv_core import *\n__all__ = ['helper']\n",
        # 5. Stub-only declaration collision (`Widget` -> `Gadget` when `Gadget` exists only in `.pyi`).
        "pkg/scol.py": "class Widget:\n    pass\n",
        "pkg/scol.pyi": "class Widget: ...\nclass Gadget: ...\n",
        # 6. Re-export stub collision (`from .rcol_core import Widget as Widget` + `class Gadget: ...`).
        "pkg/rcol_core.py": "class Widget:\n    pass\n",
        "pkg/rcol_core.pyi": "class Widget: ...\n",
        "pkg/rcol_api.py": "from .rcol_core import Widget as Widget\n",
        "pkg/rcol_api.pyi": (
            "from .rcol_core import Widget as Widget\n"
            "class Gadget: ...\n"
            'def make() -> "Widget": ...\n'
        ),
    }
    root, store, updater = _index(temp_repo, files)

    with pytest.raises(RenameRefused, match="ambiguous typing alias"):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.pkg.amb.Widget",
            "Gadget",
            reingest=updater.reingest,
        )

    with pytest.raises(RenameRefused, match="concatenated"):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.pkg.nested.Widget",
            "Gadget",
            reingest=updater.reingest,
        )

    with pytest.raises(RenameRefused, match="non-static"):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.pkg.dynall_core.Widget",
            "Gadget",
            reingest=updater.reingest,
        )

    with pytest.raises(RenameRefused, match="private replacement"):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.pkg.priv_core.helper",
            "_assist",
            reingest=updater.reingest,
        )

    with pytest.raises(RenameRefused, match="collides"):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.pkg.scol.Widget",
            "Gadget",
            reingest=updater.reingest,
        )

    with pytest.raises(RenameRefused, match="collides"):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.pkg.rcol_core.Widget",
            "Gadget",
            reingest=updater.reingest,
        )
