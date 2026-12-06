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


def test_pyi_branches_property_decorators_ignores_transitive_and_aliased_all(
    temp_repo: Path,
) -> None:
    root, store, updater = _index(
        temp_repo,
        {
            ".cgrignore": "ignored_fixtures/\n",
            "ignored_fixtures/api.py": "x = 1\n",
            "ignored_fixtures/api.pyi": "from pkg.core import helper as helper\n",
            "pkg/__init__.py": "",
            "pkg/core.py": (
                "def helper(x):\n"
                "    return x\n\n"
                "class Box:\n"
                "    @property\n"
                "    def value(self):\n"
                "        return 1\n"
                "    @value.setter\n"
                "    def value(self, v):\n"
                "        pass\n"
            ),
            "pkg/core.pyi": (
                "import sys\n\n"
                "if sys.version_info >= (3, 12):\n"
                "    def helper(x: int) -> int: ...\n"
                "elif sys.version_info >= (3, 11):\n"
                "    def helper(x: int) -> int: ...\n"
                "else:\n"
                "    def helper(x: int) -> int: ...\n\n"
                "try:\n"
                "    pass\n"
                "except ImportError:\n"
                "    def helper(x: int) -> int: ...\n"
                "finally:\n"
                "    pass\n\n"
                "class Box:\n"
                "    @property\n"
                "    def value(self) -> int: ...\n"
                "    @value.setter\n"
                "    def value(self, v: int) -> None: ...\n"
            ),
            "pkg/other.py": "def helper(x):\n    return x\n",
            "pkg/api.py": "from .core import helper\n",
            "pkg/api.pyi": (
                "from .core import helper as helper\n__all__ = ['helper']\n"
            ),
            "pkg/public.py": "from .api import helper\n",
            "pkg/public.pyi": (
                "from .api import helper as helper\n__all__ = ['helper']\n"
            ),
            "pkg/aliased.py": "from .other import helper\n",
            "pkg/aliased.pyi": (
                "from .core import helper as stable\n"
                "from .other import helper as helper\n"
                "__all__ = ['stable', 'helper']\n"
            ),
        },
    )

    fn_report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.core.helper",
        "assist",
        reingest=updater.reingest,
    )
    assert fn_report.applied, fn_report.message

    # All if/elif/else/except branches in sibling stub updated.
    core_pyi = (root / "pkg/core.pyi").read_text(encoding="utf-8")
    assert "def helper(" not in core_pyi
    assert core_pyi.count("def assist(") == 4

    # Ignored directory stub must remain untouched.
    assert "from pkg.core import helper as helper" in (
        root / "ignored_fixtures/api.pyi"
    ).read_text(encoding="utf-8")

    # Transitive stub re-exports updated across api.pyi and public.pyi.
    assert "from .core import assist as assist" in (root / "pkg/api.pyi").read_text(
        encoding="utf-8"
    )
    assert "__all__ = ['assist']" in (root / "pkg/api.pyi").read_text(encoding="utf-8")
    assert "from .api import assist as assist" in (root / "pkg/public.pyi").read_text(
        encoding="utf-8"
    )
    assert "__all__ = ['assist']" in (root / "pkg/public.pyi").read_text(
        encoding="utf-8"
    )

    # Aliased stub keeps unrelated 'helper' in __all__ untouched.
    aliased_pyi = (root / "pkg/aliased.pyi").read_text(encoding="utf-8")
    assert "from .core import assist as stable" in aliased_pyi
    assert "from .other import helper as helper" in aliased_pyi
    assert "__all__ = ['stable', 'helper']" in aliased_pyi

    # Property @value.setter decorator in .pyi renamed alongside def value.
    prop_report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.core.Box.value",
        "amount",
        reingest=updater.reingest,
    )
    assert prop_report.applied, prop_report.message
    updated_core_pyi = (root / "pkg/core.pyi").read_text(encoding="utf-8")
    assert "@amount.setter" in updated_core_pyi
    assert "@value.setter" not in updated_core_pyi
    assert updated_core_pyi.count("def amount(") == 2


def test_competing_platform_branch_bridge_keeps_downstream_stub_export(
    temp_repo: Path,
) -> None:
    root, store, updater = _index(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/core.py": "def helper(x):\n    return x\n",
            "pkg/core.pyi": "def helper(x: int) -> int: ...\n",
            "pkg/other.py": "def helper(x):\n    return x\n",
            "pkg/bridge.py": "from .other import helper\n",
            "pkg/bridge.pyi": (
                "import sys\n"
                "if sys.platform == 'win32':\n"
                "    from .core import helper as helper\n"
                "else:\n"
                "    from .other import helper as helper\n"
                "__all__ = ['helper']\n"
            ),
            "pkg/downstream.py": "from .bridge import helper\n",
            "pkg/downstream.pyi": (
                "from .bridge import helper as helper\n__all__ = ['helper']\n"
            ),
        },
    )

    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.core.helper",
        "assist",
        reingest=updater.reingest,
    )
    assert report.applied, report.message

    bridge_pyi = (root / "pkg/bridge.pyi").read_text(encoding="utf-8")
    assert "from .core import assist as helper" in bridge_pyi
    assert "from .other import helper as helper" in bridge_pyi
    assert "__all__ = ['helper']" in bridge_pyi

    downstream_pyi = (root / "pkg/downstream.pyi").read_text(encoding="utf-8")
    assert "from .bridge import helper as helper" in downstream_pyi
    assert "__all__ = ['helper']" in downstream_pyi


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


def test_competing_unaliased_and_same_module_alias_preserve_local_binding(
    temp_repo: Path,
) -> None:
    root, store, updater = _index(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/core.py": (
                "def helper(x):\n    return x\n\ndef fallback(x):\n    return x\n"
            ),
            "pkg/core.pyi": (
                "def helper(x: int) -> int: ...\ndef fallback(x: int) -> int: ...\n"
            ),
            "pkg/other.py": "def helper(x):\n    return x\n",
            "pkg/unaliased_bridge.py": "from .other import helper\n",
            "pkg/unaliased_bridge.pyi": (
                "import sys\n"
                "if sys.platform == 'win32':\n"
                "    from .core import helper\n"
                "else:\n"
                "    from .other import helper as helper\n"
                "__all__ = ['helper']\n"
            ),
            "pkg/same_mod_bridge.py": "from .core import fallback as helper\n",
            "pkg/same_mod_bridge.pyi": (
                "import sys\n"
                "if sys.platform == 'win32':\n"
                "    from .core import helper as helper\n"
                "else:\n"
                "    from .core import fallback as helper\n"
                "__all__ = ['helper']\n"
            ),
        },
    )

    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.core.helper",
        "assist",
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    assert report.unplanned == ()

    unaliased = (root / "pkg/unaliased_bridge.pyi").read_text(encoding="utf-8")
    assert "from .core import assist as helper" in unaliased
    assert "from .other import helper as helper" in unaliased
    assert "__all__ = ['helper']" in unaliased

    same_mod = (root / "pkg/same_mod_bridge.pyi").read_text(encoding="utf-8")
    assert "from .core import assist as helper" in same_mod
    assert "from .core import fallback as helper" in same_mod
    assert "__all__ = ['helper']" in same_mod


def test_scoped_typing_alias_pep695_default_and_concatenated_strings(
    temp_repo: Path,
) -> None:
    root, store, updater = _index(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/widget.py": (
                "class Widget:\n    pass\n\nclass WidgetSuffix:\n    pass\n"
            ),
            "pkg/widget.pyi": (
                "from typing import Literal as L\n\n"
                "class Widget:\n    pass\n\n"
                "class WidgetSuffix:\n    pass\n\n"
                'top_lit: L["Widget"]\n'
                'joined_other: "Widget" "Suffix"\n'
                'joined_same: "list[" "Widget" "]"\n\n'
                "class LocalRebind:\n"
                "    L = list\n"
                '    peer: L["Widget"]\n\n'
                "def with_default[Widget](\n"
                "    x: Widget, factory: type[object] = Widget\n"
                ") -> Widget: ...\n"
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
    pyi = (root / "pkg/widget.pyi").read_text(encoding="utf-8")
    assert 'top_lit: L["Widget"]' in pyi
    assert 'joined_other: "Widget" "Suffix"' in pyi
    assert 'joined_same: "list[" "Gadget" "]"' in pyi
    assert '    L = list\n    peer: L["Gadget"]' in pyi
    assert (
        "def with_default[Widget](\n"
        "    x: Widget, factory: type[object] = Gadget\n"
        ") -> Widget: ..."
    ) in pyi


def test_stub_capture_and_cross_fragment_string_refuse_and_wildcard_updates_all(
    temp_repo: Path,
) -> None:
    root, store, updater = _index(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/cap.py": "class Widget:\n    pass\n",
            "pkg/cap.pyi": (
                'class Widget:\n    pass\n\ndef make[Gadget](x: Gadget) -> "Widget": ...\n'
            ),
            "pkg/split.py": "class Token:\n    pass\n",
            "pkg/split.pyi": 'class Token:\n    pass\n\nref: "Tok" "en"\n',
            "pkg/dyn.py": "def helper(x):\n    return x\n",
            "pkg/dyn.pyi": "def __getattr__(name: str) -> object: ...\n",
            "pkg/star_core.py": "def helper(x):\n    return x\n",
            "pkg/star_core.pyi": "def helper(x: int) -> int: ...\n",
            "pkg/star_pub.py": "from .star_core import *\n__all__ = ['helper']\n",
            "pkg/star_pub.pyi": "from .star_core import *\n__all__ = ['helper']\n",
        },
    )

    # Type parameter `Gadget` would capture `-> "Widget"` -> refuse.
    with pytest.raises(RenameRefused, match="captured"):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.pkg.cap.Widget",
            "Gadget",
            reingest=updater.reingest,
        )
    # Non-capturing replacement succeeds cleanly.
    cap_ok = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.cap.Widget",
        "Gizmo",
        reingest=updater.reingest,
    )
    assert cap_ok.applied, cap_ok.message
    assert 'def make[Gadget](x: Gadget) -> "Gizmo": ...' in (
        root / "pkg/cap.pyi"
    ).read_text(encoding="utf-8")

    # Cross-fragment concatenated string `"Tok" "en"` refuses cleanly.
    with pytest.raises(RenameRefused, match="concatenated"):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.pkg.split.Token",
            "Item",
            reingest=updater.reingest,
        )

    # Unmatched sibling `__getattr__` stub refuses even with allow_heuristic=True.
    for heuristic in (False, True):
        with pytest.raises(RenameRefused, match="pkg/dyn.pyi"):
            rename(
                root,
                store.fetch_all,
                PROJECT,
                f"{PROJECT}.pkg.dyn.helper",
                "assist",
                allow_heuristic=heuristic,
                reingest=updater.reingest,
            )

    # Wildcard re-export stub updates `__all__` cleanly.
    star_ok = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.star_core.helper",
        "assist",
        reingest=updater.reingest,
    )
    assert star_ok.applied, star_ok.message
    assert "__all__ = ['assist']" in (root / "pkg/star_pub.pyi").read_text(
        encoding="utf-8"
    )


def test_plain_typing_import_branch_isolation_and_wildcard_export_boundaries(
    temp_repo: Path,
) -> None:
    files = {
        "pkg/__init__.py": "",
        # Plain `import typing` + branch-local rebinding + class shadowing.
        "pkg/mod.py": "class Widget:\n    pass\n",
        "pkg/mod.pyi": (
            "import sys\n"
            "import typing\n"
            "from typing import Literal as L, TypeAlias as TA\n\n"
            "class Widget: ...\n"
            'PlainLit = typing.Literal["Widget"]\n'
            'PlainAlias: typing.TypeAlias = "Widget"\n'
            'if sys.platform == "win32":\n'
            "    L = list\n"
            '    win_val: L["Widget"]\n'
            "else:\n"
            '    posix_val: L["Widget"]\n'
            "class Box:\n"
            "    class L[T]: ...\n"
            '    peer: L["Widget"]\n'
            "class Config:\n"
            '    TA = typing.Literal["Widget"]\n'
            '    tag: TA = "Widget"\n'
        ),
        # Wildcard import where core excludes `helper` from `__all__` and other exports it.
        "pkg/ex_core.py": "def helper() -> None:\n    pass\n\ndef pub() -> None:\n    pass\n",
        "pkg/ex_core.pyi": '__all__ = ["pub"]\ndef helper() -> None: ...\ndef pub() -> None: ...\n',
        "pkg/ex_other.py": "def helper() -> None:\n    pass\n",
        "pkg/ex_other.pyi": "def helper() -> None: ...\n",
        "pkg/ex_bridge.py": "from .ex_core import *\nfrom .ex_other import *\n__all__ = ['helper']\n",
        "pkg/ex_bridge.pyi": "from .ex_core import *\nfrom .ex_other import *\n__all__ = ['helper']\nx = helper\n",
        "pkg/ex_down.py": "from .ex_bridge import helper\n",
        "pkg/ex_down.pyi": "from .ex_bridge import helper\n",
        # Competing wildcard where both core and other export `run`.
        "pkg/cw_core.py": "def run() -> None:\n    pass\n",
        "pkg/cw_core.pyi": "def run() -> None: ...\n",
        "pkg/cw_other.py": "def run() -> None:\n    pass\n",
        "pkg/cw_other.pyi": "def run() -> None: ...\n",
        "pkg/cw_bridge.py": "from .cw_core import *\nfrom .cw_other import *\n__all__ = ['run']\n",
        "pkg/cw_bridge.pyi": "from .cw_core import *\nfrom .cw_other import *\n__all__ = ['run']\n",
    }
    root, store, updater = _index(temp_repo, files)

    mod_rep = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.mod.Widget",
        "Gadget",
        reingest=updater.reingest,
    )
    assert mod_rep.applied, mod_rep.message
    mod_pyi = (root / "pkg/mod.pyi").read_text(encoding="utf-8")
    assert 'PlainLit = typing.Literal["Widget"]' in mod_pyi
    assert 'PlainAlias: typing.TypeAlias = "Gadget"' in mod_pyi
    assert 'win_val: L["Gadget"]' in mod_pyi
    assert 'posix_val: L["Widget"]' in mod_pyi
    assert 'peer: L["Gadget"]' in mod_pyi
    assert 'TA = typing.Literal["Widget"]' in mod_pyi
    assert 'tag: TA = "Widget"' in mod_pyi

    ex_rep = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.ex_core.helper",
        "assist",
        reingest=updater.reingest,
    )
    assert ex_rep.applied, ex_rep.message
    assert "def assist() -> None: ..." in (root / "pkg/ex_core.pyi").read_text(
        encoding="utf-8"
    )
    assert "__all__ = ['helper']\nx = helper\n" in (
        root / "pkg/ex_bridge.pyi"
    ).read_text(encoding="utf-8")
    assert "from .ex_bridge import helper\n" in (root / "pkg/ex_down.pyi").read_text(
        encoding="utf-8"
    )

    cw_rep = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.cw_core.run",
        "execute",
        reingest=updater.reingest,
    )
    assert cw_rep.applied, cw_rep.message
    assert "def execute() -> None: ..." in (root / "pkg/cw_core.pyi").read_text(
        encoding="utf-8"
    )
    assert "__all__ = ['run']\n" in (root / "pkg/cw_bridge.pyi").read_text(
        encoding="utf-8"
    )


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


def test_private_helper_omitted_from_public_only_stub_renames_cleanly(
    temp_repo: Path,
) -> None:
    files = {
        "pkg/__init__.py": "",
        "pkg/pub.py": (
            "def _helper(x: int) -> int:\n"
            "    return x + 1\n\n"
            "def public(x: int) -> int:\n"
            "    return _helper(x)\n\n"
            "class Service:\n"
            "    def _step(self) -> int:\n"
            "        return 1\n"
            "    def run(self) -> int:\n"
            "        return self._step()\n"
        ),
        "pkg/pub.pyi": (
            "def public(x: int) -> int: ...\n"
            "class Service:\n"
            "    def run(self) -> int: ...\n"
        ),
    }
    root, store, updater = _index(temp_repo, files)

    fn_rep = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.pub._helper",
        "_assist",
        reingest=updater.reingest,
    )
    assert fn_rep.applied, fn_rep.message
    pub_py = (root / "pkg/pub.py").read_text(encoding="utf-8")
    assert "def _assist(x: int) -> int:" in pub_py
    assert "return _assist(x)" in pub_py
    assert (root / "pkg/pub.pyi").read_text(encoding="utf-8") == files["pkg/pub.pyi"]

    m_rep = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.pub.Service._step",
        "_advance",
        reingest=updater.reingest,
    )
    assert m_rep.applied, m_rep.message
    pub_py = (root / "pkg/pub.py").read_text(encoding="utf-8")
    assert "def _advance(self) -> int:" in pub_py
    assert "return self._advance()" in pub_py

    # If the stub DOES bind `_helper` via an annotated assignment (not `def`),
    # it is NOT omitted and must refuse rather than leaving the stale stub binding.
    bound_files = {
        "pkg/__init__.py": "",
        "pkg/ann.py": (
            "def _helper(x: int) -> int:\n    return x\n\n"
            "class Svc:\n    def _step(self) -> int:\n        return 1\n"
        ),
        "pkg/ann.pyi": (
            "from typing import Callable\n"
            "_helper: Callable[[int], int]\n"
            "class Svc:\n"
            "    _step: Callable[[], int]\n"
        ),
    }
    sub = temp_repo / "ann_sub"
    sub.mkdir()
    root2, store2, updater2 = _index(sub, bound_files)
    with pytest.raises(RenameRefused, match="pkg/ann.pyi"):
        rename(
            root2,
            store2.fetch_all,
            PROJECT,
            f"{PROJECT}.pkg.ann._helper",
            "_assist",
            reingest=updater2.reingest,
        )
    with pytest.raises(RenameRefused, match="pkg/ann.pyi"):
        rename(
            root2,
            store2.fetch_all,
            PROJECT,
            f"{PROJECT}.pkg.ann.Svc._step",
            "_advance",
            reingest=updater2.reingest,
        )
