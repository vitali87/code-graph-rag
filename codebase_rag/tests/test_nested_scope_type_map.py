"""A nested body's bindings belong to that body, not the function around it.

Issue #1922. `build_local_variable_type_map` collects assignments from the
whole subtree, so a name bound inside a nested def or class body was
recorded in the ENCLOSING function's map. An outer receiver of the same
name then resolved its method call by the inner binding's class.

Python's scoping makes the two bindings genuinely separate: `inner`'s `v`
is local to `inner` and cannot be the same object as `outer`'s. A class
body is the same for the enclosing function -- names bound there are
attributes of the class, reached as `Holder.v`, never as a bare `v` in the
function around it.

Asserted on the type map rather than on the edge, because the bare-name
fallback resolves an unbound receiver by method name and can pick the right
class by coincidence, which would make an edge-level assertion pass for
both the fixed and the broken engine.

`_traverse_single_pass` now filters the assignments it processes to the
analysed scope, which closes the leak for a bare name: that pass was the
only writer that could put one in the enclosing map. The attribute and
property passes that run after it write only `self.`-prefixed keys
(`_infer_instance_attributes_from_init` guards on `PY_SELF_PREFIX`, and
both property passes build their key with it), so they cannot produce the
bare `v` these tests assert on, and `_collect_local_aliases` already stops
at a nested def or class of its own accord.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

PROJECT = "proj"

_CLASSES = (
    "class Widget:\n    def render(self) -> int:\n        return 1\n\n"
    "class Banner:\n    def render(self) -> int:\n        return 2\n"
)
_HEADER = "from .engine import Widget, Banner\n\n"


def _functions(node: Node) -> Iterator[Node]:
    for child in node.children:
        if child.type == cs.TS_PY_FUNCTION_DEFINITION:
            yield child
        yield from _functions(child)


def _local_types_map(tmp_path: Path, body: str) -> dict[str, dict[str, str]]:
    repo = tmp_path / PROJECT
    repo.mkdir()
    (repo / "__init__.py").touch()
    (repo / "engine.py").write_text(_CLASSES)
    source = _HEADER + body
    (repo / "app.py").write_text(source)
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=_StatefulIngestor(), repo_path=repo, parsers=parsers, queries=queries
    )
    updater.run(force=True)
    tree = parsers[cs.SupportedLanguage.PYTHON].parse(source.encode())
    engine = updater.factory.type_inference.python_type_inference
    return {
        (
            fn.child_by_field_name("name").text or b""
        ).decode(): engine.build_local_variable_type_map(fn, f"{PROJECT}.app")
        for fn in _functions(tree.root_node)
    }


def test_nested_def_and_class_bindings_do_not_leak_outward(tmp_path: Path) -> None:
    maps = _local_types_map(
        tmp_path,
        "def outer_def(v) -> int:\n"
        "    def inner_def() -> int:\n"
        "        v = Banner()\n"
        "        return v.render()\n"
        "    return v.render()\n\n"
        "def outer_cls(v) -> int:\n"
        "    class Holder:\n"
        "        v = Banner()\n"
        "    return v.render()\n\n"
        "def own_binding() -> int:\n"
        "    v = Banner()\n"
        "    return v.render()\n",
    )
    assert "v" not in maps["outer_def"]
    assert maps["inner_def"]["v"] == "Banner"
    assert "v" not in maps["outer_cls"]
    assert maps["own_binding"]["v"] == "Banner"


def test_nonlocal_rebinds_outer_name_while_global_does_not(tmp_path: Path) -> None:
    maps = _local_types_map(
        tmp_path,
        "def with_nonlocal() -> int:\n"
        "    v = Widget()\n"
        "    def inner_nl() -> None:\n"
        "        nonlocal v\n"
        "        v = Banner()\n"
        "    inner_nl()\n"
        "    return v.render()\n\n"
        "def with_global(v) -> int:\n"
        "    def inner_gl() -> None:\n"
        "        global v\n"
        "        v = Banner()\n"
        "    inner_gl()\n"
        "    return v.render()\n",
    )
    assert maps["with_nonlocal"]["v"] == "Banner"
    assert "v" not in maps["with_global"]


def test_nonlocal_tuple_unpacking_binds_only_declared_names(tmp_path: Path) -> None:
    maps = _local_types_map(
        tmp_path,
        "def pair() -> tuple[Widget, Banner]:\n"
        "    return (Widget(), Banner())\n\n"
        "def all_nonlocal() -> int:\n"
        "    a = None\n"
        "    b = None\n"
        "    def inner_all() -> None:\n"
        "        nonlocal a, b\n"
        "        a, b = pair()\n"
        "    inner_all()\n"
        "    return b.render()\n\n"
        "def plain_nested(a, b) -> int:\n"
        "    def inner_plain() -> None:\n"
        "        a, b = pair()\n"
        "    inner_plain()\n"
        "    return b.render()\n\n"
        "def mixed_nonlocal() -> int:\n"
        "    a = None\n"
        "    def inner_mixed() -> None:\n"
        "        nonlocal a\n"
        "        a, b = pair()\n"
        "        return b\n"
        "    inner_mixed()\n"
        "    return a.render()\n",
    )
    assert maps["all_nonlocal"]["a"] == "Widget"
    assert maps["all_nonlocal"]["b"] == "Banner"
    assert "a" not in maps["plain_nested"]
    assert "b" not in maps["plain_nested"]
    assert maps["mixed_nonlocal"]["a"] == "Widget"
    assert "b" not in maps["mixed_nonlocal"]


def test_multilevel_nonlocal_targets_nearest_enclosing_binder(tmp_path: Path) -> None:
    maps = _local_types_map(
        tmp_path,
        "def outer_three() -> int:\n"
        "    v = Widget()\n"
        "    def middle_three() -> None:\n"
        "        v = Banner()\n"
        "        def inner_three() -> None:\n"
        "            nonlocal v\n"
        "            v = Splash()\n"
        "        inner_three()\n"
        "    middle_three()\n"
        "    return v.render()\n\n"
        "def outer_passthrough() -> int:\n"
        "    v = Widget()\n"
        "    def middle_pt() -> None:\n"
        "        def inner_pt() -> None:\n"
        "            nonlocal v\n"
        "            v = Banner()\n"
        "        inner_pt()\n"
        "    middle_pt()\n"
        "    return v.render()\n\n"
        "def outer_undeclared_deep() -> int:\n"
        "    v = Widget()\n"
        "    def middle_ud() -> None:\n"
        "        nonlocal v\n"
        "        def inner_ud() -> int:\n"
        "            v = Banner()\n"
        "            return v.render()\n"
        "        v.render()\n"
        "    return v.render()\n\n"
        "def outer_param_owner():\n"
        "    v = Widget()\n"
        "    def middle_po(v: Banner):\n"
        "        def inner_po():\n"
        "            nonlocal v\n"
        "            for v in [Banner()]:\n"
        "                pass\n"
        "        inner_po()\n"
        "    middle_po(Banner())\n"
        "    return v\n\n"
        "def outer_forwarding(v):\n"
        "    def middle_fw():\n"
        "        nonlocal v\n"
        "        v = unknown()\n"
        "        def inner_fw():\n"
        "            nonlocal v\n"
        "            v = Banner()\n"
        "        inner_fw()\n"
        "    middle_fw()\n"
        "    return v\n\n"
        "def outer_class_nl():\n"
        "    v = Widget()\n"
        "    def middle_cn():\n"
        "        v = Widget()\n"
        "        class Holder:\n"
        "            nonlocal v\n"
        "            v = Banner()\n"
        "        return v\n"
        "    middle_cn()\n"
        "    return v\n",
    )
    assert maps["outer_three"]["v"] == "Widget"
    assert maps["middle_three"]["v"] == "Splash"
    assert maps["outer_passthrough"]["v"] == "Banner"
    assert maps["outer_undeclared_deep"]["v"] == "Widget"
    assert maps["outer_param_owner"]["v"] == "Widget"
    assert maps["outer_forwarding"].get("v") == "Banner"
    assert maps["outer_class_nl"]["v"] == "Widget"


def test_nested_for_targets_honor_nonlocal_only(tmp_path: Path) -> None:
    maps = _local_types_map(
        tmp_path,
        "def outer_plain() -> int:\n"
        "    v = Widget()\n"
        "    def inner_plain() -> None:\n"
        "        for v in [Banner()]:\n"
        "            pass\n"
        "    return v.render()\n\n"
        "def outer_nl() -> int:\n"
        "    v = Widget()\n"
        "    def inner_nl() -> None:\n"
        "        nonlocal v\n"
        "        for v in [Banner()]:\n"
        "            pass\n"
        "    inner_nl()\n"
        "    return v.render()\n",
    )
    assert maps["outer_plain"]["v"] == "Widget"
    assert maps["outer_nl"]["v"] == "Banner"


def test_comprehension_variables_do_not_overwrite_outer_locals(tmp_path: Path) -> None:
    maps = _local_types_map(
        tmp_path,
        "def outer_shadow() -> int:\n"
        "    v = Widget()\n"
        "    xs = [v for v in [Banner()]]\n"
        "    return v.render()\n\n"
        "def outer_fresh() -> list[int]:\n"
        "    return [w.render() for w in [Banner()]]\n\n"
        "def outer_partial():\n"
        "    v = Widget()\n"
        "    return [(v, w.render()) for v in [Banner()] for w in [Banner()]]\n",
    )
    assert maps["outer_shadow"]["v"] == "Widget"
    assert maps["outer_fresh"]["w"] == "Banner"
    assert maps["outer_partial"]["v"] == "Widget"
    assert maps["outer_partial"].get("w") == "Banner"
