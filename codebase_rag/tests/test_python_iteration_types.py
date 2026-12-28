"""Python comprehension and loop element provenance (#3157)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.test_rename_op import _index, _write


def _renders(tmp_path: Path, source: str) -> set[tuple[int, str, str]]:
    root = tmp_path / "project"
    _write(
        root,
        "models.py",
        """class Widget:
    def render(self): return 1
class Other:
    def render(self): return 2
""",
    )
    _write(root, "app.py", "from models import Widget, Other\n" + source)
    graph = _index(root, MagicMock())
    return {
        (p["line"], b.split(".")[-2], p["resolution"])
        for a, r, b, p in graph.edges
        if r == "CALLS"
        and a.startswith(graph.project + ".app.")
        and b.endswith(".render")
    }


@pytest.mark.parametrize(
    "annotation",
    [
        "list[Widget]",
        "List[Widget]",
        "typing.List[Widget]",
        "Sequence[Widget]",
        "collections.abc.Sequence[Widget]",
        "MutableSequence[Widget]",
        "Iterable[Widget]",
        "Iterator[Widget]",
        "Collection[Widget]",
        "tuple[Widget, ...]",
        "Tuple[Widget, ...]",
        "set[Widget]",
        "Set[Widget]",
        "frozenset[Widget]",
        "AbstractSet[Widget]",
        "deque[Widget]",
        "collections.deque[Widget]",
        "typing.Deque[Widget]",
        "Generator[Widget, None, None]",
    ],
)
def test_iterable_annotation(tmp_path: Path, annotation: str) -> None:
    assert _renders(
        tmp_path,
        f"""from __future__ import annotations
def show(ws: {annotation}):
    for w in ws: w.render()
""",
    ) == {(4, "Widget", "exact")}


def test_generator_and_all_comprehensions(tmp_path: Path) -> None:
    assert _renders(
        tmp_path,
        """class Batch:
    items: list[Widget]
    def collect(self):
        return tuple(w.render() for w in self.items)
def render_all(ws: list[Widget]):
    a = sum(w.render() for w in ws)
    b = [w.render() for w in ws]
    c = {w.render() for w in ws}
    d = {id(w): w.render() for w in ws}
""",
    ) == {(n, "Widget", "exact") for n in (5, 7, 8, 9, 10)}


def test_homogeneous_constructor_literals_only(tmp_path: Path) -> None:
    assert _renders(
        tmp_path,
        """class Batch:
    def __init__(self): self.items = [Widget(), Widget()]
    def collect(self):
        for w in self.items: w.render()
def show():
    items = [Widget(), Widget()]
    for x in items: x.render()
    more = (Other(), Other())
    for y in more: y.render()
    things = {Widget()}
    for z in things: z.render()
    mixed = [Other(), Widget()]
    for item in mixed: item.render()
""",
    ) == {
        (5, "Widget", "exact"),
        (8, "Widget", "exact"),
        (10, "Other", "exact"),
        (12, "Widget", "exact"),
    }


def test_opaque_and_heterogeneous_containers_are_not_the_element(
    tmp_path: Path,
) -> None:
    assert not _renders(
        tmp_path,
        """class Bag:
    def render(self): pass
def raw(ws: Bag):
    for w in ws: w.render()
def generic(ws: Bag[Widget]):
    for w in ws: w.render()
def mixed(ws: tuple[Widget, Other]):
    for w in ws: w.render()
""",
    )


def test_comprehension_targets_do_not_overwrite_each_other_or_a_parameter(
    tmp_path: Path,
) -> None:
    assert _renders(
        tmp_path,
        """def show(xs: list[Widget], ys: list[Other]):
    a = sum(w.render() for w in xs)
    b = sum(w.render() for w in ys)
def shadow(xs: list[Widget], w: Other):
    a = sum(w.render() for w in xs)
    w.render()
""",
    ) == {
        (3, "Widget", "exact"),
        (4, "Other", "exact"),
        (6, "Widget", "exact"),
        (7, "Other", "exact"),
    }


def test_nested_filters_and_shadowing_follow_clause_order(tmp_path: Path) -> None:
    assert _renders(
        tmp_path,
        """def show(xs: list[Widget], ys: list[Other]):
    return [
        [w.render() for w in ys
         if w.render()]
        for w in xs
        if w.render()
    ]
""",
    ) == {
        (4, "Other", "exact"),
        (5, "Other", "exact"),
        (7, "Widget", "exact"),
    }


def test_annotated_instance_field_and_typing_alias(tmp_path: Path) -> None:
    assert _renders(
        tmp_path,
        """import typing as t
class Batch:
    def __init__(self, values: t.Sequence[Widget]):
        self.items: t.List[Widget] = []
        self.values = values
    def render(self):
        for w in self.items: w.render()
        for x in self.values: x.render()
""",
    ) == {(8, "Widget", "exact"), (9, "Widget", "exact")}


def test_unknown_comprehension_target_hides_the_outer_receiver(tmp_path: Path) -> None:
    calls = _renders(
        tmp_path,
        """def render(items, w: Widget):
    total = sum(w.render() for w in items)
    return total + w.render()
""",
    )
    assert calls == {(4, "Widget", "exact")}


def test_container_methods_stay_external(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(
        root,
        "app.py",
        """from typing import List
class Widget: pass
class Other:
    def append(self, item): pass
class Batch:
    def __init__(self):
        self.items: List[Widget] = []
    def run(self):
        self.items.append(Widget())
        items = [Widget()]
        items.append(Widget())
""",
    )
    graph = _index(root, MagicMock())
    assert not any(
        rel == "CALLS" and dst.endswith(".Other.append")
        for _, rel, dst, _ in graph.edges
    )


def test_a_constructor_a_parameter_replaces_types_no_element(tmp_path: Path) -> None:
    assert not _renders(
        tmp_path,
        """def show(Widget):
    items = [Widget()]
    for item in items: item.render()
    for item in [Widget()]: item.render()
def outer(Widget):
    def inner():
        for item in [Widget()]: item.render()
    return inner
class Batch:
    def __init__(self, Widget): self.items = [Widget()]
    def run(self):
        for item in self.items: item.render()
""",
    )


def test_a_member_of_a_comprehension_target_follows_its_clause(tmp_path: Path) -> None:
    calls = _renders(
        tmp_path,
        """class Left:
    def __init__(self): self.child = Widget()
class Right:
    def __init__(self): self.child = Other()
def show(xs: list[Left], ys: list[Right], zs):
    a = sum(w.child.render() for w in xs)
    b = sum(w.child.render() for w in ys)
    c = sum(w.child.render() for w in zs)
""",
    )
    assert {call for call in calls if call[2] == "exact"} == {
        (7, "Widget", "exact"),
        (8, "Other", "exact"),
    }


@pytest.mark.parametrize(
    "imported",
    [
        "from custom import Sequence",
        "class Sequence:\n    pass",
    ],
)
def test_a_projects_own_container_is_not_the_standard_one(
    tmp_path: Path, imported: str
) -> None:
    root = tmp_path / "project"
    _write(
        root, "custom.py", "class Sequence:\n    def __iter__(self): return iter([])\n"
    )
    calls = _renders(
        tmp_path,
        f"""{imported}
import custom
def show(ws: Sequence[Widget], more: custom.Sequence[Widget]):
    for w in ws: w.render()
    for w in more: w.render()
""",
    )
    assert not {call for call in calls if call[2] == "exact"}


def test_joined_containers_keep_an_element_both_hold(tmp_path: Path) -> None:
    calls = _renders(
        tmp_path,
        """def show(unknown):
    left = [Widget()]
    right = [Other()]
    more = [Widget()]
    items = left + right
    a = [item.render() for item in items]
    same = left + more
    b = [one.render() for one in same]
    opened = left + unknown
    c = [two.render() for two in opened]
    twice = left * 2
    d = [three.render() for three in twice]
""",
    )
    assert {call for call in calls if call[2] == "exact"} == {
        (9, "Widget", "exact"),
        (13, "Widget", "exact"),
    }


def test_a_lambda_keeps_the_comprehension_targets_it_does_not_bind(
    tmp_path: Path,
) -> None:
    calls = _renders(
        tmp_path,
        """def show(xs: list[Widget], w: Other):
    return [lambda: w.render() for w in xs]
def hidden(xs: list[Widget]):
    return [lambda w: w.render() for w in xs]
def default(xs: list[Widget]):
    return [lambda n=1, *rest: w.render() for w in xs]
def unpacked(xs, w: Other):
    return [w.render() for _, w in xs]
def kept(xs: list[Widget], w: Other):
    return [lambda w=w: w.render() for w in xs], lambda w: w.render()
""",
    )
    assert {call for call in calls if call[2] == "exact"} == {
        (3, "Widget", "exact"),
        (7, "Widget", "exact"),
        (11, "Widget", "exact"),
    }
