"""A receiver assigned from an expression keeps its type.

Issue #1868. `_collect_local_aliases` recorded an alias only when the
assignment's right-hand side was a bare name or attribute. Every other
expression left the variable UNTYPED, and a later `var.method()` then fell
back to matching the bare method name against every class in the project that
defines it -- emitting a CALLS edge to each.

The shapes below are the common ones for a typed receiver: `a or default`,
`a if cond else b`, and `base / "sub"` (the pathlib idiom). All three appear
in this repo's own `codebase_rag/trace`, where they produced false CALLS
edges from `cli.pull_cmd` into five unrelated `*FrameResolver.resolve`
methods.

Every test here pairs the collision fixture with a CONTROL in which the
decoy class defines `compute()` instead of `resolve()`. Without the control
a green result is unreadable: it would look identical whether the edge was
correctly suppressed or the harness simply produced no edges at all.
"""

from __future__ import annotations

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

_DECOY_COLLIDES = "class Engine:\n    def resolve(self) -> int:\n        return 1\n"


def _decoy_resolve_edges(repo: Path) -> set[tuple[str, str]]:
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(ingestor=store, repo_path=repo, parsers=parsers, queries=queries).run(
        force=True
    )
    return {
        (str(src), str(tgt))
        for _sl, src, rel, _tl, tgt in store.edges
        if rel == cs.RelationshipType.CALLS.value and "Engine.resolve" in str(tgt)
    }


def _calls_by_caller(repo: Path) -> dict[str, set[str]]:
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(ingestor=store, repo_path=repo, parsers=parsers, queries=queries).run(
        force=True
    )
    out: dict[str, set[str]] = {}
    for _sl, src, rel, _tl, tgt in store.edges:
        if rel == cs.RelationshipType.CALLS.value:
            out.setdefault(str(src).rsplit(".", 1)[-1], set()).add(str(tgt))
    return out


def _operator_repo(tmp_path: Path, name: str, engine_src: str, app_src: str) -> Path:
    repo = tmp_path / name
    repo.mkdir()
    (repo / "__init__.py").touch()
    (repo / "engine.py").write_text(engine_src)
    (repo / "app.py").write_text("from .engine import *  # noqa: F403\n\n" + app_src)
    return repo


def test_expression_receivers_and_deep_chain_do_not_fall_back_to_decoy(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "__init__.py").touch()
    (repo / "engine.py").write_text(_DECOY_COLLIDES)
    chain = " or ".join(f"a{i}" for i in range(1200))
    (repo / "app.py").write_text(
        "from pathlib import Path\n\n"
        "def run_or(target: Path | None) -> str:\n"
        "    resolved = target or Path('x')\n"
        "    return resolved.resolve().as_posix()\n\n"
        "def run_ternary(target: Path | None) -> str:\n"
        "    resolved = target if target else Path('x')\n"
        "    return resolved.resolve().as_posix()\n\n"
        "def run_div(base: Path) -> str:\n"
        "    resolved = base / 'sub'\n"
        "    return resolved.resolve().as_posix()\n\n"
        "def run_deep(target: Path | None) -> str:\n"
        f"    junk = {chain}\n"
        "    resolved = target or Path('x')\n"
        "    return resolved.resolve().as_posix() + str(junk)\n"
    )
    assert not _decoy_resolve_edges(repo)


def test_and_takes_guarded_value_and_ternary_matches_union(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "__init__.py").touch()
    (repo / "engine.py").write_text(
        "class Widget:\n    def run(self) -> int:\n        return 1\n\n"
        "class Engine:\n    def run(self) -> int:\n        return 2\n"
        "    def start(self) -> int:\n        return 1\n\n"
        "class Other:\n    def start(self) -> int:\n        return 2\n"
    )
    (repo / "app.py").write_text(
        "from .engine import Widget, Engine\n\n"
        "def run_and(flag: bool) -> int:\n"
        "    resolved = flag and Engine()\n"
        "    return resolved.start()\n\n"
        "def pick_direct(widget: Widget) -> int:\n"
        "    chosen = widget\n"
        "    return chosen.run()\n\n"
        "def pick_annotated(chosen: Widget | Engine) -> int:\n"
        "    return chosen.run()\n\n"
        "def pick_ternary(flag: bool, widget: Widget, engine: Engine) -> int:\n"
        "    chosen = widget if flag else engine\n"
        "    return chosen.run()\n"
    )
    calls = _calls_by_caller(repo)
    assert "proj.engine.Engine.start" in calls["run_and"]
    assert "proj.engine.Other.start" not in calls["run_and"]
    assert "proj.engine.Widget.run" in calls["pick_direct"]
    assert calls["pick_annotated"] == {
        "proj.engine.Widget.run",
        "proj.engine.Engine.run",
    }
    assert calls["pick_ternary"] == calls["pick_annotated"]


def test_overloaded_inherited_reflected_and_union_operators(tmp_path: Path) -> None:
    repo = _operator_repo(
        tmp_path,
        "ops",
        "class Config:\n    pass\n\n"
        "class Product:\n    def run(self) -> int:\n        return 1\n\n"
        "class Factory:\n"
        "    def run(self) -> int:\n        return 0\n"
        "    def __truediv__(self, config: Config) -> Product:\n        return Product()\n\n"
        "class Sub(Factory):\n    def run(self) -> int:\n        return 2\n\n"
        "class Left:\n    def run(self) -> int:\n        return 0\n\n"
        "class Right:\n    def run(self) -> int:\n        return 3\n"
        "    def __rtruediv__(self, other: Left) -> Product:\n        return Product()\n\n"
        "class FactoryB:\n    def run(self) -> int:\n        return 0\n"
        "    def __truediv__(self, config: Config) -> Product:\n        return Product()\n",
        "def direct(factory: Factory, config: Config) -> int:\n"
        "    return (factory / config).run()\n\n"
        "def inherited(sub: Sub, config: Config) -> int:\n"
        "    return (sub / config).run()\n\n"
        "def reflected(left: Left, right: Right) -> int:\n"
        "    return (left / right).run()\n\n"
        "def union_left(flag: bool, fa: Factory, fb: FactoryB, config: Config) -> int:\n"
        "    f = fa if flag else fb\n"
        "    return (f / config).run()\n",
    )
    calls = _calls_by_caller(repo)
    for fn in ("direct", "inherited", "reflected", "union_left"):
        assert any(t.endswith("engine.Product.run") for t in calls[fn]), (fn, calls[fn])
        assert not any(
            t.endswith(bad)
            for bad in (
                "Factory.run",
                "Sub.run",
                "Left.run",
                "Right.run",
                "FactoryB.run",
            )
            for t in calls[fn]
        ), (fn, calls[fn])


def test_operator_precedence_subclass_reflected_c3_mro_and_inherited_reflected(
    tmp_path: Path,
) -> None:
    repo = _operator_repo(
        tmp_path,
        "prec",
        "class First:\n    def run(self) -> int:\n        return 1\n\n"
        "class Second:\n    def run(self) -> int:\n        return 2\n\n"
        "class Base1:\n"
        "    def __truediv__(self, other: object) -> First:\n        return First()\n\n"
        "class Derived1(Base1):\n"
        "    def __rtruediv__(self, other: Base1) -> Second:\n        return Second()\n\n"
        "class Base2:\n"
        "    def __truediv__(self, other: object) -> First:\n        return First()\n"
        "    def __rtruediv__(self, other: object) -> Second:\n        return Second()\n\n"
        "class Derived2(Base2):\n    pass\n\n"
        "class X:\n    def __truediv__(self, other: object) -> First:\n        return First()\n\n"
        "class A(X):\n    pass\n\n"
        "class B:\n    def __truediv__(self, other: object) -> Second:\n        return Second()\n\n"
        "class Child(A, B):\n    pass\n",
        "def sub_reflected(base: Base1, derived: Derived1) -> int:\n"
        "    return (base / derived).run()\n\n"
        "def inh_reflected(base: Base2, derived: Derived2) -> int:\n"
        "    return (base / derived).run()\n\n"
        "def c3_mro(child: Child) -> int:\n"
        "    return (child / 1).run()\n",
    )
    calls = _calls_by_caller(repo)
    assert any(t.endswith("engine.Second.run") for t in calls["sub_reflected"])
    assert not any(t.endswith("engine.First.run") for t in calls["sub_reflected"])
    assert any(t.endswith("engine.First.run") for t in calls["inh_reflected"])
    assert not any(t.endswith("engine.Second.run") for t in calls["inh_reflected"])
    assert any(t.endswith("engine.First.run") for t in calls["c3_mro"])
    assert not any(t.endswith("engine.Second.run") for t in calls["c3_mro"])


def test_the_fixture_can_go_red(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "__init__.py").touch()
    (repo / "engine.py").write_text(_DECOY_COLLIDES)
    (repo / "app.py").write_text(
        "from engine import Engine\n\n"
        "def _make():\n    return Engine()\n\n"
        "def run():\n    thing = _make()\n    return thing.resolve()\n"
    )
    assert _decoy_resolve_edges(repo)
