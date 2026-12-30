# The JS/TS re-export walk takes a walk a cycle cut again wherever the path
# answers each of its questions the same: it holds every step the walk met
# and none the walk entered (review on #4012). Before, a cut walk was walked
# again wherever it was reached, and every answer must stay as it was. That
# walk is kept here as the oracle: the two must give the same answer to every
# lookup of many small barrel graphs with `export *` cycles, namespaces, local
# bindings, private declarations and ambiguous names.
from __future__ import annotations

import random
import tracemalloc
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.parsers.js_ts.reexports import (
    JsExport,
    JsNamespaceExport,
    follow_js_reexports,
    js_ts_module_qn,
)
from codebase_rag.tests.time_bounds import cpu_time
from codebase_rag.types_defs import NodeType

_NAMES = ("X", "Y", cs.TS_EXPORT_DEFAULT)
_BINDINGS = ("b0", "b1")
_NAMESPACE = "ns"
_SEEDS = range(16)
_GRAPHS_PER_SEED = 250


def _stars(*modules: str) -> dict[str, str]:
    return {f"{cs.IMPORTED_NAME_WILDCARD}{module}": module for module in modules}


def _follow(
    qn: str,
    imports: dict[str, dict[str, str]],
    defined: tuple[str, ...],
    exports: dict[str, dict[str, JsExport]] | None = None,
) -> str:
    registry = FunctionRegistryTrie()
    for definition in defined:
        registry[definition] = NodeType.CLASS
    modules = (
        set(imports)
        | set(exports or {})
        | {definition.rpartition(cs.SEPARATOR_DOT)[0] for definition in defined}
    )
    paths = {module: Path(f"{module}.ts") for module in modules}
    return follow_js_reexports(qn, imports, exports or {}, paths, registry)


def test_star_export_keeps_resolved_local_alias_terminal() -> None:
    registry = FunctionRegistryTrie()
    registry["p.a.Item"] = NodeType.CLASS
    registry["p.b.Other"] = NodeType.CLASS
    paths = {qn: Path(f"{qn}.ts") for qn in ("p.index", "p.a", "p.b")}
    imports = {"p.index": _stars("p.a")}
    exports = {
        "p.a": {
            "Alias": JsExport("p.a.Item", local=True),
            "Item": JsExport("p.b.Other", local=False),
        }
    }
    args = ("p.index.Alias", imports, exports, paths, registry)
    assert follow_js_reexports(*args) == "p.a.Item"
    assert follow_js_reexports(*args, require_exported=True) == "p.a.Item"


def test_a_barrel_of_missing_files_is_walked_once() -> None:
    # `export * from "./generated/a"` of files that are not checked in: each
    # was looked up as a namespace of the barrel, which asked every other.
    missing = [f"p.src.m{i}" for i in range(8)]
    barrel = _stars(*missing, "p.src.real")
    imports = {"p.src": barrel}
    with cpu_time() as spent:
        found = _follow("p.src.Found", imports, ("p.src.real.Found",))
        other = _follow("p.src.Other", imports, ("p.src.real.Found",))
        assert spent() < 2
    assert (found, other) == ("p.src.real.Found", "p.src.Other")


def test_a_starred_name_that_is_no_file_is_no_namespace() -> None:
    # `export * from "./ops"` without such a file reads nothing, whatever
    # namespace the barrel exports as `ops`.
    imports = {"p.lib": _stars("p.lib.ops")}
    exports = {"p.lib": {"ops": JsNamespaceExport("p.math", local=False)}}
    args = (imports, ("p.math.add",), exports)
    assert _follow("p.lib.ops.add", *args) == "p.math.add"
    assert _follow("p.lib.add", *args) == "p.lib.add"


def test_require_exported_rejects_script_globals_while_non_strict_keeps_them() -> None:
    registry = FunctionRegistryTrie()
    registry["p.script.Secret"] = NodeType.CLASS
    paths = {qn: Path(f"{qn}.js") for qn in ("p.index", "p.script")}
    imports = {"p.index": _stars("p.script")}
    assert follow_js_reexports("p.script.Secret", imports, {}, paths, registry) == (
        "p.script.Secret"
    )
    assert follow_js_reexports("p.index.Secret", imports, {}, paths, registry) == (
        "p.script.Secret"
    )
    assert (
        follow_js_reexports(
            "p.script.Secret", imports, {}, paths, registry, require_exported=True
        )
        == ""
    )
    assert (
        follow_js_reexports(
            "p.index.Secret", imports, {}, paths, registry, require_exported=True
        )
        == ""
    )


class TestCutWalkStorage:
    def test_a_long_cycle_keeps_one_copy_of_its_steps(self) -> None:
        # `m0` re-exports `m1.X`, and so on round to `m0`: every step is cut
        # by the cycle. Each kept a copy of the steps after it, so one lookup
        # held the square of the ring's length: about 256 MiB for 3,000
        # modules (review on #4017). One shared copy holds a few MiB.
        size = 3000
        exports = {
            f"m{at}": {"X": JsExport(f"m{(at + 1) % size}.X", local=False)}
            for at in range(size)
        }
        paths = {module: Path(f"{module}.ts") for module in exports}
        tracemalloc.start()
        try:
            found = follow_js_reexports(
                "m0.X", {}, exports, paths, FunctionRegistryTrie()
            )
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert found == "m0.X"
        assert peak < 32 * 2**20

    def test_a_chain_meeting_another_step_at_each_step_stays_in_budget(
        self,
    ) -> None:
        # `a0` re-exports `a1.X`, and so on to the last, which re-exports
        # `b.X`, and `b` has `export *` from every `a`: each step of the chain
        # meets another, so each cut walk kept its own set of what it met,
        # about 129 MiB for one lookup (review on #4017). Past the budget the
        # walk keeps no cut walk, and still answers as the walk before did.
        size = 2000
        exports = {
            f"a{at}": {"X": JsExport(f"a{at + 1}.X", local=False)}
            for at in range(size - 1)
        }
        exports[f"a{size - 1}"] = {"X": JsExport("b.X", local=False)}
        imports = {"b": _stars(*exports)}
        paths = {module: Path(f"{module}.ts") for module in (*exports, "b")}
        graph = _Graph(imports, exports, paths, FunctionRegistryTrie(), [])
        tracemalloc.start()
        try:
            found = follow_js_reexports("a0.X", imports, exports, paths, graph.registry)
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert found == _oracle(graph, "a0.X")
        assert peak < 32 * 2**20


def test_namespace_member_and_named_export_enter_the_same_cycle() -> None:
    exports: dict[str, dict[str, JsExport]] = {
        "p.index": {"ns": JsNamespaceExport("p.a", local=False)},
        "p.a": {"X": JsExport("p.b.X", local=False)},
        "p.b": {"X": JsExport("p.a.X", local=False)},
    }
    assert _follow("p.index.ns.X", {}, (), exports) == "p.a.X"
    assert _follow("p.a.X", {}, (), exports) == "p.a.X"


class TestCutWalkReuse:
    # Each case gives a different answer when the walk takes a cut walk again
    # without the check it names.

    def test_a_cut_walk_is_not_taken_again_from_a_step_it_entered(self) -> None:
        # From `index`, `a` meets itself through `b` and ends ambiguous
        # between `c.X` and `d.X`. Reached from `b`, `a` meets `b` instead and
        # ends at `d.X`, so `b` is ambiguous too and `index` exports nothing.
        # Taken again there, `a` would leave `b` with `c.X` alone to export.
        imports = {
            "p.index": _stars("p.a", "p.b"),
            "p.a": _stars("p.b", "p.d"),
            "p.b": _stars("p.a", "p.c"),
        }
        assert _follow("p.index.X", imports, ("p.c.X", "p.d.X")) == "p.index.X"

    def test_a_cut_walk_is_not_taken_again_once_a_step_it_met_left_the_path(
        self,
    ) -> None:
        # Under `a`, `s` meets `a` and ends at `d.X`. Reached from `index`,
        # `s` walks `a`, which ends at `e.X`, so `s` is ambiguous and `index`
        # exports nothing. Taken again there, `s` would end at `d.X`.
        imports = {
            "p.index": _stars("p.a", "p.s"),
            "p.a": _stars("p.s", "p.e"),
            "p.s": _stars("p.a", "p.d"),
        }
        assert _follow("p.index.X", imports, ("p.d.X", "p.e.X")) == "p.index.X"

    def test_a_walk_that_took_a_cut_walk_again_entered_its_steps_too(
        self,
    ) -> None:
        # Under `lib`, `s` meets `lib` and ends at `z.Y`, and `b` takes that
        # walk again. Reached from `entry`, `a` walks `s`, which walks `lib`,
        # where `b` meets `s` on the path and ends nowhere: `lib` ends at
        # `d.Y`, so `s`, `a` and `entry` are ambiguous. Kept as if it had not
        # entered `s`, `b` would end at `z.Y` again, and so would `entry`.
        imports = {
            "p.entry": _stars("p.lib", "p.a"),
            "p.lib": _stars("p.a", "p.b", "p.d"),
            "p.a": _stars("p.s"),
            "p.b": _stars("p.s"),
            "p.s": _stars("p.z", "p.lib"),
        }
        assert _follow("p.entry.Y", imports, ("p.z.Y", "p.d.Y")) == "p.entry.Y"

    def test_each_step_of_a_chain_keeps_the_earlier_steps_it_met(self) -> None:
        # `impl` exports `default` as its binding `X`, which it imports from
        # `mid.Y`, so the chain from `mid.Y` through `impl.default` and
        # `impl.X` leads back to its own first step, which the later two met.
        # Reached from `side` with `mid.Y` off the path, they walk it again
        # and end at `impl.default`. Kept with only what the whole chain met,
        # they would end at `mid.Y`, and `mid.X` would export nothing.
        imports = {
            "p.mid": _stars("p.impl"),
            "p.impl": {"X": "p.mid.Y"},
            "p.side": _stars("p.mid", "p.impl"),
        }
        exports = {
            "p.impl": {
                "X": JsExport("p.side.Y", local=False),
                "Y": JsExport("p.impl.default", local=True),
                cs.TS_EXPORT_DEFAULT: JsExport("p.impl.X", local=True),
            }
        }
        assert (
            _follow("p.mid.X", imports, ("p.impl.default",), exports)
            == "p.impl.default"
        )


class _OracleStep(NamedTuple):
    qn: str
    local: bool
    module: bool = False


class _OracleWalk:
    """`_ReexportWalk` before it took cut walks again (main at e5d3e0bb8).

    `settle_cut` remembers a cut walk as if nothing cut it, wherever it is
    reached again, which is wrong: the graphs must tell it apart.
    """

    def __init__(self, graph: _Graph, *, settle_cut: bool = False) -> None:
        self._imports = graph.imports
        self._exports = graph.exports
        self._modules = graph.paths
        self._registry = graph.registry
        self._settle_cut = settle_cut
        self._path: set[_OracleStep] = set()
        self._settled: dict[_OracleStep, str] = {}

    def follow(self, qn: str) -> tuple[str, bool]:
        step = _OracleStep(qn, local=False)
        entered: list[_OracleStep] = []
        cut = False
        while step.qn not in self._registry or (
            not step.local and self._exported_as_another(step.qn)
        ):
            if step in self._settled:
                step = _OracleStep(self._settled[step], local=False)
                break
            if step in self._path:
                cut = True
                break
            self._path.add(step)
            entered.append(step)
            following, star_cut = self._next(step)
            cut = cut or star_cut
            if following is None:
                break
            step = following
            if step.module:
                break
        self._path.difference_update(entered)
        if not cut or self._settle_cut:
            self._settled.update(dict.fromkeys(entered, step.qn))
        return step.qn, cut

    def _exported_as_another(self, qn: str) -> bool:
        module_qn, separator, name = qn.rpartition(cs.SEPARATOR_DOT)
        barrel = js_ts_module_qn(module_qn, self._modules) if separator else None
        if barrel is None:
            return False
        export = self._exports.get(barrel, {}).get(name)
        return export is not None and export.target != qn

    def _next(self, step: _OracleStep) -> tuple[_OracleStep | None, bool]:
        if step.local:
            return self._binding(step.qn), False
        return self._export(step.qn)

    def _export(self, qn: str) -> tuple[_OracleStep | None, bool]:
        module_qn, separator, name = qn.rpartition(cs.SEPARATOR_DOT)
        if not separator:
            return None, False
        barrel = js_ts_module_qn(module_qn, self._modules)
        if barrel is None:
            namespace, cut = self.follow(module_qn)
            if (
                namespace == module_qn
                or js_ts_module_qn(namespace, self._modules) is None
            ):
                return None, cut
            return (
                _OracleStep(f"{namespace}{cs.SEPARATOR_DOT}{name}", local=False),
                cut,
            )
        if (export := self._exports.get(barrel, {}).get(name)) is not None:
            return (
                _OracleStep(
                    export.target,
                    export.local,
                    module=isinstance(export, JsNamespaceExport),
                ),
                False,
            )
        if name == cs.TS_EXPORT_DEFAULT:
            return None, False
        star, cut = self._star_source(barrel, name)
        if star is None:
            return None, cut
        is_module = star in self._modules
        return _OracleStep(star, local=not is_module, module=is_module), cut

    def _binding(self, qn: str) -> _OracleStep | None:
        module_qn, _separator, name = qn.rpartition(cs.SEPARATOR_DOT)
        imported = self._imports.get(module_qn, {}).get(name)
        return _OracleStep(imported, local=False) if imported is not None else None

    def _star_source(self, barrel: str, name: str) -> tuple[str | None, bool]:
        reached: set[str] = set()
        cut = False
        for key, source in self._imports.get(barrel, {}).items():
            if not key.startswith(cs.IMPORTED_NAME_WILDCARD):
                continue
            exported = f"{source}{cs.SEPARATOR_DOT}{name}"
            target, branch_cut = self.follow(exported)
            cut = cut or branch_cut
            if (
                target in self._registry
                and not self._registry.is_module_private(target)
            ) or (
                target != exported and js_ts_module_qn(target, self._modules) == target
            ):
                reached.add(target)
        return (reached.pop() if len(reached) == 1 else None), cut


class _Graph(NamedTuple):
    imports: dict[str, dict[str, str]]
    exports: dict[str, dict[str, JsExport]]
    paths: dict[str, Path]
    registry: FunctionRegistryTrie
    lookups: list[str]


def _random_imports(
    rng: random.Random, modules: list[str], star_odds: float
) -> dict[str, str]:
    mapping = _stars(*(module for module in modules if rng.random() < star_odds))
    for name in (*_NAMES, *_BINDINGS):
        if rng.random() < 0.15:
            mapping[name] = (
                f"{rng.choice(modules)}{cs.SEPARATOR_DOT}{rng.choice(_NAMES)}"
            )
    return mapping


def _random_exports(
    rng: random.Random, modules: list[str], file_qn: str
) -> dict[str, JsExport]:
    # Re-exports of another module's name, exports of the file's own
    # bindings (some of which it imports, some of which name another
    # registered local), and namespaces.
    table: dict[str, JsExport] = {}
    for name in (*_NAMES, _NAMESPACE):
        roll = rng.random()
        if roll < 0.12:
            source = f"{rng.choice(modules)}{cs.SEPARATOR_DOT}{rng.choice(_NAMES)}"
            table[name] = JsExport(source, local=False)
        elif roll < 0.22:
            binding = rng.choice((*_NAMES, *_BINDINGS))
            table[name] = JsExport(f"{file_qn}{cs.SEPARATOR_DOT}{binding}", local=True)
        elif roll < 0.3 or (name == _NAMESPACE and roll < 0.6):
            table[name] = JsNamespaceExport(rng.choice(modules), local=False)
    return table


def _random_definitions(
    rng: random.Random, registry: FunctionRegistryTrie, file_qn: str
) -> None:
    for name in (*_NAMES, _BINDINGS[0]):
        if rng.random() < 0.35:
            qn = f"{file_qn}{cs.SEPARATOR_DOT}{name}"
            registry[qn] = NodeType.CLASS
            if rng.random() < 0.2:
                registry.mark_module_private(qn)


def _lookups(rng: random.Random, files: dict[str, str]) -> list[str]:
    # Each module's names through its specifier and its file, a member of a
    # namespace it exports, and the module itself.
    lookups: list[str] = []
    for module, file_qn in files.items():
        for name in (*_NAMES, _NAMESPACE):
            lookups.extend(
                dict.fromkeys(
                    (
                        f"{module}{cs.SEPARATOR_DOT}{name}",
                        f"{file_qn}{cs.SEPARATOR_DOT}{name}",
                    )
                )
            )
        member = rng.choice(_NAMES)
        lookups.append(
            f"{module}{cs.SEPARATOR_DOT}{_NAMESPACE}{cs.SEPARATOR_DOT}{member}"
        )
        lookups.append(module)
    return lookups


def _random_graph(rng: random.Random) -> _Graph:
    # Two to six modules, a fifth of them directories whose `index` file the
    # specifier names, each starring any module (itself included) at one of
    # three densities, so cycles are common.
    modules = [f"p.m{number}" for number in range(rng.randint(2, 6))]
    files = {
        module: (
            f"{module}{cs.SEPARATOR_DOT}{cs.JS_INDEX_STEM}"
            if rng.random() < 0.2
            else module
        )
        for module in modules
    }
    star_odds = rng.choice((0.2, 0.4, 0.6))
    imports: dict[str, dict[str, str]] = {}
    exports: dict[str, dict[str, JsExport]] = {}
    registry = FunctionRegistryTrie()
    for file_qn in files.values():
        if mapping := _random_imports(rng, modules, star_odds):
            imports[file_qn] = mapping
        if table := _random_exports(rng, modules, file_qn):
            exports[file_qn] = table
        _random_definitions(rng, registry, file_qn)
    paths = {file_qn: Path(f"{file_qn}.ts") for file_qn in files.values()}
    return _Graph(imports, exports, paths, registry, _lookups(rng, files))


def _graphs(seed: int) -> list[_Graph]:
    rng = random.Random(seed)
    return [_random_graph(rng) for _ in range(_GRAPHS_PER_SEED)]


def _oracle(graph: _Graph, qn: str, *, settle_cut: bool = False) -> str:
    return _OracleWalk(graph, settle_cut=settle_cut).follow(qn)[0]


class TestCutWalkReuseOracle:
    @pytest.mark.parametrize("seed", _SEEDS)
    def test_every_lookup_answers_as_the_walk_that_walked_cut_walks_again(
        self, seed: int
    ) -> None:
        differing = [
            (qn, expected, answer)
            for graph in _graphs(seed)
            for qn in graph.lookups
            if (expected := _oracle(graph, qn))
            != (
                answer := follow_js_reexports(
                    qn, graph.imports, graph.exports, graph.paths, graph.registry
                )
            )
        ]
        assert not differing, differing[:3]

    def test_the_graphs_hold_cut_walks_whose_end_depends_on_the_path(
        self,
    ) -> None:
        # A cut walk remembered wherever it is reached again changes some
        # answers, so a walk taking one again where the path differs fails
        # the comparison above. Few lookups do: one seed's graphs may hold
        # none.
        assert any(
            _oracle(graph, qn, settle_cut=True) != _oracle(graph, qn)
            for seed in _SEEDS
            for graph in _graphs(seed)
            for qn in graph.lookups
        )
