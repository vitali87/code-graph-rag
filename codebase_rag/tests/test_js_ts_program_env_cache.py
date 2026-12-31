"""The call pass reads a JS/TS module's top level once, not once per caller.

Each caller's accessor pass climbs to its module's `program` and asks
`_js_ts_program_env` what the top level binds. The answer was cached per
module, but the cache matched the program with `is`, and py-tree-sitter
builds a new Node for every `.parent`, so it never hit: every caller replayed
the module's whole top level again, 114 s of a 190 s profile of zod's index.
It matches with `==` now, which compares the tree and the node within it.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from tree_sitter import Node, Parser

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.language_spec import LANGUAGE_SPECS
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.call_processor import CallProcessor
from evals.cgr_graph import _StatefulIngestor

PROJECT = "p"
_PROGRAM = "program"

# A module-level `shared`, typed by `new Box()`, read through Box's getter by
# callers nested at several depths: each needs the top level's binding of
# `shared` to link its read.
_MODULE = """export class Box {
  get value(): number { return 1; }
}
const shared = new Box();
export function first(): number { return shared.value; }
export function second(): number {
  const inner = () => shared.value;
  return inner();
}
export class User {
  read(): number { return shared.value; }
  nested(): number {
    function deeper(): number { return shared.value; }
    return deeper();
  }
}
"""

# The node types a .ts file's callers pass, wider than the JS ones.
_TS_SPEC = LANGUAGE_SPECS[cs.SupportedLanguage.TS]
_TS_TYPES = (
    tuple(_TS_SPEC.function_node_types),
    tuple(_TS_SPEC.class_node_types),
)


class _Counts:
    def __init__(self) -> None:
        self.asks: Counter[str] = Counter()
        self.replays: Counter[str] = Counter()
        self.reassigned_walks = 0


def _count_program_work(
    monkeypatch: pytest.MonkeyPatch, processor: CallProcessor
) -> _Counts:
    # Counts what `processor` alone does, so a second index the session runs
    # beside the test's (an engine comparison) is not counted with it.
    counts = _Counts()
    ask = CallProcessor._js_ts_program_env
    replay = CallProcessor._js_ts_replay_enclosing_block
    walk = CallProcessor._js_ts_reassigned_names

    def counting_ask(
        self: CallProcessor,
        program: Node,
        module_qn: str,
        function_types: tuple[str, ...],
        class_types: tuple[str, ...],
    ) -> dict[str, str]:
        if self is processor:
            counts.asks[module_qn] += 1
        return ask(self, program, module_qn, function_types, class_types)

    def counting_replay(
        self: CallProcessor,
        block: Node,
        module_qn: str,
        type_params: set[str],
        inherited: dict[str, str],
        function_types: tuple[str, ...],
        class_types: tuple[str, ...],
    ) -> dict[str, str]:
        if self is processor and block.type == _PROGRAM:
            counts.replays[module_qn] += 1
        return replay(
            self,
            block,
            module_qn,
            type_params,
            inherited,
            function_types,
            class_types,
        )

    def counting_walk(
        self: CallProcessor,
        root: Node,
        function_types: tuple[str, ...],
        class_types: tuple[str, ...],
        *,
        include_invoked: bool = False,
    ) -> frozenset[str]:
        # The replay ends with a walk of its own, with the caller's types;
        # only the reassignment set's walk uses the JS ones on a .ts file.
        if (
            self is processor
            and root.type == _PROGRAM
            and function_types == cs.JS_TS_FUNCTION_NODES
        ):
            counts.reassigned_walks += 1
        return walk(
            self, root, function_types, class_types, include_invoked=include_invoked
        )

    monkeypatch.setattr(CallProcessor, "_js_ts_program_env", counting_ask)
    monkeypatch.setattr(CallProcessor, "_js_ts_replay_enclosing_block", counting_replay)
    monkeypatch.setattr(CallProcessor, "_js_ts_reassigned_names", counting_walk)
    return counts


def _climb(node: Node) -> Node:
    # A new Node object on every call, as each caller's climb gets.
    parent = node.parent
    assert parent is not None
    return parent


def _processor_and_parser(tmp_path: Path) -> tuple[CallProcessor, Parser]:
    parsers, queries = load_parsers()
    processor = GraphUpdater(
        ingestor=_StatefulIngestor(),
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).factory.call_processor
    return processor, parsers[cs.SupportedLanguage.TS]


# The work of Python's own call pass, which the engine's stands in for.
@pytest.mark.index_engine("javascript=python,typescript=python,tsx=python")
def test_each_module_replays_its_top_level_once_for_all_its_callers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / PROJECT
    root.mkdir()
    for name in ("a.ts", "b.ts"):
        (root / name).write_text(_MODULE, encoding="utf-8")
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    counts = _count_program_work(monkeypatch, updater.factory.call_processor)

    updater.run(force=True)

    modules = (f"{PROJECT}.a", f"{PROJECT}.b")
    assert all(counts.asks[module] >= 4 for module in modules), counts.asks
    assert counts.replays == Counter(dict.fromkeys(modules, 1))
    # Every caller still links its read: the answer the cache handed it is
    # the one its own replay would have given.
    readers = {
        (str(edge[1]), str(edge[4]))
        for edge in store.edge_props
        if str(edge[2]) == cs.RelationshipType.REFERENCES
        and str(edge[4]).endswith(".Box.value")
    }
    assert readers == {
        (f"{module}.{caller}", f"{module}.Box.value")
        for module in modules
        for caller in ("first", "second.inner", "User.read", "User.nested.deeper")
    }


def test_the_cache_holds_one_tree_of_one_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processor, parser = _processor_and_parser(tmp_path)
    counts = _count_program_work(monkeypatch, processor)
    source = _MODULE.encode()
    tree = parser.parse(source)
    statements = tree.root_node.named_children
    # Two callers climb to two Node objects for the one program.
    climbed = [_climb(statements[2]), _climb(statements[4])]
    assert climbed[0] is not climbed[1]
    module = f"{PROJECT}.a"

    envs = [processor._js_ts_program_env(p, module, *_TS_TYPES) for p in climbed]

    assert counts.replays == Counter({module: 1})
    assert envs[0] == envs[1]
    assert envs[0] is not envs[1]

    # An incremental re-parse of the module is another tree, as is a fresh
    # parse, though both hold the same text: neither takes the old answer.
    reparsed = parser.parse(source, tree).root_node
    processor._js_ts_program_env(reparsed, module, *_TS_TYPES)
    assert counts.replays == Counter({module: 2})
    processor._js_ts_program_env(parser.parse(source).root_node, module, *_TS_TYPES)
    assert counts.replays == Counter({module: 3})
    # Nor does another module handed the same tree.
    processor._js_ts_program_env(reparsed, f"{PROJECT}.b", *_TS_TYPES)
    assert counts.replays == Counter({module: 3, f"{PROJECT}.b": 1})


def test_program_reassignments_are_walked_once_with_the_js_node_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processor, parser = _processor_and_parser(tmp_path)
    counts = _count_program_work(monkeypatch, processor)
    tree = parser.parse(
        b"let x = 1;\nnamespace N { x = 2; }\nexport function f() { return x; }\n"
    )
    statements = tree.root_node.named_children
    module = f"{PROJECT}.a"
    # The env first, with a .ts file's node types, as an accessor pass asks
    # for it: the reassignment set must not come from a walk with those.
    processor._js_ts_program_env(_climb(statements[2]), module, *_TS_TYPES)

    seen = [
        processor._js_ts_program_reassigned(_climb(statement), module)
        for statement in (statements[2], statements[0])
    ]

    # The namespace's write reaches the module's `x`: the JS node types walk
    # into the namespace, where a .ts file's wider ones stop.
    assert seen == [frozenset({"x"}), frozenset({"x"})]
    assert counts.reassigned_walks == 1
