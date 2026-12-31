"""What a JS/TS block reassigns is read once per file, not once per caller.

Each caller's accessor pass asks for the names reassigned in every block
around it. A test file holds one `describe` block with hundreds of callers, and
each of them walked that whole block again: 70% of the samples of React's index.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tree_sitter import Node, Parser

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.call_processor import CallProcessor
from evals.cgr_graph import _StatefulIngestor

PROJECT = "p"
_FUNCTIONS = cs.JS_TS_FUNCTION_NODES
_CLASSES = cs.JS_TS_CLASS_NODES

# The accessor pass runs only where the project declares a getter.
_BOX = "export class Box { get value() { return 1; } }\n"


def _updater(root: Path, sources: dict[str, str]) -> GraphUpdater:
    root.mkdir()
    for name, source in sources.items():
        (root / name).write_text(source, encoding=cs.ENCODING_UTF8)
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=_StatefulIngestor(),
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )


@pytest.fixture
def processor(tmp_path: Path) -> CallProcessor:
    return _updater(tmp_path / PROJECT, {}).factory.call_processor


@pytest.fixture
def parser() -> Parser:
    parsers, _ = load_parsers()
    return parsers[cs.SupportedLanguage.JS]


def _names(processor: CallProcessor, root: Node, *, invoked: bool = True) -> set[str]:
    return set(
        processor._js_ts_reassigned_names(
            root, _FUNCTIONS, _CLASSES, include_invoked=invoked
        )
    )


def _nodes_read(root: Path, callers: int, monkeypatch: pytest.MonkeyPatch) -> int:
    source = "describe('all', () => {\n  let shared = new Box();\n"
    for number in range(callers):
        source += f"  function read{number}() {{ return shared.value; }}\n"
        source += f"  shared = make({number});\n"
    updater = _updater(root, {"box.js": _BOX, "suite.js": source + "});\n"})
    processor = updater.factory.call_processor
    record = CallProcessor._js_ts_record_reassigned
    read = 0

    def counting(
        self: CallProcessor, cur: Node, shadowed: frozenset[str], found: set[str]
    ) -> None:
        nonlocal read
        read += self is processor
        record(self, cur, shadowed, found)

    with monkeypatch.context() as patch:
        patch.setattr(CallProcessor, "_js_ts_record_reassigned", counting)
        updater.run(force=True)
    return read


# Python's own call pass, which the engine's stands in for.
@pytest.mark.index_engine("javascript=python,typescript=python,tsx=python")
def test_work_grows_with_the_callers_and_not_their_square(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    few = _nodes_read(tmp_path / "few", 20, monkeypatch)
    many = _nodes_read(tmp_path / "many", 80, monkeypatch)
    assert few > 0
    assert many < 5 * few


def test_an_answer_never_passes_to_another_tree(
    processor: CallProcessor, parser: Parser
) -> None:
    before = parser.parse(b"{ x = 1; }")
    assert _names(processor, before.root_node) == {"x"}
    # The same node at the same place in a re-parse of the edited file.
    after = parser.parse(b"{ y = 1; }")
    assert _names(processor, after.root_node) == {"y"}
    assert _names(processor, before.root_node) == {"x"}


def test_what_is_asked_for_is_part_of_the_question(
    processor: CallProcessor, parser: Parser
) -> None:
    root = parser.parse(b"x = 1; run(() => { y = 1; });").root_node
    assert _names(processor, root, invoked=False) == {"x"}
    assert _names(processor, root, invoked=True) == {"x", "y"}
    none_stops = processor._js_ts_reassigned_names(root, (), ())
    assert none_stops == {"x", "y"}


def test_two_blocks_of_one_tree_have_their_own_answers(
    processor: CallProcessor, parser: Parser
) -> None:
    first, second = parser.parse(b"{ x = 1; } { y = 1; }").root_node.named_children
    assert _names(processor, first) == {"x"}
    assert _names(processor, second) == {"y"}


# Python's own call pass, which the engine's stands in for.
@pytest.mark.index_engine("javascript=python,typescript=python,tsx=python")
def test_only_the_file_being_read_is_kept(tmp_path: Path) -> None:
    suite = "describe('all', () => { let s = 1; function f() { return s.value; } });"
    updater = _updater(tmp_path / PROJECT, {"a.js": _BOX, "b.js": suite, "c.js": suite})
    updater.run(force=True)

    kept = updater.factory.call_processor._js_ts_reassigned_cache
    roots = []
    for key in kept:
        node = key.root
        while (parent := node.parent) is not None:
            node = parent
        if node not in roots:
            roots.append(node)
    assert len(roots) == 1
