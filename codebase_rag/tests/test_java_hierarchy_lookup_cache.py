"""Java hierarchy lookups read each file's AST once per call pass (#2470).

Resolving a Java call asks for a class's superclass, its interfaces and a
module's first declared type repeatedly during a call pass. These tests verify
that each file's AST is walked at most once per pass and that editing a
superclass invalidates cached hierarchy info on both reused-updater sync and
incremental reingest.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from tree_sitter import Language, Node, Parser

from codebase_rag import constants as cs
from codebase_rag.ast_cache import BoundedASTCache
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.java.type_inference import JavaTypeInferenceEngine
from codebase_rag.tests.conftest import force_mtime_after_cache
from codebase_rag.types_defs import PropertyValue
from evals.cgr_graph import _StatefulIngestor

tree_sitter_java = pytest.importorskip("tree_sitter_java")

_CALLS = cs.RelationshipType.CALLS.value
_LookupAnswer = str | list[str] | None
_HIERARCHY_LOOKUPS = (
    "_get_superclass_name",
    "_get_implemented_interfaces",
    "_get_current_class_name",
)


@dataclass
class _WalkCounter:
    lookups: int = 0
    file_walks: int = 0
    visits: int = 0
    depth: int = 0


class _CountingNode:
    __slots__ = ("_node", "_counter", "_is_root")

    def __init__(
        self, node: Node, counter: _WalkCounter, is_root: bool = False
    ) -> None:
        self._node = node
        self._counter = counter
        self._is_root = is_root

    @property
    def type(self) -> str:
        return self._node.type

    @property
    def start_byte(self) -> int:
        return self._node.start_byte

    @property
    def text(self) -> bytes | None:
        return self._node.text

    @property
    def children(self) -> list[_CountingNode]:
        self._counter.visits += 1
        if self._is_root:
            self._counter.file_walks += 1
        return [_CountingNode(child, self._counter) for child in self._node.children]

    def child_by_field_name(self, name: str) -> _CountingNode | None:
        child = self._node.child_by_field_name(name)
        return None if child is None else _CountingNode(child, self._counter)


def _count_hierarchy_walks(monkeypatch: pytest.MonkeyPatch) -> _WalkCounter:
    counter = _WalkCounter()
    load = BoundedASTCache.load

    def counting_load(
        self: BoundedASTCache, key: Path
    ) -> tuple[Node | _CountingNode, cs.SupportedLanguage] | None:
        entry = load(self, key)
        if entry is None or not counter.depth:
            return entry
        root = _CountingNode(entry[0], counter, is_root=True)
        return root, entry[1]

    monkeypatch.setattr(BoundedASTCache, "load", counting_load)
    for name in _HIERARCHY_LOOKUPS:
        monkeypatch.setattr(
            JavaTypeInferenceEngine,
            name,
            _counted(getattr(JavaTypeInferenceEngine, name), counter),
        )
    return counter


def _counted(
    lookup: Callable[[JavaTypeInferenceEngine, str], _LookupAnswer],
    counter: _WalkCounter,
) -> Callable[[JavaTypeInferenceEngine, str], _LookupAnswer]:
    def counted(self: JavaTypeInferenceEngine, qn: str) -> _LookupAnswer:
        counter.lookups += 1
        counter.depth += 1
        try:
            return lookup(self, qn)
        finally:
            counter.depth -= 1

    return counted


def _node_count(source: str) -> int:
    parser = Parser(Language(tree_sitter_java.language()))
    stack = [parser.parse(source.encode()).root_node]
    count = 0
    while stack:
        node = stack.pop()
        count += 1
        stack.extend(node.children)
    return count


_JDK_IMPORTS = [
    f"import java.util.{name};"
    for name in ("List", "Map", "Set", "ArrayList", "HashMap", "Optional")
]


def _hierarchy(depth: int) -> dict[str, str]:
    files: dict[str, str] = {}
    for level in range(depth):
        lines = [f"package com.example.l{level};", "", *_JDK_IMPORTS]
        if level:
            lines += [f"import com.example.l{level - 1}.C{level - 1};", ""]
            lines.append(f"public class C{level} extends C{level - 1} {{")
        else:
            lines += ["", "public class C0 {", "    public void base() {}"]
        lines += [
            f"    private int count{level};",
            f"    public int own{level}(int x) {{",
            f"        int y = x + {level};",
            "        for (int i = 0; i < y; i++) { y += i * 2; }",
            "        return y;",
            "    }",
            f"    public void use{level}() {{",
            "        base();",
            "        missing();",
            "        absent();",
            f"        var made = helper{level}();",
            "    }",
            "}",
        ]
        files[f"src/main/java/com/example/l{level}/C{level}.java"] = "\n".join(lines)
    return files


def _materialise(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _updater(
    store: _StatefulIngestor, root: Path, state: Path | None = None
) -> GraphUpdater:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.JAVA not in parsers:
        pytest.skip("java parser not available")
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
        state_dir=state,
    )


def test_walks_stay_within_one_per_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = _hierarchy(12)
    root = tmp_path / "chain12"
    _materialise(root, files)
    with monkeypatch.context() as patch:
        counter = _count_hierarchy_walks(patch)
        _updater(_StatefulIngestor(), root, tmp_path / "state12").run()
    project_nodes = sum(_node_count(text) for text in files.values())
    assert counter.lookups > 5 * len(files), counter
    assert counter.file_walks <= len(files), counter
    assert counter.visits <= 2 * project_nodes, (counter, project_nodes)


_Snapshot = tuple[
    frozenset[tuple[str, str, str]],
    frozenset[tuple[str, str]],
]


def _props(props: dict[str, PropertyValue]) -> str:
    return repr(
        sorted(
            (key, repr(value))
            for key, value in props.items()
            if key != cs.KEY_LAST_SYNCED_AT
        )
    )


def _full_snapshot(store: _StatefulIngestor, root: Path) -> _Snapshot:
    prefix = root.resolve().as_posix() + "/"

    def norm(text: str) -> str:
        return text.replace(prefix, "")

    nodes = frozenset(
        (str(label), norm(str(uid)), norm(_props(props)))
        for (label, uid), props in store.nodes.items()
    )
    edges = frozenset(
        (norm(repr(edge)), norm(_props(store.props_for(edge))))
        for edge in store.keyed_edges
    )
    return nodes, edges


def _calls(store: _StatefulIngestor) -> set[tuple[str, str]]:
    return {(str(e[1]), str(e[4])) for e in store.edges if e[2] == _CALLS}


_BASE = "src/main/java/app/base/Base.java"
_EDIT_PROJECT: dict[str, str] = {
    "src/main/java/app/base/Root1.java": (
        "package app.base;\n\npublic class Root1 {\n    public void hello() {}\n}\n"
    ),
    "src/main/java/app/base/Root2.java": (
        "package app.base;\n\npublic class Root2 {\n    public void hello() {}\n}\n"
    ),
    "src/main/java/app/base/Greeter.java": (
        "package app.base;\n\n"
        "public interface Greeter {\n    default void ping() {}\n}\n"
    ),
    "src/main/java/app/base/Waver.java": (
        "package app.base;\n\npublic interface Waver {\n    default void ping() {}\n}\n"
    ),
    _BASE: (
        "package app.base;\n\n"
        "public class Base extends Root1 implements Greeter {\n"
        "    public void run() {\n        hello();\n        ping();\n    }\n"
        "}\n"
    ),
    "src/main/java/app/child/Child.java": (
        "package app.child;\n\n"
        "import app.base.Base;\n\n"
        "public class Child extends Base {\n"
        "    public void go() {\n        hello();\n        run();\n    }\n"
        "}\n"
    ),
}
_EDITED_BASE = (
    "package app.base;\n\n"
    "public class Base extends Root2 implements Waver {\n"
    "    public void run() {\n        hello();\n        ping();\n    }\n"
    "}\n"
)
_RUN = "proj.src.main.java.app.base.Base.Base.run()"
_ROOT1_HELLO = "proj.src.main.java.app.base.Root1.Root1.hello()"
_ROOT2_HELLO = "proj.src.main.java.app.base.Root2.Root2.hello()"
_GREETER_PING = "proj.src.main.java.app.base.Greeter.Greeter.ping()"
_WAVER_PING = "proj.src.main.java.app.base.Waver.Waver.ping()"


def _edit_base(root: Path) -> None:
    target = root / _BASE
    target.write_text(_EDITED_BASE, encoding="utf-8")
    force_mtime_after_cache(root, target)


def _clean_index(tmp_path: Path, root: Path) -> _StatefulIngestor:
    clean = _StatefulIngestor()
    _updater(clean, root, tmp_path / "state-clean").run(force=True)
    return clean


class TestEditedSuperclassIsReadAgain:
    def _indexed_then_edited(
        self, tmp_path: Path
    ) -> tuple[_StatefulIngestor, GraphUpdater, Path]:
        root = tmp_path / "proj"
        _materialise(root, _EDIT_PROJECT)
        store = _StatefulIngestor()
        updater = _updater(store, root)
        updater.run()
        before = _calls(store)
        assert (_RUN, _ROOT1_HELLO) in before
        assert (_RUN, _GREETER_PING) in before
        _edit_base(root)
        return store, updater, root

    def test_reused_updater_sync_matches_clean_index(self, tmp_path: Path) -> None:
        store, updater, root = self._indexed_then_edited(tmp_path)
        updater.run()

        calls = _calls(store)
        assert (_RUN, _ROOT2_HELLO) in calls
        assert (_RUN, _WAVER_PING) in calls
        assert (_RUN, _ROOT1_HELLO) not in calls
        assert (_RUN, _GREETER_PING) not in calls
        clean = _clean_index(tmp_path, root)
        assert _full_snapshot(store, root) == _full_snapshot(clean, root)

    def test_reingest_matches_clean_index(self, tmp_path: Path) -> None:
        store, updater, root = self._indexed_then_edited(tmp_path)
        updater.reingest([root / _BASE])

        calls = _calls(store)
        assert (_RUN, _ROOT2_HELLO) in calls
        assert (_RUN, _WAVER_PING) in calls
        assert (_RUN, _ROOT1_HELLO) not in calls
        assert (_RUN, _GREETER_PING) not in calls
        clean = _clean_index(tmp_path, root)
        assert _full_snapshot(store, root) == _full_snapshot(clean, root)


def test_reingest_replaces_dispatcher_overload_index(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    filename = "src/main/java/app/Dispatch.java"
    initial = (
        "package app;\nclass Dispatch {\n"
        "    void handle(int x) {}\n"
        "    void run() { handle(1); }\n}\n"
    )
    _materialise(root, {filename: initial})
    store = _StatefulIngestor()
    updater = _updater(store, root)
    updater.run()
    assert any(dst.endswith(".handle(int)") for _, dst in _calls(store))
    target = root / filename
    target.write_text(
        initial.replace("int x", "String x").replace("handle(1)", 'handle("x")'),
        encoding="utf-8",
    )
    force_mtime_after_cache(root, target)
    updater.reingest([target])
    assert any(dst.endswith(".handle(String)") for _, dst in _calls(store))
    assert _calls(store) == _calls(_clean_index(tmp_path, root))
