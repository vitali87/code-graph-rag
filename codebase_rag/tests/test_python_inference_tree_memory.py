# A tree-sitter node keeps its whole syntax tree alive. Two caches of Python
# type inference held nodes of every file they had answered for, so the trees of
# all those files stayed for the rest of the run, where the AST cache's memory
# limit cannot see them: 800 MB on Django. The answers are kept now, not the nodes.
from __future__ import annotations

import gc
from collections import deque
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parsers.py.type_inference import PythonTypeInferenceEngine
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_FILES = 3 * cs.PY_DEFINITION_INDEX_TREES

_ONE = "class One:\n    def go(self):\n        return 1\n"
_TWO = "class Two:\n    def go(self):\n        return 2\n"
_BOX = (
    "class Box:\n"
    "    def __init__(self):\n"
    "        self.item = {kind}()\n"
    "\n"
    "    def run(self):\n"
    "        return self.item.go()"
)


def _index(repo: Path, files: dict[str, str]) -> tuple[GraphUpdater, MagicMock]:
    for name, source in files.items():
        (repo / name).write_bytes(source.encode(cs.ENCODING_UTF8))
    ingestor = MagicMock()
    return create_and_run_updater(repo, ingestor), ingestor


def _engine(updater: GraphUpdater) -> PythonTypeInferenceEngine:
    engine = updater.factory.type_inference._python_type_inference
    assert engine is not None
    return engine


def _module(updater: GraphUpdater, name: str) -> Node:
    entry = updater.ast_cache.load(updater.repo_path / name)
    assert entry is not None
    return entry[0]


def _root(node: Node) -> Node:
    while (parent := node.parent) is not None:
        node = parent
    return node


def _trees_held(engine: PythonTypeInferenceEngine) -> set[Node]:
    """The root of every node the engine's own caches reach."""
    roots: set[Node] = set()
    seen: set[int] = set()
    caches = [
        getattr(engine, name)
        for name in PythonTypeInferenceEngine.__slots__
        if name.startswith("_")
    ]
    queue = deque(caches)
    while queue:
        held = queue.popleft()
        if id(held) in seen or isinstance(held, type):
            continue
        seen.add(id(held))
        if isinstance(held, Node):
            roots.add(_root(held))
        else:
            queue.extend(gc.get_referents(held))
    return roots


def _calls(ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (call.args[0][2], call.args[2][2])
        for call in get_relationships(ingestor, cs.RelationshipType.CALLS)
    }


@pytest.mark.index_engine("python=python")
def test_type_inference_holds_the_trees_of_a_few_files_only(temp_repo: Path) -> None:
    files = {"one.py": _ONE}
    for i in range(_FILES):
        files[f"m{i}.py"] = "from one import One\n\n\n" + _BOX.format(kind="One")
    updater, _ = _index(temp_repo, files)

    held = _trees_held(_engine(updater))
    assert held
    assert len(held) <= cs.PY_DEFINITION_INDEX_TREES


@pytest.mark.index_engine("python=python")
def test_classes_of_one_name_in_a_module_keep_their_own_members(
    temp_repo: Path,
) -> None:
    updater, _ = _index(
        temp_repo,
        {
            "one.py": _ONE,
            "two.py": _TWO,
            "app.py": "from one import One\nfrom two import Two\n\n\n"
            + _BOX.format(kind="One")
            + "\n\n\n"
            + _BOX.format(kind="Two")
            + "\n",
        },
    )
    root = _module(updater, "app.py")
    boxes = [node for node in root.children if node.type == cs.TS_PY_CLASS_DEFINITION]
    module_qn = f"{temp_repo.name}.app"
    engine = _engine(updater)

    assert [engine._assigned_member_types(box, module_qn) for box in boxes] == [
        {"self.item": f"{temp_repo.name}.one.One"},
        {"self.item": f"{temp_repo.name}.two.Two"},
    ]


def test_classes_of_one_name_in_a_module_call_what_their_own_members_hold(
    temp_repo: Path,
) -> None:
    source = (
        "from one import One\nfrom two import Two\n\n\n"
        + _BOX.format(kind="One")
        + "\n\n\n"
        + _BOX.format(kind="Two")
        + "\n"
    )
    _, ingestor = _index(temp_repo, {"one.py": _ONE, "two.py": _TWO, "app.py": source})

    prefix = temp_repo.name
    assert _calls(ingestor) == {
        (f"{prefix}.app.Box.run", f"{prefix}.one.One.go"),
        (f"{prefix}.app.Box@13.run", f"{prefix}.two.Two.go"),
    }


@pytest.mark.parametrize("written", ["once", "twice"])
def test_a_class_that_is_its_whole_module_types_its_members_by_itself(
    temp_repo: Path, written: str
) -> None:
    # Without a last line end the module and its class span the same bytes. The
    # module has a type for a member written twice; the class has none.
    source = (
        "class Box:\n"
        "    class One:\n        def go(self): pass\n\n"
        "    class Two:\n        def go(self): pass\n\n"
        "    def __init__(self):\n        self.item = Box.One()\n\n"
        "    def run(self):\n        return self.item.go()"
    )
    if written == "twice":
        source += "\n\n    def set(self):\n        self.item = Box.Two()"
    _, ingestor = _index(temp_repo, {"app.py": source})

    box = f"{temp_repo.name}.app.Box"
    assert _calls(ingestor) == (
        {(f"{box}.run", f"{box}.One.go")} if written == "once" else set()
    )


def test_files_of_one_layout_keep_their_own_members(temp_repo: Path) -> None:
    files = {"one.py": _ONE, "two.py": _TWO}
    for name, module, kind in (("a.py", "one", "One"), ("b.py", "two", "Two")):
        files[name] = (
            f"from {module} import {kind}\n\n\n" + _BOX.format(kind=kind) + "\n"
        )
    _, ingestor = _index(temp_repo, files)

    prefix = temp_repo.name
    assert {
        (caller, callee)
        for caller, callee in _calls(ingestor)
        if caller.endswith(".Box.run")
    } == {
        (f"{prefix}.a.Box.run", f"{prefix}.one.One.go"),
        (f"{prefix}.b.Box.run", f"{prefix}.two.Two.go"),
    }


@pytest.mark.index_engine("python=python")
@pytest.mark.parametrize("class_first", [True, False])
def test_a_module_that_is_one_class_is_not_taken_for_it(
    temp_repo: Path, class_first: bool
) -> None:
    # Without a last line end the module and its class span the same bytes. The
    # class has no single type for a member written twice; the module has one.
    source = (
        _BOX.format(kind="int") + "\n\n    def set(self):\n        self.item = str()"
    )
    updater, _ = _index(temp_repo, {"app.py": source})
    root = _module(updater, "app.py")
    box = root.children[0]
    module_qn = f"{temp_repo.name}.app"
    engine = _engine(updater)

    def of_class() -> str | None:
        return engine._assigned_member_types(box, module_qn).get("self.item")

    def of_module() -> str | None:
        return engine._try_infer_from_self_assignments("item", module_qn)

    engine._answers.clear()
    class_alone = of_class()
    engine._answers.clear()
    module_alone = of_module()
    engine._answers.clear()

    assert box.byte_range == root.byte_range
    assert class_alone != module_alone
    for ask in (of_class, of_module) if class_first else (of_module, of_class):
        ask()
    assert of_class() == class_alone
    assert of_module() == module_alone


def test_an_edit_that_moves_nothing_changes_the_member_s_type(
    temp_repo: Path,
) -> None:
    head = "from one import One\nfrom two import Two\n\n\n"
    updater, ingestor = _index(
        temp_repo,
        {
            "one.py": _ONE,
            "two.py": _TWO,
            "app.py": head + _BOX.format(kind="One") + "\n",
        },
    )
    before = _calls(ingestor)
    ingestor.reset_mock()
    app = temp_repo / "app.py"
    app.write_bytes((head + _BOX.format(kind="Two") + "\n").encode(cs.ENCODING_UTF8))
    updater.reingest([app])

    run = f"{temp_repo.name}.app.Box.run"
    assert (run, f"{temp_repo.name}.one.One.go") in before
    assert (run, f"{temp_repo.name}.two.Two.go") in _calls(ingestor)
    assert (run, f"{temp_repo.name}.one.One.go") not in _calls(ingestor)
