"""Value sites reference callbacks. Only an invocation calls one (#2689)."""

import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.language_spec import get_language_for_extension
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import create_and_run_updater

_PYTHON = """def callback(x): return x
actions = {"add": callback}
order = [callback]
def build():
    return {"add": callback}
def sort(xs): return sorted(xs, key=callback)
def install(xs): return map(callback, xs)
def run(x): return callback(x)
"""
_JS = """function callback(x) { return x; }
const actions = {add: callback};
const order = [callback];
function install() { setTimeout(callback, 5); }
function run() { return callback(1); }
"""
_TS = """function callback(x: number) { return x; }
const actions = {callback};
const order = [callback];
function apply(f: (x: number) => number) { return f(1); }
function run() { return apply(callback); }
"""
_GO = """package app
import "sort"
func callback(i, j int) bool { return i < j }
var actions = map[string]func(int, int) bool{"add": callback}
var order = []func(int, int) bool{callback}
func install(xs []int) { sort.Slice(xs, callback) }
func run() bool { return callback(1, 2) }
"""
_CPP = """int callback(int x) { return x; }
using Handler = int(*)(int);
Handler order[] = {callback};
void install() { subscribe(callback); }
int run() { return callback(1); }
"""


@pytest.mark.parametrize(
    ("suffix", "source", "references", "invocation"),
    [
        ("py", _PYTHON, {2, 3, 5, 6, 7}, 8),
        ("js", _JS, {2, 3, 4}, 5),
        ("ts", _TS, {2, 3, 5}, 4),
        ("go", _GO, {4, 5, 6}, 7),
        ("cpp", _CPP, {3, 4}, 5),
    ],
    ids=["python", "javascript", "typescript", "go", "cpp"],
)
def test_only_the_invoking_site_calls_a_callback(
    tmp_path: Path, suffix: str, source: str, references: set[int], invocation: int
) -> None:
    parsers, queries = load_parsers()
    if get_language_for_extension(f".{suffix}") not in parsers:
        pytest.skip(f"Parser unavailable for .{suffix}")
    (tmp_path / f"app.{suffix}").write_text(source, encoding="utf-8")
    store = MagicMock()
    GraphUpdater(
        ingestor=store,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        project_name="proj",
        capture=ALL_ENABLED,
    ).run()
    found = {
        (
            str(call.args[1]),
            (call.args[3] if len(call.args) > 3 else call.kwargs["properties"])["line"],
        )
        for call in store.ensure_relationship_batch.call_args_list
        if call.args[2][2] == "proj.app.callback"
        and call.args[1] in (cs.RelationshipType.CALLS, cs.RelationshipType.REFERENCES)
    }
    assert found == {
        ("CALLS", invocation),
        *(("REFERENCES", line) for line in references),
    }


def test_nested_collections_reference_each_callback_site_once(tmp_path: Path) -> None:
    source = """def callback(): return 1
def build(flag):
    return {"values": [callback, (callback,)]} if flag else (callback, callback)
def install():
    register({"values": [callback]}, callback)
def pair():
    return callback, callback
"""
    (tmp_path / "app.py").write_text(source, encoding="utf-8")
    store = MagicMock()
    create_and_run_updater(tmp_path, store)
    sites = [
        (call.kwargs["properties"]["line"], call.kwargs["properties"]["col"])
        for call in store.ensure_relationship_batch.call_args_list
        if call.args[1] == cs.RelationshipType.REFERENCES
        and call.args[2][2].endswith(".app.callback")
    ]
    assert sorted(sites) == [
        (number, match.start())
        for number, line in enumerate(source.splitlines()[1:], start=2)
        for match in re.finditer("callback", line)
    ]


def test_collection_uses_callback_receiver_at_the_pass_site(tmp_path: Path) -> None:
    source = """class First:
    def run(self): pass
class Second:
    def run(self): pass
def install():
    handler = First()
    register([handler.run])
    handler = Second()
    return {"run": handler.run}
"""
    (tmp_path / "app.py").write_text(source, encoding="utf-8")
    store = MagicMock()
    create_and_run_updater(tmp_path, store)
    assert sorted(
        (call.kwargs["properties"]["line"], call.args[2][2].split(".")[-2])
        for call in store.ensure_relationship_batch.call_args_list
        if call.args[0][2].endswith(".app.install")
        and call.args[1] == cs.RelationshipType.REFERENCES
        and call.args[2][2].endswith(".run")
    ) == [(7, "First"), (9, "Second")]


def test_callback_in_decorator_container_stays_with_module(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text(
        """class Serializer:
    def __init__(self): pass
class Suite:
    @fixture(params=(Serializer,))
    def factory(self): pass
""",
        encoding="utf-8",
    )
    store = MagicMock()
    create_and_run_updater(tmp_path, store)
    assert [
        (call.args[0][0], call.kwargs["properties"]["line"])
        for call in store.ensure_relationship_batch.call_args_list
        if call.args[1] == cs.RelationshipType.REFERENCES
        and call.args[2][2].endswith(".Serializer.__init__")
    ] == [(cs.NodeLabel.MODULE, 4)]


def test_a_collection_in_a_class_body_references_its_callbacks_once(
    tmp_path: Path,
) -> None:
    (tmp_path / "app.py").write_text(
        """def one(): pass
def two(): pass
def three(): pass
def four(): pass
@wraps([one])
class Decorated:
    handlers = register([two])
    table = {"three": three}
def build():
    class Local:
        handlers = register([four])
    return Local
@wraps([one])
def plain(): return register([two])
""",
        encoding="utf-8",
    )
    store = MagicMock()
    create_and_run_updater(tmp_path, store)
    assert sorted(
        (
            call.kwargs["properties"]["line"],
            str(call.args[0][2]).partition(".")[2],
            str(call.args[2][2]).rpartition(".")[2],
        )
        for call in store.ensure_relationship_batch.call_args_list
        if call.args[1] == cs.RelationshipType.REFERENCES
    ) == [
        (5, "app", "one"),
        (7, "app", "two"),
        (8, "app", "three"),
        (11, "app.build", "four"),
        (13, "app", "one"),
        (14, "app.plain", "two"),
    ]
