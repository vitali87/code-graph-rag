"""An independently indexed closure owns the calls in its body (#2688)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.language_spec import get_language_for_extension
from codebase_rag.parser_loader import load_parsers


def _calls(root: Path, suffix: str, source: str) -> list[tuple[str, str]]:
    parsers, queries = load_parsers()
    if get_language_for_extension(f".{suffix}") not in parsers:
        pytest.skip(f"Parser unavailable for .{suffix}")
    (root / f"jobs.{suffix}").write_text(source, encoding="utf-8")
    store = MagicMock()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    ).run()
    return sorted(
        (
            call.args[0][2].removeprefix("proj.jobs."),
            call.args[2][2].removeprefix("proj.jobs."),
        )
        for call in store.ensure_relationship_batch.call_args_list
        if call.args[1] == cs.RelationshipType.CALLS
    )


def test_a_dead_nested_function_is_the_only_caller_of_its_helper(
    tmp_path: Path,
) -> None:
    calls = _calls(
        tmp_path,
        "py",
        """
def _cleanup(): pass
def _purge(): pass

def schedule():
    def _retry():
        _cleanup()
    return "scheduled"

class Worker:
    def start(self):
        def _tick():
            _purge()
        return "started"
""",
    )
    assert calls == [("Worker.start._tick", "_purge"), ("schedule._retry", "_cleanup")]


def test_python_defaults_run_in_the_defining_scope(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        "py",
        """
def seed(): return 1
def work(item): return item
def outer():
    def middle():
        def inner(value=seed()):
            return work(value)
        return inner
    return middle
""",
    )
    assert calls == [("outer.middle", "seed"), ("outer.middle.inner", "work")]


@pytest.mark.parametrize("suffix", ["js", "ts"])
def test_named_functions_and_bound_arrows_own_their_calls(
    tmp_path: Path, suffix: str
) -> None:
    calls = _calls(
        tmp_path,
        suffix,
        """
function sweep() {}
function check() {}
function clear() {}
function seed() {return 1;}
export function owner(xs) {
    function retry(n=seed()) { sweep(); }
    const named = () => check();
    xs.forEach(() => clear());
    return [retry, named];
}
""",
    )
    assert calls == [
        ("owner", "clear"),
        ("owner.named", "check"),
        ("owner.retry", "seed"),
        ("owner.retry", "sweep"),
    ]


@pytest.mark.parametrize("suffix", ["js", "ts"])
def test_static_block_capture_does_not_leak_to_an_enclosing_function(
    tmp_path: Path, suffix: str
) -> None:
    calls = _calls(
        tmp_path,
        suffix,
        """
class Range { reset() {} }
class Other { reset() {} }
export function outer() {
    const r = new Range();
    class C {
        static {
            var r = new Other();
            const cb = () => r.reset();
            this.cb = cb;
        }
    }
    function after() { return r.reset(); }
    return [C, after];
}
""",
    )
    assert [
        (caller, target) for caller, target in calls if target.endswith(".reset")
    ] == [
        ("outer.C.cb", "Other.reset"),
        ("outer.after", "Range.reset"),
    ]


@pytest.mark.parametrize("suffix", ["js", "ts"])
def test_nested_body_does_not_hide_the_wrapping_or_following_call(
    tmp_path: Path, suffix: str
) -> None:
    calls = _calls(
        tmp_path,
        suffix,
        """
function setup() {}
function consume(fn) {return fn;}
function innerWork() {}
function nextWork() {}
function finish() {}
export function run(value=setup()) {
    consume(function first() { innerWork(); });
    function second() { nextWork(); }
    finish();
}
""",
    )
    assert calls == [
        ("run", "consume"),
        ("run", "finish"),
        ("run", "setup"),
        ("run.first", "innerWork"),
        ("run.second", "nextWork"),
    ]
