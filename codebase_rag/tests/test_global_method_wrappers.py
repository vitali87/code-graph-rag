"""Calls through globals are not calls back into a wrapper (#2477)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.test_bare_call_unrelated_method import _callees
from codebase_rag.tests.test_rename_op import _index, _write


@pytest.mark.parametrize("extension", ["js", "ts"])
def test_globals_do_not_create_self_calls(extension: str, tmp_path: Path) -> None:
    _write(
        tmp_path,
        f"logger.{extension}",
        """class Logger {
    log(msg) { console.log(msg); }
    error(msg) { console.error(msg); }
    warn = (msg) => { console.warn(msg); };
    parse(data) { return JSON.parse(data); }
    now() { return Date.now(); }
    info(msg) { globalThis.console.info(msg); }
    setTimeout(fn) { return setTimeout(fn, 0); }
    fetch(url) { return fetch(url); }
    repeat(n) { if (n) this.repeat(n - 1); }
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    for method in (
        "log",
        "error",
        "warn",
        "parse",
        "now",
        "info",
        "setTimeout",
        "fetch",
    ):
        assert not _callees(graph, f"logger.Logger.{method}"), method
    assert _callees(graph, "logger.Logger.repeat") == {"logger.Logger.repeat": "exact"}


def test_local_bindings_with_global_names_still_resolve(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "tools.ts",
        """export class Output {
    log(value: string) { return value; }
}
export class Parser {
    static parse(text: string) { return text; }
}
""",
    )
    _write(
        tmp_path,
        "reader.ts",
        """import { Output, Parser as JSON } from "./tools";
export function local(console: Output) { console.log("inside"); }
export function outer() { console.log("outside"); }
export function imported() { JSON.parse("input"); }
export function explicit() {
    const console = new Output();
    console.log("local");
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert not _callees(graph, "reader.outer")
    assert _callees(graph, "reader.local") == {"tools.Output.log": "exact"}
    assert _callees(graph, "reader.imported") == {"tools.Parser.parse": "exact"}
    assert _callees(graph, "reader.explicit") == {"tools.Output.log": "exact"}


def test_python_builtins_and_modules_do_not_call_the_wrapper(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "codec.py",
        """import json
class Codec:
    def print(self, x): print(x)
    def loads(self, s): return json.loads(s)
    def repeat(self, n):
        if n: self.repeat(n - 1)
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert not _callees(graph, "codec.Codec.print")
    assert not _callees(graph, "codec.Codec.loads")
    assert _callees(graph, "codec.Codec.repeat") == {"codec.Codec.repeat": "exact"}
