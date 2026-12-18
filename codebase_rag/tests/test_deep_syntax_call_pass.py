"""One very deep function costs no other function its calls (issues #3173, #3819)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NamedTuple
from unittest.mock import MagicMock, patch

import pytest
from rich.console import Console
from tree_sitter import Node
from typer.testing import CliRunner, Result

from codebase_rag import cli
from codebase_rag import constants as cs
from codebase_rag.capture import CaptureSelection, resolve_capture
from codebase_rag.cli import app
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.parsers.type_inference import TypeInferenceEngine
from codebase_rag.tests.conftest import _MockIngestor, create_and_run_updater
from codebase_rag.types_defs import ASTNode, LanguageQueries

BRANCHES = 1200
TERMS = 1000
DEPTH = 400

_RS_MANIFEST = '[package]\nname = "deep"\nversion = "0.1.0"\nedition = "2021"\n'
_GO_MANIFEST = "module deep\n\ngo 1.21\n"

_RS_TYPES = (
    "pub struct Worker {}\npub struct Idle {}\n"
    "impl Worker { pub fn run(&self) -> u32 { 1 } }\n"
    "impl Idle { pub fn run(&self) -> u32 { 0 } }\n"
)
_GO_TYPES = (
    "type Worker struct{}\ntype Idle struct{}\n\n"
    "func (w Worker) Run() int { return 1 }\nfunc (i Idle) Run() int { return 0 }\n\n"
)
_CPP_TYPES = (
    "class Worker { public: int run() { return 1; } };\n"
    "class Idle { public: int run() { return 0; } };\n"
)

_IO = resolve_capture([cs.CaptureGroup.IO])
_FLOW = resolve_capture([f"{cs.CAPTURE_ADD_PREFIX}{cs.RelationshipType.FLOWS_TO}"])


def _else_if(head: str, mid: str, body: str, count: int) -> str:
    return "\n".join(
        (head if i == 0 else mid).format(i=i) + "\n        " + body.format(i=i)
        for i in range(count)
    )


def _rust(dispatch_body: str) -> dict[str, str]:
    return {
        "Cargo.toml": _RS_MANIFEST,
        "src/lib.rs": _RS_TYPES
        + "pub fn helper() -> u32 { 1 }\npub fn other() -> u32 { 2 }\n"
        + "pub fn dispatch(x: u32) -> u32 {\n    let w = Worker {};\n"
        + dispatch_body
        + "\n}\npub fn simple() -> u32 { other() }\n",
    }


def _go(dispatch_body: str) -> dict[str, str]:
    return {
        "go.mod": _GO_MANIFEST,
        "a.go": "package deep\n\n"
        + _GO_TYPES
        + "func helper() int { return 1 }\nfunc other() int { return 2 }\n\n"
        + "func dispatch(x int) int {\n    w := Worker{}\n"
        + dispatch_body
        + "\n}\n\nfunc simple() int { return other() }\n",
    }


def _cpp(dispatch_body: str) -> dict[str, str]:
    return {
        "a.cpp": _CPP_TYPES
        + "int helper() { return 1; }\nint other() { return 2; }\n"
        + "int dispatch(int x) {\n    Worker w;\n"
        + dispatch_body
        + "\n}\nint simple() { return other(); }\n",
    }


def _js(dispatch_body: str) -> dict[str, str]:
    return {
        "a.js": "function helper() { return 1 }\nfunction other() { return 2 }\n"
        + "function dispatch(x) {\n"
        + dispatch_body
        + "\n}\nfunction simple() { return other() }\n",
    }


def _py(dispatch_body: str) -> dict[str, str]:
    return {
        "a.py": "def helper():\n    return 1\n\n\ndef other():\n    return 2\n\n\n"
        + "def dispatch(x):\n"
        + dispatch_body
        + "\n\n\ndef simple():\n    return other()\n",
    }


def _lua(dispatch_body: str) -> dict[str, str]:
    return {
        "a.lua": "function helper() return 1 end\nfunction other() return 2 end\n"
        + "function dispatch(x)\n"
        + dispatch_body
        + "\nend\nfunction simple() return other() end\n",
    }


def _or_terms(count: int, operator: str = " || ") -> str:
    return operator.join(f"x == {i}" for i in range(count))


_SOURCES: dict[tuple[str, str], Callable[[], dict[str, str]]] = {
    ("rust", "else-if"): lambda: _rust(
        _else_if("    if x == {i} {{", "    }} else if x == {i} {{", "{i}", BRANCHES)
        + "\n    } else {\n        helper() + w.run()\n    }"
    ),
    ("rust", "or-chain"): lambda: _rust(
        f"    if {_or_terms(TERMS)} {{ helper() + w.run() }} else {{ 0 }}"
    ),
    ("go", "else-if"): lambda: _go(
        _else_if(
            "    if x == {i} {{", "    }} else if x == {i} {{", "return {i}", BRANCHES
        )
        + "\n    } else {\n        return helper() + w.Run()\n    }"
    ),
    ("go", "or-chain"): lambda: _go(
        f"    if {_or_terms(TERMS)} {{\n        return helper() + w.Run()\n    }}\n"
        "    return 0"
    ),
    ("cpp", "else-if"): lambda: _cpp(
        _else_if(
            "    if (x == {i}) {{",
            "    }} else if (x == {i}) {{",
            "return {i};",
            BRANCHES,
        )
        + "\n    } else {\n        return helper() + w.run();\n    }"
    ),
    ("cpp", "or-chain"): lambda: _cpp(
        f"    if ({_or_terms(TERMS)}) {{ return helper() + w.run(); }}\n    return 0;"
    ),
}

_SHALLOW: dict[str, Callable[[], dict[str, str]]] = {
    "rust": lambda: _rust("    if x == 0 { helper() + w.run() } else { 0 }"),
    "go": lambda: _go(
        "    if x == 0 {\n        return helper() + w.Run()\n    }\n    return 0"
    ),
    "cpp": lambda: _cpp(
        "    if (x == 0) { return helper() + w.run(); }\n    return 0;"
    ),
}

_WORKER_RUN = {
    "rust": "src.lib.Worker.run",
    "go": "a.Worker.Run",
    "cpp": "a.Worker.run",
}
_MODULE = {"rust": "src.lib", "go": "a", "cpp": "a"}


def _index(
    repo: Path,
    files: dict[str, str],
    mock: MagicMock,
    capture: CaptureSelection | None = None,
) -> GraphUpdater:
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    return create_and_run_updater(repo, mock, capture=capture)


def _edges(
    repo: Path, mock: MagicMock, rel: cs.RelationshipType
) -> set[tuple[str, str]]:
    prefix = f"{repo.name}."
    return {
        (str(c.args[0][2]).removeprefix(prefix), str(c.args[2][2]).removeprefix(prefix))
        for c in mock.ensure_relationship_batch.call_args_list
        if c.args[1] == rel.value
    }


def _calls(repo: Path, mock: MagicMock) -> set[tuple[str, str]]:
    return _edges(repo, mock, cs.RelationshipType.CALLS)


def _index_both(
    tmp_path: Path, files: dict[str, str], capture: CaptureSelection = _IO
) -> tuple[tuple[Path, _MockIngestor, GraphUpdater], tuple[Path, _MockIngestor]]:
    with_io, without = tmp_path / "io" / "deep", tmp_path / "plain" / "deep"
    io_mock, plain_mock = _MockIngestor(), _MockIngestor()
    updater = _index(with_io, files, io_mock, capture=capture)
    _index(without, files, plain_mock)
    return (with_io, io_mock, updater), (without, plain_mock)


def test_deep_else_if_and_or_chain_calls_match_shallow(tmp_path: Path) -> None:
    for lang, factory in _SHALLOW.items():
        root, mock = tmp_path / f"shallow_{lang}", _MockIngestor()
        _index(root, factory(), mock)
        mod = _MODULE[lang]
        assert {to for frm, to in _calls(root, mock) if frm == f"{mod}.dispatch"} == {
            f"{mod}.helper",
            _WORKER_RUN[lang],
        }

    for (lang, shape), factory in _SOURCES.items():
        root, mock = tmp_path / f"deep_{lang}_{shape}", _MockIngestor()
        updater = _index(root, factory(), mock)
        mod = _MODULE[lang]
        calls = _calls(root, mock)
        assert (f"{mod}.simple", f"{mod}.other") in calls
        assert (f"{mod}.dispatch", f"{mod}.helper") in calls
        worker_calls = {to for frm, to in calls if frm == f"{mod}.dispatch"} - {
            f"{mod}.helper"
        }
        assert worker_calls == {_WORKER_RUN[lang]}, (lang, shape, calls)
        assert updater.call_pass_failures == []


# Python's call pass and how it isolates a failure, on C++, which Python's
# pass still walks: Go's calls are the engine's, where this patch never runs.
def test_failed_local_types_and_caller_failures_are_contained(
    tmp_path: Path,
    _fail_on_swallowed_pass_errors: list[str],
) -> None:
    orig_types = TypeInferenceEngine.build_local_variable_type_map

    def overflow(
        self: TypeInferenceEngine,
        caller_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
        class_context: str | None = None,
    ) -> dict[str, str]:
        name = caller_node.child_by_field_name(cs.FIELD_NAME)
        if name is not None and name.text == b"dispatch":
            raise RecursionError("maximum recursion depth exceeded")
        return orig_types(self, caller_node, module_qn, language, class_context)

    rs_root, rs_mock = tmp_path / "rs_fail", _MockIngestor()
    with patch.object(TypeInferenceEngine, "build_local_variable_type_map", overflow):
        rs_updater = _index(rs_root, _SHALLOW["rust"](), rs_mock)
    rs_calls = _calls(rs_root, rs_mock)
    assert ("src.lib.simple", "src.lib.other") in rs_calls
    assert ("src.lib.dispatch", "src.lib.helper") in rs_calls
    assert len(_fail_on_swallowed_pass_errors) == 1
    assert _fail_on_swallowed_pass_errors[0].startswith(
        "Failed to infer local types in "
    )
    assert (
        f"{rs_root.name}.src.lib.dispatch (src/lib.rs)"
        in (_fail_on_swallowed_pass_errors[0])
    )
    assert rs_updater.call_pass_failures == [rs_root / "src/lib.rs"]
    _fail_on_swallowed_pass_errors.clear()

    orig_calls = CallProcessor._ingest_function_calls

    def explode(
        self: CallProcessor,
        caller_node: Node,
        caller_qn: str,
        caller_type: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        class_context: str | None = None,
        call_nodes: list[Node] | None = None,
        call_name_cache: dict[int, str | None] | None = None,
    ) -> None:
        if caller_qn.endswith(".dispatch"):
            raise RuntimeError("caller pass exploded")
        orig_calls(
            self,
            caller_node,
            caller_qn,
            caller_type,
            module_qn,
            language,
            queries,
            class_context,
            call_nodes,
            call_name_cache,
        )

    cpp_fail_root, cpp_fail_mock = tmp_path / "cpp_fail", _MockIngestor()
    with patch.object(CallProcessor, "_ingest_function_calls", explode):
        cpp_fail_updater = _index(cpp_fail_root, _SHALLOW["cpp"](), cpp_fail_mock)
    cpp_fail_calls = _calls(cpp_fail_root, cpp_fail_mock)
    assert ("a.simple", "a.other") in cpp_fail_calls
    assert not {to for frm, to in cpp_fail_calls if frm == "a.dispatch"}
    assert len(_fail_on_swallowed_pass_errors) == 1
    assert _fail_on_swallowed_pass_errors[0].startswith("Failed to process calls in ")
    assert (
        f"{cpp_fail_root.name}.a.dispatch (a.cpp)" in _fail_on_swallowed_pass_errors[0]
    )
    assert cpp_fail_updater.call_pass_failures == [cpp_fail_root / "a.cpp"]
    _fail_on_swallowed_pass_errors.clear()

    def always_overflow(*_args: object, **_kwargs: object) -> dict[str, str]:
        raise RecursionError("maximum recursion depth exceeded")

    cpp_root, cpp_mock = tmp_path / "cpp_rerun", _MockIngestor()
    with patch.object(
        TypeInferenceEngine, "build_local_variable_type_map", always_overflow
    ):
        cpp_updater = _index(cpp_root, _SHALLOW["cpp"](), cpp_mock)
    assert cpp_updater.call_pass_failures == [cpp_root / "a.cpp"]
    _fail_on_swallowed_pass_errors.clear()
    # Retry the failed file before a no-op run can trust its cache.
    cpp_updater.run()
    assert not cpp_updater.skipped_because_in_sync
    assert cpp_updater.call_pass_failures == []
    cpp_updater.run()
    assert cpp_updater.skipped_because_in_sync
    assert cpp_updater.call_pass_failures == []


_GO_IO = (
    ("package deep\n\n", 'package deep\n\nimport "os"\n\n'),
    ("    w := Worker{}\n", '    w := Worker{}\n    v := os.Getenv("DEEP")\n'),
    (
        "return helper() + w.Run()",
        'os.WriteFile("out.txt", []byte(v), 0644)\n        return helper() + w.Run()',
    ),
)


def _go_io(files: dict[str, str]) -> dict[str, str]:
    text = files["a.go"]
    for old, new in _GO_IO:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return {**files, "a.go": text}


def _js_io(terms: int) -> dict[str, str]:
    rest = "".join(f" || x === {i}" for i in range(1, terms))
    return {
        "a.js": 'const fs = require("fs")\n\nfunction dispatch(x) {\n'
        + f"    const v = process.env.DEEP{rest}\n"
        + '    fs.writeFileSync("out.txt", v)\n}\n',
    }


def _py_io(terms: int) -> dict[str, str]:
    rest = "".join(f" or x == {i}" for i in range(1, terms))
    return {
        "a.py": "import os\n\n\ndef dispatch(x):\n"
        + f'    v = os.getenv("DEEP"){rest}\n'
        + '    with open("out.txt", "w") as out:\n        out.write(v)\n',
    }


def _py_conditional_io(levels: int) -> dict[str, str]:
    arms = "".join(f'"safe" if x == {i} else ' for i in range(1, levels))
    return {
        "a.py": "import os\n\n\ndef dispatch(x):\n"
        + f'    v = {arms}os.getenv("DEEP")\n'
        + '    with open("out.txt", "w") as out:\n        out.write(v)\n',
    }


def test_deep_functions_preserve_calls_and_flow_with_io_group(tmp_path: Path) -> None:
    io_cases: list[tuple[str, str, dict[str, str], CaptureSelection]] = [
        ("rust_else_if", "src.lib", _SOURCES[("rust", "else-if")](), _IO),
        ("cpp_or", "a", _SOURCES[("cpp", "or-chain")](), _IO),
        (
            "lua_else_if",
            "a",
            _lua(
                "if x == 0 then return 0\n"
                + "".join(
                    f"else if x == {i} then return {i}\n" for i in range(1, BRANCHES)
                )
                + "else return helper()\n"
                + "end\n" * BRANCHES
            ),
            _FLOW,
        ),
        (
            "js_else_if",
            "a",
            _js(
                _else_if(
                    "    if (x === {i}) {{",
                    "    }} else if (x === {i}) {{",
                    "return {i}",
                    BRANCHES,
                )
                + "\n    } else {\n        return helper()\n    }"
            ),
            _IO,
        ),
        (
            "py_or_chain",
            "a",
            _py(
                f"    if {_or_terms(TERMS, ' or ')}:\n        return helper()\n    return 0"
            ),
            _IO,
        ),
    ]
    for label, mod, files, cap in io_cases:
        (with_io, io_mock, updater), (without, plain_mock) = _index_both(
            tmp_path / label, files, cap
        )
        expected = _calls(without, plain_mock)
        assert (f"{mod}.dispatch", f"{mod}.helper") in expected, label
        assert _calls(with_io, io_mock) == expected, label
        assert updater.call_pass_failures == []

    flow_cases: list[tuple[str, dict[str, str], dict[str, str]]] = [
        ("go_else_if", _go_io(_SOURCES[("go", "else-if")]()), _go_io(_SHALLOW["go"]())),
        ("go_or", _go_io(_SOURCES[("go", "or-chain")]()), _go_io(_SHALLOW["go"]())),
        ("js_or_val", _js_io(TERMS), _js_io(2)),
        ("py_or_val", _py_io(TERMS), _py_io(2)),
        ("py_cond", _py_conditional_io(TERMS), _py_conditional_io(2)),
    ]
    for label, deep_files, shallow_files in flow_cases:
        (deep, deep_mock, updater), (without, plain_mock) = _index_both(
            tmp_path / f"flow_{label}" / "deep", deep_files
        )
        shallow, shallow_mock = (
            tmp_path / f"flow_{label}" / "shallow" / "deep",
            _MockIngestor(),
        )
        _index(shallow, shallow_files, shallow_mock, capture=_IO)
        flows = _edges(shallow, shallow_mock, cs.RelationshipType.FLOWS_TO)
        assert ("resource::ENV::DEEP", "resource::FILE::out.txt") in flows, label
        assert _edges(deep, deep_mock, cs.RelationshipType.FLOWS_TO) == flows, label
        assert _calls(deep, deep_mock) == _calls(without, plain_mock), label
        assert updater.call_pass_failures == []


class _Nested(NamedTuple):
    files: Callable[[str], dict[str, str]]
    opens: str
    closes: str
    inner: str

    def source(self, depth: int) -> dict[str, str]:
        return self.files(
            "".join(self.opens.format(i=i) + "\n" for i in range(depth))
            + f"{self.inner}\n"
            + f"{self.closes}\n" * depth
        )


def _c_family(
    path: str, header: str, fn: str, dispatch: str, io: str, footer: str = ""
) -> _Nested:
    def files(body: str) -> dict[str, str]:
        return {
            path: header
            + f"{fn.format(name='helper')} {{ return 1; }}\n"
            + f"{fn.format(name='other')} {{ return 2; }}\n"
            + f"{dispatch} {{\n{body}\n    return 0;\n}}\n"
            + f"{fn.format(name='simple')} {{ return other(); }}\n"
            + footer
        }

    x = "$x" if path.endswith(".php") else "x"
    return _Nested(files, f"if ({x} == {{i}}) {{{{", "}", f"{io}\nreturn helper();")


_NESTED_LANGS: dict[str, _Nested] = {
    "go": _Nested(
        lambda body: {
            "go.mod": _GO_MANIFEST,
            "a.go": 'package deep\n\nimport (\n\t"fmt"\n\t"os"\n)\n\n'
            + "func helper() int { return 1 }\nfunc other() int { return 2 }\n\n"
            + f"func dispatch(x int) int {{\n{body}\n\treturn 0\n}}\n\n"
            + "func simple() int { return other() }\n",
        },
        "if x == {i} {{",
        "}",
        'fmt.Println(os.Getenv("DEEP"))\nreturn helper()',
    ),
    "rust": _Nested(
        lambda body: {
            "Cargo.toml": _RS_MANIFEST,
            "src/lib.rs": "pub fn helper() -> u32 { 1 }\npub fn other() -> u32 { 2 }\n"
            + f"pub fn dispatch(x: u32) -> u32 {{\n{body}\n    0\n}}\n"
            + "pub fn simple() -> u32 { other() }\n",
        },
        "if x == {i} {{",
        "}",
        'println!("{:?}", std::env::var("DEEP"));\nreturn helper();',
    ),
    "cpp": _c_family(
        "a.cpp",
        "#include <cstdio>\n#include <cstdlib>\n",
        "int {name}()",
        "int dispatch(int x)",
        'printf("%s", std::getenv("DEEP"));',
    ),
    "c": _c_family(
        "a.c",
        "#include <stdio.h>\n#include <stdlib.h>\n",
        "int {name}(void)",
        "int dispatch(int x)",
        'printf("%s", getenv("DEEP"));',
    ),
    "java": _c_family(
        "A.java",
        "class A {\n",
        "static int {name}()",
        "static int dispatch(int x)",
        'System.out.println(System.getenv("DEEP"));',
        "}\n",
    ),
    "c_sharp": _c_family(
        "A.cs",
        "using System;\nclass A {\n",
        "static int {name}()",
        "static int dispatch(int x)",
        'Console.WriteLine(Environment.GetEnvironmentVariable("DEEP"));',
        "}\n",
    ),
    "javascript": _c_family(
        "a.js",
        "",
        "function {name}()",
        "function dispatch(x)",
        "console.log(process.env.DEEP);",
    ),
    "typescript": _c_family(
        "a.ts",
        "",
        "export function {name}(): number",
        "export function dispatch(x: number): number",
        "console.log(process.env.DEEP);",
    ),
    "php": _c_family(
        "a.php",
        "<?php\n",
        "function {name}()",
        "function dispatch($x)",
        "echo getenv('DEEP');",
    ),
    "scala": _Nested(
        lambda body: {
            "A.scala": "object A {\n  def helper(): Int = 1\n  def other(): Int = 2\n"
            + f"  def dispatch(x: Int): Int = {{\n{body}\n    0\n  }}\n"
            + "  def simple(): Int = other()\n}\n",
        },
        "if (x == {i}) {{",
        "}",
        'println(System.getenv("DEEP"))\nreturn helper()',
    ),
    "dart": _c_family(
        "a.dart",
        "import 'dart:io';\n",
        "int {name}()",
        "int dispatch(int x)",
        "print(Platform.environment['DEEP']);",
    ),
    "lua": _Nested(
        lambda body: _lua(f"{body}\nreturn 0"),
        "if x == {i} then",
        "end",
        'print(os.getenv("DEEP"))\nreturn helper()',
    ),
}


def _py_nested(depth: int) -> dict[str, str]:
    ifs = "".join(" " * (4 + i) + f"if x == {i}:\n" for i in range(depth))
    inner = " " * (4 + depth)
    body = f'{ifs}{inner}print(os.getenv("DEEP"))\n{inner}return helper()\n    return 0'
    return {"a.py": "import os\n\n\n" + _py(body)["a.py"]}


def test_deeply_nested_ifs_preserve_calls_and_flow_across_languages(
    tmp_path: Path,
) -> None:
    nested: dict[str, Callable[[int], dict[str, str]]] = {
        **{name: lang.source for name, lang in _NESTED_LANGS.items()},
        "python": _py_nested,
    }
    for lang, builder in nested.items():
        (deep, deep_mock, updater), (without, plain_mock) = _index_both(
            tmp_path / lang / "deep", builder(DEPTH), _FLOW
        )
        shallow, shallow_mock = tmp_path / lang / "shallow" / "deep", _MockIngestor()
        _index(shallow, builder(1), shallow_mock, capture=_FLOW)

        expected = _calls(without, plain_mock)
        assert any(
            "dispatch" in frm.lower() and "helper" in to.lower() for frm, to in expected
        ), lang
        assert _calls(deep, deep_mock) == expected, lang
        assert updater.call_pass_failures == []
        flows = _edges(shallow, shallow_mock, cs.RelationshipType.FLOWS_TO)
        assert any(
            src.startswith("resource::ENV::") and dst.startswith("resource::STDOUT::")
            for src, dst in flows
        ), lang
        assert _edges(deep, deep_mock, cs.RelationshipType.FLOWS_TO) == flows, lang


def test_lua_do_block_depth_direction_and_shadow_restoration(tmp_path: Path) -> None:
    def _lua_nested_do(depth: int) -> dict[str, str]:
        return _lua(
            "do\n" * depth
            + 'print(os.getenv("DEEP"))\nreturn helper()\n'
            + "end\n" * depth
            + "return 0"
        )

    def _has_env_stdout(root: Path, mock: _MockIngestor) -> bool:
        return any(
            src.startswith("resource::ENV::") and dst.startswith("resource::STDOUT::")
            for src, dst in _edges(root, mock, cs.RelationshipType.FLOWS_TO)
        )

    (deep, deep_mock, updater), (without, plain_mock) = _index_both(
        tmp_path / "do_deep", _lua_nested_do(DEPTH), _IO
    )
    shallow, shallow_mock = tmp_path / "do_shallow" / "deep", _MockIngestor()
    _index(shallow, _lua_nested_do(1), shallow_mock, capture=_IO)
    assert ("a.dispatch", "a.helper") in _calls(without, plain_mock)
    assert _calls(deep, deep_mock) == _calls(without, plain_mock)
    assert updater.call_pass_failures == []
    assert _has_env_stdout(shallow, shallow_mock)
    assert _edges(deep, deep_mock, cs.RelationshipType.FLOWS_TO) == _edges(
        shallow, shallow_mock, cs.RelationshipType.FLOWS_TO
    )

    for label, snippet, expected in (
        (
            "back",
            'local v = "clean"\ndo\n  print(v)\n  v = os.getenv("DEEP")\nend',
            False,
        ),
        ("fwd", 'do\n  local v = os.getenv("DEEP")\n  print(v)\nend', True),
        (
            "after_shadow",
            "do\n  local os = {}\n  local print = function() end\nend\n"
            'do end\nprint(os.getenv("DEEP"))',
            True,
        ),
        (
            "inside_shadow",
            'do\n  local os = {}\n  print(os.getenv("DEEP"))\nend',
            False,
        ),
    ):
        root, mock = tmp_path / label / "deep", _MockIngestor()
        _index(root, _lua(snippet), mock, capture=_IO)
        assert _has_env_stdout(root, mock) is expected, label


def test_sync_summary_call_pass_failure_reporting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.app_context, "console", Console(width=1000))

    def _start(failed: list[Path]) -> Result:
        def build(**kwargs: str) -> MagicMock:
            updater = MagicMock()
            updater.project_name = kwargs["project_name"]
            updater.skipped_because_in_sync = False
            updater.call_pass_failures = failed
            return updater

        connection = MagicMock()
        connection.__enter__.return_value = MagicMock()
        connection.__exit__.return_value = False
        with (
            patch("codebase_rag.cli.connect_memgraph", return_value=connection),
            patch("codebase_rag.graph_updater.GraphUpdater", side_effect=build),
            patch("codebase_rag.cli.load_parsers", return_value=({}, {})),
            patch("codebase_rag.cli._update_and_validate_models"),
        ):
            return CliRunner().invoke(
                app,
                [
                    "start",
                    "--no-start-stack",
                    "--repo-path",
                    str(tmp_path),
                    "--project-name",
                    "deep",
                    "--update-graph",
                ],
            )

    clean = _start([])
    assert clean.exit_code == 0
    assert "Call analysis failed" not in clean.output

    two = _start([tmp_path / "src/lib.rs", tmp_path / "go/a.go"])
    assert two.exit_code == 0
    assert (
        cs.CLI_MSG_CALL_PASS_FAILURES.format(count=2, files="go/a.go, src/lib.rs")
        in two.output
    )

    thirteen = _start([tmp_path / f"gen/f{i:02}.rs" for i in range(13)])
    assert thirteen.exit_code == 0
    shown = ", ".join(f"gen/f{i:02}.rs" for i in range(cs.CLI_CALL_PASS_FAILURES_SHOWN))
    capped = f"{shown}, " + cs.CLI_MSG_AND_MORE.format(count=3)
    assert (
        cs.CLI_MSG_CALL_PASS_FAILURES.format(count=13, files=capped) in thirteen.output
    )
