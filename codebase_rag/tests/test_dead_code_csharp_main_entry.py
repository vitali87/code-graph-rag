# C#'s `static Main` is the program entry point whatever its accessibility,
# as the compiler reads it (issue #2471). `dotnet new console` and most
# samples declare it without `public`, so only the `is_exported` rule ever
# kept it alive: every non-public Main, and everything only it calls, was
# reported dead (7 Main methods and 18 of 22 candidates on jbogard/MediatR).
from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import dead_code
from codebase_rag.dead_code import collect_dead_code, default_dead_code_config
from codebase_rag.types_defs import ResultRow
from evals.dead_code import cgr_dead_code

_METHOD = cs.NodeLabel.METHOD.value
_FUNCTION = cs.NodeLabel.FUNCTION.value
_CALLS = cs.RelationshipType.CALLS.value

_MAIN_QN = "proj.app.Program.App.Program.Main"
_HELPER_QN = "proj.app.Program.App.Program.Helper"
_ORPHAN_QN = "proj.app.Program.App.Program.Orphan"


class FakeIngestor:
    def __init__(self, nodes: list[ResultRow], rels: list[ResultRow]) -> None:
        self._nodes = nodes
        self._rels = rels

    def fetch_all(
        self, query: str, params: dict[str, str] | None = None
    ) -> list[ResultRow]:
        if query == cq.CYPHER_DEAD_CODE_NODES:
            return self._nodes
        return self._rels


def _row(
    qn: str,
    *,
    modifiers: list[str],
    return_type: str,
    param_types: list[str],
    label: str = _METHOD,
    path: str = "app/Program.cs",
    is_exported: bool = False,
) -> ResultRow:
    return {
        "label": label,
        "qualified_name": qn,
        "name": qn.split("(", 1)[0].rsplit(".", 1)[-1],
        "path": path,
        "start_line": 5,
        "end_line": 5,
        "decorators": [],
        "is_exported": is_exported,
        "overrides_external": False,
        "modifiers": modifiers,
        "return_type": return_type,
        "param_types": param_types,
    }


def _helper() -> ResultRow:
    return _row(_HELPER_QN, modifiers=["static"], return_type="void", param_types=[])


def _orphan() -> ResultRow:
    return _row(_ORPHAN_QN, modifiers=["static"], return_type="void", param_types=[])


def _calls(caller: str, callee: str, caller_label: str) -> ResultRow:
    return {
        "from_label": caller_label,
        "from_qn": caller,
        "rel_type": _CALLS,
        "to_label": _METHOD,
        "to_qn": callee,
    }


def _collect(nodes: list[ResultRow], rels: list[ResultRow]) -> set[str]:
    config = default_dead_code_config(include_tests=True, include_classes=False)
    return {
        str(row["qualified_name"])
        for row in collect_dead_code(FakeIngestor(nodes, rels), "proj", config)
    }


def _dead(main: ResultRow, label: str = _METHOD) -> set[str]:
    main_qn = str(main["qualified_name"])
    return _collect([main, _helper(), _orphan()], [_calls(main_qn, _HELPER_QN, label)])


# The shapes the issue lists, as the C# parser records them: no visibility
# modifier, so `is_exported` is False and only the entry-point rule can root
# them.
_ISSUE_SHAPES = [
    pytest.param(["static"], "void", [], id="static-void"),
    pytest.param(["static"], "Task", [], id="static-Task"),
    pytest.param(["static", "async"], "Task", ["string[]"], id="async-Task-args"),
    pytest.param(["static"], "int", [], id="static-int"),
    pytest.param(["static", "async"], "Task<int>", [], id="async-Task-int"),
    pytest.param(["private", "static"], "Task", ["string[]"], id="private-Task-args"),
]


def test_csharp_entry_signatures_and_spellings_root_main() -> None:
    for param in _ISSUE_SHAPES:
        modifiers, return_type, param_types = param.values
        main = _row(
            _MAIN_QN,
            modifiers=modifiers,
            return_type=return_type,
            param_types=param_types,
        )
        dead = _dead(main)
        assert _MAIN_QN not in dead
        assert _HELPER_QN not in dead
        assert _ORPHAN_QN in dead

    for return_type, param_types in [
        ("System.Threading.Tasks.Task", []),
        ("System.Threading.Tasks.Task<System.Int32>", []),
        ("global::System.Int32", []),
        ("Task < int >", []),
        ("void", ["String[]"]),
        ("void", ["System.String[]"]),
        ("void", ["params string[]"]),
        ("int", ["string[]?"]),
        ("int", ["string?[]"]),
        ("void", ["string [ ]"]),
        ("Task?", []),
        ("Task<int>?", []),
        ("System.Threading.Tasks.Task?", []),
        ("Task<System.Int32>?", []),
    ]:
        main = _row(
            _MAIN_QN,
            modifiers=["static"],
            return_type=return_type,
            param_types=param_types,
        )
        dead = _dead(main)
        assert _MAIN_QN not in dead, (
            return_type,
            param_types,
        )
        assert _HELPER_QN not in dead, (
            return_type,
            param_types,
        )

    for qn, path, param_types in [
        (
            "proj.app.Program.App.Program.Main(System.String[])",
            "app/Program.cs",
            ["System.String[]"],
        ),
        (
            "proj.app.Program.App.Program.Main(global::System.String[])",
            "app/Program.cs",
            ["global::System.String[]"],
        ),
        (
            "proj.app.Program.App.Program.Main(params System.String[])",
            "app/Program.cs",
            ["params System.String[]"],
        ),
        (
            "proj.src(1).Program.App.Program.Main(System.String[])",
            "src(1)/Program.cs",
            ["System.String[]"],
        ),
    ]:
        main = _row(
            qn,
            modifiers=["static"],
            return_type="void",
            param_types=param_types,
            path=path,
        )
        dead = _dead(main)
        assert qn not in dead, qn
        assert _HELPER_QN not in dead, qn

    public_main = _row(
        _MAIN_QN,
        modifiers=["public", "static"],
        return_type="void",
        param_types=["string[]"],
        is_exported=True,
    )
    dead = _dead(public_main)
    assert _MAIN_QN not in dead
    assert _HELPER_QN not in dead


def test_non_entry_signatures_and_non_csharp_stay_candidates() -> None:
    for name, modifiers, return_type, param_types in [
        ("Main", [], "void", []),
        ("Main", ["static"], "ValueTask", []),
        ("Main", ["static"], "Task<string>", []),
        ("Main", ["static"], "long", []),
        ("Main", ["static"], "int?", []),
        ("Main", ["static"], "Task<int?>", []),
        ("Main", ["static"], "string", []),
        ("Main", ["static"], "void", ["string"]),
        ("Main", ["static"], "void", ["int[]"]),
        ("Main", ["static"], "void", ["string[]", "int"]),
        ("main", ["static"], "void", []),
        ("MainAsync", ["static"], "Task", []),
    ]:
        qn = f"proj.app.Program.App.Program.{name}"
        dead = _dead(
            _row(
                qn,
                modifiers=modifiers,
                return_type=return_type,
                param_types=param_types,
            )
        )
        assert qn in dead, (name, return_type, param_types)
        assert _HELPER_QN in dead, (name, return_type, param_types)

    java_qn = "proj.app.Program.Main"
    assert java_qn in _dead(
        _row(
            java_qn,
            modifiers=["static"],
            return_type="void",
            param_types=[],
            path="app/Program.java",
        )
    )
    assert java_qn in _dead(
        _row(
            java_qn,
            modifiers=["static"],
            return_type="void",
            param_types=[],
            label=_FUNCTION,
        ),
        label=_FUNCTION,
    )


def test_java_serialization_hook_and_strip_param_list() -> None:
    qn = "proj.io.S.S.readObject(java.io.ObjectInputStream)"
    hook = _row(
        qn,
        modifiers=["private"],
        return_type="void",
        param_types=["java.io.ObjectInputStream"],
        path="io/S.java",
    )
    assert qn not in _collect([hook], []), qn

    for raw, expected in [
        ("p.A.Main(System.String[])", "p.A.Main"),
        ("p.A.Run(Dictionary<string, System.Int32>, int)", "p.A.Run"),
        ("p.A.Main((int, string))", "p.A.Main"),
        ("p.f(1).A.Main(string[])", "p.f(1).A.Main"),
        ("p.A.Main", "p.A.Main"),
        ("p.f(1).A.Main", "p.f(1).A.Main"),
        ("p.A.Main(int))", "p.A.Main(int))"),
    ]:
        assert dead_code._strip_param_list(raw) == expected


# End to end through the C# parser: the issue's six shapes, with file-scoped
# and block namespaces, each calling a helper.
_PROGRAMS = {
    "v1": "namespace V1;\nclass Program\n{\n"
    "    static void Main() { Helper(); }\n"
    "    static void Helper() { }\n}\n",
    "v2": "using System.Threading.Tasks;\nnamespace V2;\nclass Program\n{\n"
    "    static Task Main() { Helper(); return Task.CompletedTask; }\n"
    "    static void Helper() { }\n}\n",
    "v3": "using System.Threading.Tasks;\nnamespace V3;\nclass Program\n{\n"
    "    static async Task Main(string[] args) { Helper(); await Task.Yield(); }\n"
    "    static void Helper() { }\n}\n",
    "v4": "namespace V4;\nclass Program\n{\n"
    "    static int Main() { Helper(); return 0; }\n"
    "    static void Helper() { }\n}\n",
    "v5": "using System.Threading.Tasks;\nnamespace V5;\nclass Program\n{\n"
    "    static async Task<int> Main() { Helper(); await Task.Yield(); return 0; }\n"
    "    static void Helper() { }\n}\n",
    "v6": "using System.Threading.Tasks;\nnamespace V6\n{\n    class Program\n    {\n"
    "        static Task Main() { Helper(); return Task.CompletedTask; }\n"
    "        static void Helper() { }\n    }\n}\n",
    # Qualified parameter types land in the qn; a nullable-annotated Task
    # return is still a Task.
    "v7": "namespace V7;\nclass Program\n{\n"
    "    static void Main(System.String[] args) { Helper(); }\n"
    "    static void Helper() { }\n}\n",
    "v8": "namespace V8;\nclass Program\n{\n"
    "    static int Main(global::System.String[] args) { Helper(); return 0; }\n"
    "    static void Helper() { }\n}\n",
    "v9": "using System.Threading.Tasks;\nnamespace V9;\nclass Program\n{\n"
    "    static Task? Main() { Helper(); return Task.CompletedTask; }\n"
    "    static void Helper() { }\n}\n",
    "v10": "using System.Threading.Tasks;\nnamespace V10;\nclass Program\n{\n"
    "    static Task<int>? Main() { Helper(); return Task.FromResult(0); }\n"
    "    static void Helper() { }\n}\n",
}
_NOT_PROGRAMS = (
    "using System.Threading.Tasks;\nnamespace W;\n"
    "class Worker\n{\n"
    "    void Main() { Chore(); }\n"
    "    void Chore() { }\n}\n"
    "class Runner\n{\n"
    "    static ValueTask Main() { Step(); return default; }\n"
    "    static void Step() { }\n}\n"
    "class Probe\n{\n"
    "    static int? Main() { Poke(); return 0; }\n"
    "    static void Poke() { }\n}\n"
    "class Gauge\n{\n"
    "    static Task<int?> Main() { Read(); return Task.FromResult<int?>(0); }\n"
    "    static void Read() { }\n}\n"
)


def _write_programs(root: Path) -> Path:
    repo = root / "csmain"
    for folder, source in _PROGRAMS.items():
        (repo / folder).mkdir(parents=True)
        (repo / folder / "Program.cs").write_text(source, encoding="utf-8")
    (repo / "w").mkdir()
    (repo / "w" / "Worker.cs").write_text(_NOT_PROGRAMS, encoding="utf-8")
    return repo


def _members(dead: set[str], folder: str) -> set[str]:
    # `Class.Method` without any signature suffix, so the check does not
    # depend on how a method qn spells its parameters.
    prefix = f"proj.{folder}."
    return {
        ".".join(qn.split("(", 1)[0].rsplit(".", 2)[-2:])
        for qn in dead
        if qn.startswith(prefix)
    }


def test_parsed_main_methods_root_their_helpers(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_c_sharp")
    config = default_dead_code_config(include_tests=True, include_classes=False)

    dead = cgr_dead_code(_write_programs(tmp_path), "proj", config)

    for folder in _PROGRAMS:
        assert _members(dead, folder) == set(), (folder, sorted(dead))
    # Negative: an instance Main and ValueTask, int? and Task<int?> returns
    # are not entry points.
    assert _members(dead, "w") == {
        "Worker.Main",
        "Worker.Chore",
        "Runner.Main",
        "Runner.Step",
        "Probe.Main",
        "Probe.Poke",
        "Gauge.Main",
        "Gauge.Read",
    }, sorted(dead)
