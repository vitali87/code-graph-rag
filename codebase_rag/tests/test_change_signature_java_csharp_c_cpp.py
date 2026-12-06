"""Java, C#, C, and C++ dialects for `change_signature` (#1908) and accurate tool descriptions (#3671)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing.signature import SignatureRefused, change_signature
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tools import tool_descriptions as td
from codebase_rag.types_defs import PropertyValue, ResultRow
from evals.cgr_graph import _StatefulIngestor

PROJECT = "sigp"


def _require_language(language: cs.SupportedLanguage) -> None:
    parsers, _ = load_parsers()
    if language not in parsers:
        pytest.skip(f"{language.value} grammar not installed")


def _index(
    root: Path, files: dict[str, str]
) -> tuple[Path, _StatefulIngestor, GraphUpdater]:
    project_root = root / PROJECT
    project_root.mkdir(exist_ok=True)
    for rel, content in files.items():
        path = project_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=project_root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    return project_root, store, updater


def _fetch(
    store: _StatefulIngestor,
):
    def _query(
        query: str, params: Mapping[str, PropertyValue] | None = None
    ) -> list[ResultRow]:
        return store.fetch_all(query, dict(params) if params is not None else None)

    return _query


class TestJavaChangeSignature:
    def test_add_reorder_and_drop_with_contract_verification(
        self, temp_repo: Path
    ) -> None:
        _require_language(cs.SupportedLanguage.JAVA)
        root, store, updater = _index(
            temp_repo,
            {
                "Calc.java": (
                    "class Calc {\n"
                    "    public int add(int a, String b, int unused) {\n"
                    "        return a + b.length();\n"
                    "    }\n"
                    "    public int use() {\n"
                    '        return add(1, "x", 0) + this.add(2, "y", 0);\n'
                    "    }\n"
                    "}\n"
                )
            },
        )
        qn = f"{PROJECT}.Calc.Calc.add(int,String,int)"
        report = change_signature(
            root,
            _fetch(store),
            PROJECT,
            qn,
            ["b", "boolean flag", "a"],
            mapping={"flag": "=true"},
            reingest=updater.reingest,
        )
        assert report.applied, report.message
        assert report.verdict is not None, report.verdict
        assert report.verdict.ok, report.verdict
        text = (root / "Calc.java").read_text(encoding="utf-8")
        assert "public int add(String b, boolean flag, int a)" in text
        assert 'add("x", true, 1)' in text
        assert 'this.add("y", true, 2)' in text

    def test_java_override_hierarchy_updates_interface_and_impl(
        self, temp_repo: Path
    ) -> None:
        _require_language(cs.SupportedLanguage.JAVA)
        root, store, updater = _index(
            temp_repo,
            {
                "Greeter.java": (
                    "interface Greeter {\n    String greet(String who);\n}\n"
                ),
                "LoudGreeter.java": (
                    "class LoudGreeter implements Greeter {\n"
                    "    @Override\n"
                    "    public String greet(String who) {\n"
                    "        return who.toUpperCase();\n"
                    "    }\n"
                    "    public String run() {\n"
                    '        return greet("world");\n'
                    "    }\n"
                    "}\n"
                ),
            },
        )
        qn = f"{PROJECT}.LoudGreeter.LoudGreeter.greet(String)"
        report = change_signature(
            root,
            _fetch(store),
            PROJECT,
            qn,
            ["who", "int times"],
            mapping={"times": "=2"},
            reingest=updater.reingest,
        )
        assert report.applied, report.message
        assert report.verdict is not None, report.verdict
        assert report.verdict.ok, report.verdict
        assert "String greet(String who, int times);" in (
            root / "Greeter.java"
        ).read_text(encoding="utf-8")
        loud_text = (root / "LoudGreeter.java").read_text(encoding="utf-8")
        assert "public String greet(String who, int times)" in loud_text
        assert 'greet("world", 2)' in loud_text

    def test_java_refuses_varargs_constructor_rename_and_overload_collision(
        self, temp_repo: Path
    ) -> None:
        _require_language(cs.SupportedLanguage.JAVA)
        root, store, _updater = _index(
            temp_repo,
            {
                "Edge.java": (
                    "class Edge {\n"
                    "    Edge(int a) {}\n"
                    "    public int log(String... args) { return args.length; }\n"
                    "    public int calc(int a) { return a; }\n"
                    "    public int calc(int a, int b) { return a + b; }\n"
                    "}\n"
                )
            },
        )
        fetch = _fetch(store)
        with pytest.raises(SignatureRefused, match="not a plain parameter"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.Edge.Edge.log(String...)",
                ["int x"],
                dry_run=True,
            )
        with pytest.raises(
            SignatureRefused, match="already has that parameter signature"
        ):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.Edge.Edge.calc(int)",
                ["a", "int b"],
                mapping={"b": "=1"},
                dry_run=True,
            )
        with pytest.raises(
            SignatureRefused, match="renaming is not supported for Java"
        ):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.Edge.Edge.calc(int)",
                ["int value"],
                mapping={"value": "a"},
                dry_run=True,
            )


class TestCSharpChangeSignature:
    def test_positional_named_and_default_args_with_contract_verification(
        self, temp_repo: Path
    ) -> None:
        _require_language(cs.SupportedLanguage.CSHARP)
        root, store, updater = _index(
            temp_repo,
            {
                "Calc.cs": (
                    "class Calc {\n"
                    '    public int Add(int a, string b = "hi", int unused = 0) {\n'
                    "        return a + b.Length;\n"
                    "    }\n"
                    "    public int Use() {\n"
                    '        return Add(1, "x", 0) + this.Add(2, b: "y");\n'
                    "    }\n"
                    "}\n"
                )
            },
        )
        qn = f"{PROJECT}.Calc.Calc.Add(int, string, int)"
        report = change_signature(
            root,
            _fetch(store),
            PROJECT,
            qn,
            ["int a", 'string b = "hi"', "bool verbose = false"],
            mapping={"verbose": "=true"},
            reingest=updater.reingest,
        )
        assert report.applied, report.message
        assert report.verdict is not None, report.verdict
        assert report.verdict.ok, report.verdict
        text = (root / "Calc.cs").read_text(encoding="utf-8")
        assert 'public int Add(int a, string b = "hi", bool verbose = false)' in text
        assert 'Add(1, "x", true)' in text
        assert 'this.Add(2, b: "y", verbose: true)' in text

    def test_csharp_zero_arg_to_one_arg_updates_qn_and_refuses_modifiers(
        self, temp_repo: Path
    ) -> None:
        _require_language(cs.SupportedLanguage.CSHARP)
        root, store, updater = _index(
            temp_repo,
            {
                "Svc.cs": (
                    "class Svc {\n"
                    "    public int Ping() { return 1; }\n"
                    "    public int Run() { return Ping(); }\n"
                    "    public void Mut(ref int x) { x += 1; }\n"
                    "    public int Sum(params int[] xs) { return xs.Length; }\n"
                    "}\n"
                )
            },
        )
        fetch = _fetch(store)
        report = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.Svc.Svc.Ping",
            ["int retries"],
            mapping={"retries": "=3"},
            reingest=updater.reingest,
        )
        assert report.applied, report.message
        assert report.verdict is not None, report.verdict
        assert report.verdict.ok, report.verdict
        text = (root / "Svc.cs").read_text(encoding="utf-8")
        assert "public int Ping(int retries)" in text
        assert "return Ping(3);" in text

        with pytest.raises(SignatureRefused, match="not a plain parameter"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.Svc.Svc.Mut(int)",
                ["int x"],
                dry_run=True,
            )
        with pytest.raises(SignatureRefused, match="not a plain parameter"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.Svc.Svc.Sum(int[])",
                ["int x"],
                dry_run=True,
            )


class TestCChangeSignature:
    def test_c_pointer_params_void_zero_arg_and_contract_verification(
        self, temp_repo: Path
    ) -> None:
        _require_language(cs.SupportedLanguage.C)
        root, store, updater = _index(
            temp_repo,
            {
                "math.c": (
                    "int add(int a, const char *b, int unused) {\n"
                    "    return a + (b != 0);\n"
                    "}\n"
                    "int use(void) {\n"
                    '    return add(1, "x", 9);\n'
                    "}\n"
                )
            },
        )
        fetch = _fetch(store)
        report = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.math.add",
            ["b", "int scale", "a"],
            mapping={"scale": "=2"},
            reingest=updater.reingest,
        )
        assert report.applied, report.message
        assert report.verdict is not None, report.verdict
        assert report.verdict.ok, report.verdict
        text = (root / "math.c").read_text(encoding="utf-8")
        assert "int add(const char *b, int scale, int a)" in text
        assert 'add("x", 2, 1)' in text

        # Adding a parameter to a `(void)` function replaces `(void)`.
        void_report = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.math.use",
            ["int flag"],
            reingest=updater.reingest,
        )
        assert void_report.applied, void_report.message
        assert "int use(int flag)" in (root / "math.c").read_text(encoding="utf-8")

    def test_c_refuses_variadic_and_dropped_still_used(self, temp_repo: Path) -> None:
        _require_language(cs.SupportedLanguage.C)
        root, store, _updater = _index(
            temp_repo,
            {
                "edge.c": (
                    "int fmt(const char *s, ...) { return s != 0; }\n"
                    "int keep(int a, int b) { return a + b; }\n"
                )
            },
        )
        fetch = _fetch(store)
        with pytest.raises(SignatureRefused, match="not a plain parameter"):
            change_signature(
                root, fetch, PROJECT, f"{PROJECT}.edge.fmt", ["s"], dry_run=True
            )
        with pytest.raises(SignatureRefused, match="body still uses `b`"):
            change_signature(
                root, fetch, PROJECT, f"{PROJECT}.edge.keep", ["a"], dry_run=True
            )


class TestCppChangeSignature:
    def test_cpp_free_function_and_inline_method_with_default_and_ref(
        self, temp_repo: Path
    ) -> None:
        _require_language(cs.SupportedLanguage.CPP)
        root, store, updater = _index(
            temp_repo,
            {
                "calc.cpp": (
                    "class Calc {\n"
                    "public:\n"
                    "    int add(int a, const int &b = 0) { return a + b; }\n"
                    "    int use() { return add(1, 2) + this->add(3); }\n"
                    "};\n"
                    "int free_add(int a, int b) { return a + b; }\n"
                    "int call_free() { return free_add(4, 5); }\n"
                )
            },
        )
        fetch = _fetch(store)
        method_report = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.calc.Calc.add",
            ["a", "b", "int factor = 1"],
            mapping={"factor": "=10"},
            reingest=updater.reingest,
        )
        assert method_report.applied, method_report.message
        assert method_report.verdict is not None, method_report.verdict
        assert method_report.verdict.ok, method_report.verdict
        text = (root / "calc.cpp").read_text(encoding="utf-8")
        assert "int add(int a, const int &b = 0, int factor = 1)" in text
        assert "add(1, 2, 10)" in text
        # `this->add(3)` omitted optional `b`, so it cannot place `factor=10`
        # after an omitted positional parameter and stays cleanly unmapped.
        assert "this->add(3)" in text
        assert len(method_report.unmapped) == 1

        free_report = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.calc.free_add",
            ["b", "a"],
            reingest=updater.reingest,
        )
        assert free_report.applied, free_report.message
        assert "free_add(5, 4)" in (root / "calc.cpp").read_text(encoding="utf-8")

    def test_cpp_refuses_constructor_operator_and_rename(self, temp_repo: Path) -> None:
        _require_language(cs.SupportedLanguage.CPP)
        root, store, _updater = _index(
            temp_repo,
            {
                "ops.cpp": (
                    "struct Box {\n"
                    "    int v;\n"
                    "    Box(int x) : v(x) {}\n"
                    "    int operator+(int rhs) { return v + rhs; }\n"
                    "    int bump(int x) { return v + x; }\n"
                    "};\n"
                )
            },
        )
        fetch = _fetch(store)
        with pytest.raises(
            SignatureRefused, match="renaming is not supported for C\\+\\+"
        ):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.ops.Box.bump",
                ["int y"],
                mapping={"y": "x"},
                dry_run=True,
            )


def test_change_signature_descriptions_document_language_forms_and_limits() -> None:
    """Issue #3671: tool and parameter descriptions match accepted syntax and limits."""
    assert "JavaScript, which takes no type annotations" in td.MCP_CHANGE_SIGNATURE
    assert "Python only" in td.MCP_CHANGE_SIGNATURE
    assert "constructors, getters, setters" in td.MCP_CHANGE_SIGNATURE
    for lang in (
        "Python",
        "JavaScript",
        "TypeScript",
        "Go",
        "Rust",
        "Java",
        "C#",
        "C++",
    ):
        assert lang in td.MCP_CHANGE_SIGNATURE
    assert "JavaScript, which takes no type annotations" in td.MCP_PARAM_NEW_PARAMS
    assert "`name` and `name = default`" in td.MCP_PARAM_NEW_PARAMS
