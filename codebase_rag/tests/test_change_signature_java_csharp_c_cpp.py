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

    def test_c_cpp_prototypes_header_refs_and_csharp_named_and_bare_qn(
        self, temp_repo: Path
    ) -> None:
        _require_language(cs.SupportedLanguage.C)
        _require_language(cs.SupportedLanguage.CPP)
        _require_language(cs.SupportedLanguage.CSHARP)
        root, store, updater = _index(
            temp_repo,
            {
                # C: same-file forward decl + separate header with unnamed params + VLA ref.
                "api.h": "int sum_vals(int, int);\n",
                "other_priv.c": (
                    "static int fwd(int a);\nstatic int fwd(int a) { return a + 99; }\n"
                ),
                "api.c": (
                    '#include "api.h"\n'
                    "int fwd(int a);\n"
                    "int fwd(int a) { return a; }\n"
                    "int sum_vals(int a, int b) { return a + b; }\n"
                    "int use_api(void) { return fwd(1) + sum_vals(2, 3); }\n"
                    "int vla_fn(int n, int a[n]) { return a[0]; }\n"
                    "int kr();\n"
                    "int kr(int x) { return x; }\n"
                ),
                # C++: out-of-line class member in .hpp/.cpp + overload + trailing decltype.
                "box.hpp": (
                    "struct Box {\n"
                    "    int scale(int a, int b);\n"
                    "    int mul(int a, int b);\n"
                    "    int mul(double x);\n"
                    "};\n"
                ),
                "box.cpp": (
                    '#include "box.hpp"\n'
                    "int Box::scale(int a, int b) { return a * b; }\n"
                    "int Box::mul(int a, int b) { return a * b; }\n"
                    "int use_box(Box &b) { return b.scale(3, 4); }\n"
                    "auto trailing(int x) -> decltype(x) { return 0; }\n"
                ),
                "inc_utils.h": "static int inc_fn(int x);\n",
                "commented_priv.h": "static int inc_fn(int x);\n",
                "uninc_priv.h": "static int inc_fn(int x);\n",
                "inc_utils.cpp": (
                    '#include "inc_utils.h"\n'
                    "/*\n"
                    '#include "commented_priv.h"\n'
                    "*/\n"
                    "int inc_fn(int x) { return x + 1; }\n"
                ),
                "shared_priv.h": "static int shared_fn(int x);\n",
                "shared_a.c": (
                    '#include "shared_priv.h"\n'
                    "static int shared_fn(int x) { return x; }\n"
                ),
                "shared_b.c": (
                    '#include "shared_priv.h"\n'
                    "static int shared_fn(int x) { return x + 2; }\n"
                ),
                # C#: in-position named + positional call, and dropping all params to bare QN.
                "Calc.cs": (
                    "public class Calc {\n"
                    "    public int M(int a, int b = 0) => a + b;\n"
                    "    public int DropAll(int unused) => 42;\n"
                    "    public int Collide(int unused) => 1;\n"
                    "    public int Collide() => 2;\n"
                    "    public int Use() => M(a: 1, 2) + DropAll(9);\n"
                    "}\n"
                ),
            },
        )
        fetch = _fetch(store)

        # 1. C: same-file forward decl updates alongside definition and call.
        fwd_report = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.api.fwd",
            ["a", "int scale"],
            mapping={"scale": "=2"},
            reingest=updater.reingest,
        )
        assert fwd_report.applied, fwd_report.message
        assert fwd_report.verdict is not None
        assert fwd_report.verdict.ok
        api_c = (root / "api.c").read_text(encoding="utf-8")
        assert "int fwd(int a, int scale);" in api_c
        assert "int fwd(int a, int scale) { return a; }" in api_c
        assert "fwd(1, 2)" in api_c
        # Private `static int fwd(int a);` in another translation unit must stay untouched.
        assert "static int fwd(int a);" in (root / "other_priv.c").read_text(
            encoding="utf-8"
        )

        # 2. C: separate header prototype preserves unnamed params and adds new param.
        sum_report = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.api.sum_vals",
            ["b", "a", "int bias"],
            mapping={"bias": "=0"},
            reingest=updater.reingest,
        )
        assert sum_report.applied, sum_report.message
        assert sum_report.verdict is not None
        assert sum_report.verdict.ok
        assert "int sum_vals(int, int, int bias);" in (root / "api.h").read_text(
            encoding="utf-8"
        )
        assert "int sum_vals(int b, int a, int bias)" in (root / "api.c").read_text(
            encoding="utf-8"
        )

        # 3. C: VLA reference in kept parameter refuses dropping `n`; K&R prototype refuses.
        with pytest.raises(SignatureRefused, match="still uses"):
            change_signature(
                root, fetch, PROJECT, f"{PROJECT}.api.vla_fn", ["a"], dry_run=True
            )
        with pytest.raises(SignatureRefused, match="cannot be updated safely"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.api.kr",
                ["x", "int y"],
                mapping={"y": "=1"},
                dry_run=True,
            )

        # 4. C++: out-of-line members update header declarations (default ONLY on header),
        #    rewrite exact call sites, and leave unrelated overloads (`mul(double)`) alone.
        scale_report = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.box.hpp.Box.scale",
            ["a", "b", "int extra = 1"],
            mapping={"extra": "=5"},
            reingest=updater.reingest,
        )
        assert scale_report.applied, scale_report.message
        assert scale_report.verdict is not None
        assert scale_report.verdict.ok
        mul_report = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.box.hpp.Box.mul",
            ["a", "b", "int extra = 1"],
            mapping={"extra": "=5"},
            reingest=updater.reingest,
        )
        assert mul_report.applied, mul_report.message
        assert mul_report.verdict is not None
        assert mul_report.verdict.ok
        box_hpp = (root / "box.hpp").read_text(encoding="utf-8")
        box_cpp = (root / "box.cpp").read_text(encoding="utf-8")
        assert "int scale(int a, int b, int extra = 1);" in box_hpp
        assert "int mul(int a, int b, int extra = 1);" in box_hpp
        assert "int mul(double x);" in box_hpp
        assert "int Box::scale(int a, int b, int extra) {" in box_cpp
        assert "int Box::mul(int a, int b, int extra) {" in box_cpp
        assert "b.scale(3, 4, 5)" in box_cpp

        # 4b. Included header with `static int inc_fn(int x);` updates with its TU,
        #     while an unincluded header's `static int inc_fn(int x);` stays untouched.
        inc_report = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.inc_utils.inc_fn",
            ["x", "int bias"],
            mapping={"bias": "=0"},
            reingest=updater.reingest,
        )
        assert inc_report.applied, inc_report.message
        assert inc_report.verdict is not None
        assert inc_report.verdict.ok
        assert "static int inc_fn(int x, int bias);" in (
            root / "inc_utils.h"
        ).read_text(encoding="utf-8")
        assert "int inc_fn(int x, int bias) { return x + 1; }" in (
            root / "inc_utils.cpp"
        ).read_text(encoding="utf-8")
        assert "static int inc_fn(int x);" in (root / "uninc_priv.h").read_text(
            encoding="utf-8"
        )
        assert "static int inc_fn(int x);" in (root / "commented_priv.h").read_text(
            encoding="utf-8"
        )

        # 4c. Private `static` declaration in a header shared by another TU refuses.
        with pytest.raises(SignatureRefused, match="shared header"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.shared_a.shared_fn",
                ["x", "int y"],
                mapping={"y": "=1"},
                dry_run=True,
            )

        # 5. C++: trailing return type `decltype(x)` refuses dropping `x`.
        with pytest.raises(SignatureRefused, match="still uses"):
            change_signature(
                root, fetch, PROJECT, f"{PROJECT}.box.trailing", [], dry_run=True
            )

        # 6. C#: in-position named + positional `M(a: 1, 2)` preserves BOTH values.
        cs_named = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.Calc.Calc.M(int, int)",
            ["a", "b", "bool flag = true"],
            mapping={"flag": "=true"},
            reingest=updater.reingest,
        )
        assert cs_named.applied, cs_named.message
        assert cs_named.verdict is not None
        assert cs_named.verdict.ok
        calc_cs = (root / "Calc.cs").read_text(encoding="utf-8")
        assert "M(a: 1, b: 2, flag: true)" in calc_cs

        # 7. C#: dropping all parameters predicts bare QN `Calc.DropAll` and passes contract.
        cs_drop = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.Calc.Calc.DropAll(int)",
            [],
            reingest=updater.reingest,
        )
        assert cs_drop.applied, cs_drop.message
        assert cs_drop.verdict is not None
        assert cs_drop.verdict.ok
        calc_cs = (root / "Calc.cs").read_text(encoding="utf-8")
        assert "public int DropAll() => 42;" in calc_cs
        assert "DropAll()" in calc_cs

        # 8. C#: dropping all parameters onto an existing parameterless overload refuses.
        with pytest.raises(
            SignatureRefused, match="already has that parameter signature"
        ):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.Calc.Calc.Collide(int)",
                [],
                dry_run=True,
            )

        # 9. C: reordering `int f(int n, int a[n])` to `["a", "n"]` refuses.
        with pytest.raises(SignatureRefused, match="references `n`"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.api.vla_fn",
                ["a", "n"],
                dry_run=True,
            )

    def test_java_erasure_and_csharp_property_reorder_struct_constraint_and_explicit_impl(
        self, temp_repo: Path
    ) -> None:
        _require_language(cs.SupportedLanguage.JAVA)
        _require_language(cs.SupportedLanguage.CSHARP)
        root, store, updater = _index(
            temp_repo,
            {
                "Erasure.java": (
                    "import java.util.List;\n"
                    "import java.util.Set;\n"
                    "public class Erasure {\n"
                    "    public int m(Set<Integer> xs) { return xs.size(); }\n"
                    "    public int m(List<String> xs) { return xs.size(); }\n"
                    "}\n"
                ),
                "Advanced.cs": (
                    "public interface IFoo {\n"
                    "    void Run(int x);\n"
                    "}\n"
                    "public class Impl : IFoo {\n"
                    "    void IFoo.Run(int x) {}\n"
                    "}\n"
                    "public class Box<T> where T : struct {\n"
                    "    public int Show(T x) => 1;\n"
                    "}\n"
                    "public class Props {\n"
                    "    public int P => 1;\n"
                    "    public int Q => 2;\n"
                    "    public int F(int a, int b) => a + b;\n"
                    "    public int Use() => F(P, Q) + F(1, 2);\n"
                    "}\n"
                ),
            },
        )
        fetch = _fetch(store)

        # 1. Java: generic erasure collision `m(List<Integer>)` vs `m(List<String>)` refuses.
        with pytest.raises(
            SignatureRefused, match="already has that parameter signature"
        ):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.Erasure.Erasure.m(Set<Integer>)",
                ["List<Integer> xs"],
                dry_run=True,
            )

        # 2. C#: `class Box<T> where T : struct` keeps `T?` in predicted QN `Show(T?)`.
        struct_report = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.Advanced.Box.Show(T)",
            ["T? x"],
            reingest=updater.reingest,
        )
        assert struct_report.applied, struct_report.message
        assert struct_report.verdict is not None
        assert struct_report.verdict.ok
        assert "public int Show(T? x) => 1;" in (root / "Advanced.cs").read_text(
            encoding="utf-8"
        )

        # 3. C#: explicit interface implementation `void IFoo.Run(int x)` updates QN `IFoo#Run(...)`.
        explicit_report = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.Advanced.Impl.IFoo#Run(int)",
            ["x", 'string tag = ""'],
            mapping={"tag": '="ok"'},
            reingest=updater.reingest,
        )
        assert explicit_report.applied, explicit_report.message
        assert explicit_report.verdict is not None
        assert explicit_report.verdict.ok
        adv = (root / "Advanced.cs").read_text(encoding="utf-8")
        assert 'void IFoo.Run(int x, string tag = "") {}' in adv

        # 4. C#: reordering F(P, Q) leaves potentially effectful property-getter call unmapped,
        #    while reordering literal call F(1, 2) -> F(2, 1) succeeds.
        prop_report = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.Advanced.Props.F(int, int)",
            ["b", "a"],
            reingest=updater.reingest,
        )
        assert prop_report.applied, prop_report.message
        assert len(prop_report.unmapped) == 1
        adv = (root / "Advanced.cs").read_text(encoding="utf-8")
        assert "F(P, Q) + F(2, 1)" in adv

    def test_c_cpp_linkage_ambiguous_include_defaults_retype_and_java_typevar_erasure(
        self, temp_repo: Path
    ) -> None:
        _require_language(cs.SupportedLanguage.C)
        _require_language(cs.SupportedLanguage.CPP)
        _require_language(cs.SupportedLanguage.JAVA)
        root, store, updater = _index(
            temp_repo,
            {
                # 1. Inherited internal linkage (`static` then `extern` in another TU).
                "main_ext.c": "int ext_fn(int x) { return x; }\n",
                "other_ext.c": (
                    "static int ext_fn(int x) { return x + 1; }\n"
                    "extern int ext_fn(int x);\n"
                ),
                # 2. Ambiguous angle-bracket `#include <dup.h>` with two private headers.
                "dup.h": "static int amb_fn(int x);\n",
                "include/dup.h": "static int amb_fn(int x);\n",
                "src/ambig.c": ("#include <dup.h>\nint amb_fn(int x) { return x; }\n"),
                # 2b. Another TU with ambiguous `<sh.h>` referencing `inc/sh.h` refuses.
                "inc/sh.h": "static int sh_amb(int x);\n",
                "alt/sh.h": "static int sh_amb(int x);\n",
                "a_amb.c": (
                    '#include "inc/sh.h"\nstatic int sh_amb(int x) { return x; }\n'
                ),
                "b_amb.c": (
                    "#include <sh.h>\nstatic int sh_amb(int x) { return x + 1; }\n"
                ),
                # 3. C retype updates prototype too + rendered VLA dependency checks + C++ pack call.
                "c_cases.c": (
                    "int retype_fn(int x);\n"
                    "int retype_fn(int x) { return x; }\n"
                    "int diff_names(int size, int *n);\n"
                    "int diff_names(int n, int *a) { return *a; }\n"
                    "int unnamed_proto(int, int *n);\n"
                    "int unnamed_proto(int n, int *a) { return *a; }\n"
                    "int arr_proto(int count, int *p);\n"
                    "int arr_proto(int n, int *a) { return a[0]; }\n"
                    "typedef long Count;\n"
                    "int td_shadow(int Count, int other);\n"
                    "int td_shadow(int x, int y) { return x + y; }\n"
                    "enum { k = 4 };\n"
                    "int vla_proto(int k, int *a);\n"
                    "int vla_proto(int sz, int *a) { return *a; }\n"
                    "int dep_fn(int n, int *a) { return a[0]; }\n"
                    "int undep_fn(int n, int a[n]) { return a[0]; }\n"
                    "int c_pack(int a, int unused) { return a; }\n"
                ),
                "pub_cpp.cpp": "int pub_ov(int x) { return x; }\n",
                "other_cpp.cpp": (
                    "int pub_ov(int x);\n"
                    "static int pub_ov(double d) { return (int)d; }\n"
                ),
                "pack_caller.cpp": (
                    'extern "C" int c_pack(int a, int unused);\n'
                    "template <typename... Args>\n"
                    "int call_pack(Args... xs) { return c_pack(xs...); }\n"
                ),
                # 4. C++ equivalent overload types, template-arg cv preservation, default owner, trailing decl.
                "cpp_cases.cpp": (
                    "template <typename T> struct TBox { T v; };\n"
                    "int tpl_ov(TBox<unsigned const int> b);\n"
                    "int tpl_ov(TBox<unsigned int> b) { return (int)b.v; }\n"
                    "int ptr_ov(int * const *p);\n"
                    "int ptr_ov(int ** const p) { return **p; }\n"
                    "int paren_ptr(int *p);\n"
                    "int paren_ptr(int (* const p)) { return *p; }\n"
                    "int cmp_ov(long x) { return (int)x; }\n"
                    "int cmp_ov(decltype(1 < 2) const b) { return b ? 1 : 0; }\n"
                    "int drop_def(int count, int x = sizeof(count));\n"
                    "int drop_def(int n, int x) { return x; }\n"
                    "int ov(long x) { return (int)x; }\n"
                    "int ov(signed int x) { return x; }\n"
                    "int def_fn(int x = 1);\n"
                    "int def_fn(int x) { return x; }\n"
                    "int after_fn(int x) { return x; }\n"
                    "int use_after() { return after_fn(1); }\n"
                    "int after_fn(int x);\n"
                ),
                # 5. Java generic type-variable bound erasure, lexical scope, and retype overload safety.
                "Bounds.java": (
                    "public class Bounds {\n"
                    "    public void m(int x) {}\n"
                    "    public <T extends Number> void m(T x) {}\n"
                    "}\n"
                ),
                "Scoped.java": (
                    "public class Scoped<T extends Number, U extends T> {\n"
                    "    public void m(int x) {}\n"
                    "    public <T extends CharSequence> void m(U x) {}\n"
                    "}\n"
                ),
                "Redirect.java": (
                    "public class Redirect {\n"
                    "    public int r(int x) { return 1; }\n"
                    "    public int r(long x) { return 2; }\n"
                    "    public int b(boolean x) { return 1; }\n"
                    "    public int b(long x) { return 2; }\n"
                    "    public int s(int x) { return 1; }\n"
                    "    public int s(String x) { return 2; }\n"
                    "    public int use() { return r(1) + b(1) + s(1); }\n"
                    "}\n"
                ),
            },
        )
        fetch = _fetch(store)

        # 1. `other_ext.c`'s `extern int ext_fn(int x);` inherits internal linkage and stays untouched.
        ext_rep = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.main_ext.ext_fn",
            ["x", "int y"],
            mapping={"y": "=0"},
            reingest=updater.reingest,
        )
        assert ext_rep.applied, ext_rep.message
        assert "extern int ext_fn(int x);" in (root / "other_ext.c").read_text(
            encoding="utf-8"
        )

        # 2. Ambiguous `<dup.h>` private header refuses instead of guessing root `dup.h`.
        with pytest.raises(SignatureRefused, match="ambiguous include"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.src.ambig.amb_fn",
                ["x", "int y"],
                mapping={"y": "=1"},
                dry_run=True,
            )

        # 2b. Private header also matched ambiguously by another TU (`<sh.h>`) refuses.
        with pytest.raises(SignatureRefused, match="also included by"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.a_amb.sh_amb",
                ["x", "int y"],
                mapping={"y": "=1"},
                dry_run=True,
            )

        # 3a. C explicit retype `["long x"]` updates BOTH prototype and definition.
        retype_rep = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.c_cases.retype_fn",
            ["long x"],
            reingest=updater.reingest,
        )
        assert retype_rep.applied, retype_rep.message
        c_cases = (root / "c_cases.c").read_text(encoding="utf-8")
        assert "int retype_fn(long x);" in c_cases
        assert "int retype_fn(long x) { return x; }" in c_cases

        # 3a2. Retyping preserves prototype parameter names (`size` vs `n`) so names never collide.
        diff_rep = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.c_cases.diff_names",
            ["long n", "a"],
            reingest=updater.reingest,
        )
        assert diff_rep.applied, diff_rep.message
        c_cases = (root / "c_cases.c").read_text(encoding="utf-8")
        assert "int diff_names(long size, int *n);" in c_cases
        assert "int diff_names(long n, int *a) { return *a; }" in c_cases

        # 3a3. Adding a param colliding with a prototype's own param name refuses.
        with pytest.raises(SignatureRefused, match="declares `size` more than once"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.c_cases.diff_names",
                ["n", "a", "int size"],
                mapping={"size": "=0"},
                dry_run=True,
            )

        # 3a3b. Retyping an unnamed prototype param keeps it unnamed so it cannot collide.
        unnamed_rep = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.c_cases.unnamed_proto",
            ["long n", "a"],
            reingest=updater.reingest,
        )
        assert unnamed_rep.applied, unnamed_rep.message
        c_cases = (root / "c_cases.c").read_text(encoding="utf-8")
        assert "int unnamed_proto(long, int *n);" in c_cases
        assert "int unnamed_proto(long n, int *a) { return *a; }" in c_cases

        # 3a3c. Reordering refuses when the rendered prototype introduces a VLA param dependency.
        with pytest.raises(SignatureRefused, match="references `k`"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.c_cases.vla_proto",
                ["int a[k]", "sz"],
                dry_run=True,
            )

        # 3a3d. Retyping `a` to `int a[n]` refuses when prototype names `n` as `count`,
        #       while independent `long *a` succeeds and preserves `count` and `p`.
        with pytest.raises(SignatureRefused, match="cannot be updated safely"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.c_cases.arr_proto",
                ["n", "int a[n]"],
                dry_run=True,
            )
        arr_rep = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.c_cases.arr_proto",
            ["n", "long *a"],
            reingest=updater.reingest,
        )
        assert arr_rep.applied, arr_rep.message
        c_cases = (root / "c_cases.c").read_text(encoding="utf-8")
        assert "int arr_proto(int count, long *p);" in c_cases
        assert "int arr_proto(int n, long *a) { return a[0]; }" in c_cases

        # 3a3e. Retargeted prototype param name (`Count`) cannot shadow a typedef used later.
        with pytest.raises(SignatureRefused, match="cannot be updated safely"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.c_cases.td_shadow",
                ["Count x", "Count y"],
                dry_run=True,
            )

        # 3a4. C++ file with public `int pub_ov(int);` and unrelated `static int pub_ov(double)`
        #      still updates the public declaration while leaving the private overload alone.
        pub_rep = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.pub_cpp.pub_ov",
            ["x", "int y"],
            mapping={"y": "=0"},
            reingest=updater.reingest,
        )
        assert pub_rep.applied, pub_rep.message
        other_cpp = (root / "other_cpp.cpp").read_text(encoding="utf-8")
        assert "int pub_ov(int x, int y);" in other_cpp
        assert "static int pub_ov(double d) { return (int)d; }" in other_cpp

        # 3b. Rendered VLA dependency `["int a[n]", "n"]` refuses; removing VLA `["int *a", "n"]` passes.
        with pytest.raises(SignatureRefused, match="references `n`"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.c_cases.dep_fn",
                ["int a[n]", "n"],
                dry_run=True,
            )
        undep_rep = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.c_cases.undep_fn",
            ["int *a", "n"],
            reingest=updater.reingest,
        )
        assert undep_rep.applied, undep_rep.message
        assert "int undep_fn(int *a, int n)" in (root / "c_cases.c").read_text(
            encoding="utf-8"
        )

        # 3c. C++ pack expansion call `c_pack(xs...)` to C function is reported unmapped.
        pack_rep = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.c_cases.c_pack",
            ["a"],
            dry_run=True,
        )
        assert len(pack_rep.unmapped) == 1

        # 4a0. C++ template-argument cv-qualifier distinguishes `TBox<unsigned const int>`
        #      from `TBox<unsigned int>`, leaving the const-arg forward decl untouched.
        tpl_rep = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.cpp_cases.tpl_ov",
            ["b", "int extra"],
            mapping={"extra": "=0"},
            reingest=updater.reingest,
        )
        assert tpl_rep.applied, tpl_rep.message
        cpp_src = (root / "cpp_cases.cpp").read_text(encoding="utf-8")
        assert "int tpl_ov(TBox<unsigned const int> b);" in cpp_src
        assert (
            "int tpl_ov(TBox<unsigned int> b, int extra) { return (int)b.v; }"
            in cpp_src
        )

        # 4a0b. Nested pointer cv (`int * const *p`) is distinct from `int ** const p`.
        ptr_rep = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.cpp_cases.ptr_ov",
            ["p", "int extra"],
            mapping={"extra": "=0"},
            reingest=updater.reingest,
        )
        assert ptr_rep.applied, ptr_rep.message
        cpp_src = (root / "cpp_cases.cpp").read_text(encoding="utf-8")
        assert "int ptr_ov(int * const *p);" in cpp_src
        assert "int ptr_ov(int ** const p, int extra) { return **p; }" in cpp_src

        # 4a0c. Parenthesized top-level pointer cv (`int (* const p)`) matches `int *p`.
        paren_rep = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.cpp_cases.paren_ptr",
            ["p", "int extra"],
            mapping={"extra": "=0"},
            reingest=updater.reingest,
        )
        assert paren_rep.applied, paren_rep.message
        cpp_src = (root / "cpp_cases.cpp").read_text(encoding="utf-8")
        assert "int paren_ptr(int *p, int extra);" in cpp_src
        assert "int paren_ptr(int (* const p), int extra) { return *p; }" in cpp_src

        # 4a0d. Overlapping omission spans (e.g. outer paren + full parenthesized name) merge cleanly.
        from codebase_rag.editing.signature_c_proto import _slice_omitting

        assert (
            _slice_omitting(b"int (proto)", 0, 11, [(4, 5), (4, 11), (10, 11)]).strip()
            == b"int"
        )

        # 4a. C++ equivalent canonical type collision (`int` vs `signed int`) refuses.
        # 4a1. `decltype(1 < 2) const` strips top-level `const` despite `<` inside parens.
        with pytest.raises(
            SignatureRefused, match="already has that parameter signature"
        ):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.cpp_cases.cmp_ov",
                ["decltype(1 < 2) x"],
                dry_run=True,
            )

        # 4a2. Carried prototype default referencing a dropped prototype param (`count`) refuses.
        with pytest.raises(SignatureRefused, match="cannot be updated safely"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.cpp_cases.drop_def",
                ["x"],
                dry_run=True,
            )
        with pytest.raises(
            SignatureRefused, match="already has that parameter signature"
        ):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.cpp_cases.ov",
                ["int x"],
                dry_run=True,
            )

        # 4b. C++ changed default `["int x = 2"]` keeps single owner on prototype, strips definition.
        def_rep = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.cpp_cases.def_fn",
            ["int x = 2"],
            reingest=updater.reingest,
        )
        assert def_rep.applied, def_rep.message
        cpp_src = (root / "cpp_cases.cpp").read_text(encoding="utf-8")
        assert "int def_fn(int x = 2);" in cpp_src
        assert "int def_fn(int x) { return x; }" in cpp_src

        # 4c. C++ trailing redeclaration keeps new default on earlier definition (visible to `use_after`).
        after_rep = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.cpp_cases.after_fn",
            ["x", "int extra = 0"],
            reingest=updater.reingest,
        )
        assert after_rep.applied, after_rep.message
        cpp_src = (root / "cpp_cases.cpp").read_text(encoding="utf-8")
        assert "int after_fn(int x, int extra = 0) { return x; }" in cpp_src
        assert "int after_fn(int x, int extra);" in cpp_src

        # 5. Java generic type-variable bound erasure (`T extends Number` vs `Number`) refuses.
        with pytest.raises(
            SignatureRefused, match="already has that parameter signature"
        ):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.Bounds.Bounds.m(int)",
                ["Number x"],
                dry_run=True,
            )

        # 5b. Java class-level type var `U extends T` resolves `T` in class scope (`Number`),
        #     not method-level `<T extends CharSequence>`.
        with pytest.raises(
            SignatureRefused, match="already has that parameter signature"
        ):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.Scoped.Scoped.m(int)",
                ["Number x"],
                dry_run=True,
            )

        # 5c. Java retype refuses when a sibling overload (`r(long)`) could capture calls
        #     OR when the new signature (`b(boolean)` -> `b(int)`) could hijack sibling calls,
        #     and succeeds when the sibling (`s(String)`) is type-disjoint.
        with pytest.raises(SignatureRefused, match="could bind to sibling overload"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.Redirect.Redirect.r(int)",
                ["double x"],
                dry_run=True,
            )
        with pytest.raises(SignatureRefused, match="could bind to sibling overload"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.Redirect.Redirect.b(boolean)",
                ["int x"],
                dry_run=True,
            )
        s_rep = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.Redirect.Redirect.s(int)",
            ["double x"],
            reingest=updater.reingest,
        )
        assert s_rep.applied, s_rep.message
        assert "public int s(double x)" in (root / "Redirect.java").read_text(
            encoding="utf-8"
        )

    def test_cpp_out_of_line_member_fresh_reingest_without_hash_cache(
        self, temp_repo: Path
    ) -> None:
        """Fresh updater reingest without hash cache keeps `Box.scale` unrenamed."""
        _require_language(cs.SupportedLanguage.CPP)
        root, store, updater = _index(
            temp_repo,
            {
                "box.hpp": "struct Box {\n    int scale(int a, int b);\n};\n",
                "box.cpp": (
                    '#include "box.hpp"\n'
                    "int Box::scale(int a, int b) { return a * b; }\n"
                ),
            },
        )
        cache_file = updater.state_dir / cs.HASH_CACHE_FILENAME
        if cache_file.exists():
            cache_file.unlink()
        parsers, queries = load_parsers()
        fresh = GraphUpdater(
            ingestor=store,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name=PROJECT,
        )
        report = change_signature(
            root,
            _fetch(store),
            PROJECT,
            f"{PROJECT}.box.hpp.Box.scale",
            ["a", "b", "int extra"],
            mapping={"extra": "=1"},
            reingest=fresh.reingest,
        )
        assert report.applied, report.message
        assert report.verdict is not None
        assert report.verdict.ok, report.verdict
        assert "int scale(int a, int b, int extra);" in (root / "box.hpp").read_text(
            encoding="utf-8"
        )
        assert "int Box::scale(int a, int b, int extra)" in (
            root / "box.cpp"
        ).read_text(encoding="utf-8")

        # Batch incremental `run()` adding `solo.cpp` beside an already-indexed
        # `solo.hpp` must not let `solo.hpp`'s cleanup sweep `solo.cpp`'s fresh
        # functions after `solo.cpp` takes the bare `solo` module QN.
        (root / "solo.hpp").write_text("int h_only(int x);\n", encoding="utf-8")
        GraphUpdater(
            ingestor=store,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name=PROJECT,
        ).run(force=False)
        (root / "solo.cpp").write_text(
            "int src_fn(int x) { return x + 1; }\n"
            "int src_caller() { return src_fn(2); }\n",
            encoding="utf-8",
        )
        batch = GraphUpdater(
            ingestor=store,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name=PROJECT,
        )
        batch.run(force=False)
        from codebase_rag import graph_query

        assert f"{PROJECT}.solo.src_fn" in batch.function_registry
        callers = graph_query.callers(_fetch(store), PROJECT, f"{PROJECT}.solo.src_fn")
        assert any(
            row["qualified_name"] == f"{PROJECT}.solo.src_caller" for row in callers
        )

    def test_java_drop_and_csharp_retype_or_drop_overload_capture_guards(
        self, temp_repo: Path
    ) -> None:
        """Java parameter drops and C# retypes/drops refuse when a sibling overload could capture calls."""
        _require_language(cs.SupportedLanguage.JAVA)
        _require_language(cs.SupportedLanguage.CSHARP)
        root, store, updater = _index(
            temp_repo,
            {
                "DropOverload.java": (
                    "public class DropOverload {\n"
                    "    public int f(long x, long unused) { return 1; }\n"
                    "    public int f(int x) { return 2; }\n"
                    "    public int g(long x, long unused) { return 1; }\n"
                    "    public int g(String s) { return 2; }\n"
                    "    public int run() { return f(1, 2) + g(1, 2); }\n"
                    "}\n"
                ),
                "Overloads.cs": (
                    "public class Overloads {\n"
                    "    public int M(int x) { return 1; }\n"
                    "    public int M(long x) { return 2; }\n"
                    "    public int D(long x, long unused) { return 1; }\n"
                    "    public int D(int x) { return 2; }\n"
                    "    public int S(long x, long unused) { return 1; }\n"
                    "    public int S(string s) { return 2; }\n"
                    "    public int Run() { return M(1) + D(1, 2) + S(1, 2); }\n"
                    "}\n"
                ),
            },
        )
        fetch = _fetch(store)
        with pytest.raises(SignatureRefused, match="could bind to sibling overload"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.DropOverload.DropOverload.f(long,long)",
                ["x"],
                dry_run=True,
            )
        java_ok = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.DropOverload.DropOverload.g(long,long)",
            ["x"],
            reingest=updater.reingest,
        )
        assert java_ok.applied, java_ok.message
        assert "public int g(long x)" in (root / "DropOverload.java").read_text(
            encoding="utf-8"
        )
        with pytest.raises(SignatureRefused, match="could bind to sibling overload"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.Overloads.Overloads.M(int)",
                ["double x"],
                dry_run=True,
            )
        with pytest.raises(SignatureRefused, match="could bind to sibling overload"):
            change_signature(
                root,
                fetch,
                PROJECT,
                f"{PROJECT}.Overloads.Overloads.D(long, long)",
                ["x"],
                dry_run=True,
            )
        cs_ok = change_signature(
            root,
            fetch,
            PROJECT,
            f"{PROJECT}.Overloads.Overloads.S(long, long)",
            ["x"],
            reingest=updater.reingest,
        )
        assert cs_ok.applied, cs_ok.message
        assert "public int S(long x)" in (root / "Overloads.cs").read_text(
            encoding="utf-8"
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
