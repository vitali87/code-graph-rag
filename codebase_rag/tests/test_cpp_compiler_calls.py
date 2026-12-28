"""Hybrid calls join by source range, even when several calls start together."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.parsers.cpp_calls import Declaration, Invocation, _Spans, bind
from codebase_rag.parsers.cpp_frontend import cpp_frontend_available
from codebase_rag.parsers.cpp_frontend.headers import resource_dir
from codebase_rag.parsers.emissions import FrontendEmitResult
from codebase_rag.tests.conftest import run_updater
from codebase_rag.types_defs import CppDefinitionSpan, PropertyDict

pytestmark = pytest.mark.skipif(
    not cpp_frontend_available(), reason="requires libclang"
)

_SOURCE = """\
int pick(int v) { return v; }
int pick(double v) { return static_cast<int>(v); }
template <class T> struct Box { void put(T) {} };
template <> struct Box<char> { void put(char) {} };
struct Print {
    Print(int n): n(n) {}
    Print(const Print& p): n(p.n) {}
    Print& operator<<(int i) { n+=i; return *this; }
    int operator()(int i) { return i+n; }
    int n;
};
void submit(Print p) {}
template <class T> T same(T n) {return n;}
void use() {
    pick(1); pick(1.0);
    Box<int> a; a.put(1);
    Box<double> b; b.put(2.0);
    Box<char> c; c.put('x');
    Print out(1); out << 2 << 3; out(4);
    submit(42); submit(out); same<int>(4); same(4.5);
}
"""

type Calls = list[tuple[str, PropertyDict]]
type Edge = tuple[str, str, str]


@pytest.fixture
def compiler(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """libclang, with the files it parses counted."""
    import clang.cindex as ci

    # Asking whether it has its own headers parses a file too, once a process.
    resource_dir()
    counted = MagicMock(wraps=ci.Index.create())
    monkeypatch.setattr(ci.Index, "create", lambda: counted)
    return counted


def _commands(root: Path, *files: str, flags: tuple[str, ...] = ()) -> None:
    commands = [
        {
            "directory": str(root),
            "arguments": ["clang++", "-std=c++17", *flags, "-c", file],
            "file": file,
        }
        for file in files
    ]
    (root / "compile_commands.json").write_text(json.dumps(commands))


def _index(root: Path, monkeypatch: pytest.MonkeyPatch) -> Calls:
    monkeypatch.setattr(gu.settings, "CPP_FRONTEND", cs.CppFrontend.HYBRID)
    sink = MagicMock()
    run_updater(root, sink)
    return [
        (edge.args[2][2].removeprefix("demo."), edge.kwargs.get("properties") or {})
        for edge in sink.ensure_relationship_batch.call_args_list
        if edge.args[1] == "CALLS" and edge.args[0][2] == "demo.box.use"
    ]


@pytest.fixture
def calls(temp_repo: Path, monkeypatch: pytest.MonkeyPatch) -> Calls:
    root = temp_repo / "demo"
    root.mkdir()
    (root / "box.cpp").write_text(_SOURCE)
    _commands(root, "box.cpp")
    return _index(root, monkeypatch)


def test_argument_types_choose_one_free_overload_per_call(calls: Calls) -> None:
    assert [
        (props["col"], name, props["resolution"])
        for name, props in calls
        if name.startswith("box.pick")
    ] == [(4, "box.pick", "exact"), (13, "box.pick@2", "exact")]


def test_instantiations_share_a_method_but_an_explicit_definition_wins(
    calls: Calls,
) -> None:
    assert [
        (name, props.get("specialization"))
        for name, props in calls
        if name.endswith(".put")
    ] == [
        ("box.Box.put", "Box<int>"),
        ("box.Box.put", "Box<double>"),
        ("box.Box<char>.put", "Box<char>"),
    ]
    assert [
        props.get("specialization") for name, props in calls if name == "box.same"
    ] == ["same<int>", "same<double>"]


def test_operator_chain_sites_share_a_start_but_not_an_end(calls: Calls) -> None:
    assert sorted(
        (props["col"], props["end_col"], name)
        for name, props in calls
        if name.startswith("box.Print.operator")
    ) == [
        (18, 26, "box.Print.operator_left_shift"),
        (18, 31, "box.Print.operator_left_shift"),
        (33, 39, "box.Print.operator_call"),
    ]


def test_direct_conversion_and_copy_constructors_have_their_own_sites(
    calls: Calls,
) -> None:
    assert sorted(
        (props["line"], props["col"], name, props.get("implicit", False))
        for name, props in calls
        if name.startswith("box.Print.Print")
    ) == [
        (19, 4, "box.Print.Print", False),
        (20, 11, "box.Print.Print", True),
        (20, 23, "box.Print.Print@7", True),
    ]


def test_external_header_cannot_call_a_project_lookalike(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "demo"
    root.mkdir()
    (temp_repo / "lib.h").write_text("namespace lib { int read(int); }\n")
    (root / "box.cpp").write_text(
        '#include "lib.h"\nint read(int x) {return x;}\n'
        "void use() { using lib::read; read(1); ::read(2); }\n"
    )
    _commands(root, "box.cpp", flags=("-isystem", str(temp_repo)))
    calls = _index(root, monkeypatch)
    assert [(name, props["col"]) for name, props in calls] == [("box.read", 39)]


def test_unchanged_header_declaration_joins_a_definition_in_another_unit(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "demo"
    root.mkdir()
    (root / "api.h").write_text("void pick(double); void pick(int);\n")
    (root / "box.cpp").write_text(
        '#include "api.h"\nvoid use() { /* π */ pick(1); pick(1.0); }\n',
        encoding="utf-8",
    )
    (root / "impl.cpp").write_text(
        '#include "api.h"\nvoid pick(int) {} void pick(double) {}\n'
    )
    _commands(root, "box.cpp", "impl.cpp")
    calls = _index(root, monkeypatch)
    assert [(name, props["col"]) for name, props in calls] == [
        ("impl.pick", 22),
        ("impl.pick@2", 31),
    ]


def test_missing_compiler_keeps_the_plain_parser_results(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "demo"
    root.mkdir()
    (root / "box.cpp").write_text(_SOURCE)
    plain = _index(root, monkeypatch)
    assert plain
    _commands(root, "box.cpp")
    monkeypatch.setattr(gu, "cpp_frontend_available", lambda: False)
    assert _index(root, monkeypatch) == plain


def test_a_timed_out_unit_leaves_no_false_proof(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag.parsers.cpp_frontend import constants as fc

    root = temp_repo / "demo"
    root.mkdir()
    (root / "box.cpp").write_text(_SOURCE)
    plain = _index(root, monkeypatch)
    _commands(root, "box.cpp")
    monkeypatch.setattr(fc, "TU_BUDGET_SECONDS", 0.0)
    assert _index(root, monkeypatch) == plain
    monkeypatch.setattr(fc, "TU_BUDGET_SECONDS", 60.0)
    assert _index(root, monkeypatch) != plain


def test_cache_replays_macros_and_cross_unit_calls_and_checks_all_inputs(
    tmp_path: Path, compiler: MagicMock
) -> None:
    from codebase_rag.parsers.cpp_frontend.frontend import collect_cpp_facts
    from codebase_rag.parsers.module_names import build_module_qn_map

    root = tmp_path / "repo"
    root.mkdir()
    header = root / "macro.h"
    header.write_text("#define TWICE(v) ((v)+(v))\n")
    (root / "box.cpp").write_text(
        '#include "macro.h"\nvoid target(int);\nvoid use() { target(TWICE(4)); }\n'
    )
    impl = root / "impl.cpp"
    impl.write_text("void target(int) {}\n")
    _commands(root, "box.cpp", "impl.cpp")
    modules = build_module_qn_map(root, "demo")
    state = tmp_path / "state"

    def run(fingerprint: str = "current") -> FrontendEmitResult:
        return collect_cpp_facts(
            root,
            "demo",
            root,
            None,
            modules,
            hybrid=True,
            state_dir=state,
            fingerprint=fingerprint,
        )

    fresh = run()
    assert compiler.parse.call_count == 2
    assert fresh.facts
    assert fresh.pending_macro_calls
    assert fresh.cpp_calls
    assert run() == fresh
    assert compiler.parse.call_count == 2
    header.write_text("#define TWICE(v) (2*(v))\n")
    assert run().pending_macro_calls
    assert compiler.parse.call_count == 3
    impl.write_text("\nvoid target(int) {}\n")
    moved = run()
    assert compiler.parse.call_count == 4
    assert moved.cpp_calls[0].declaration
    assert moved.cpp_calls[0].declaration.path == "impl.cpp"
    assert moved.cpp_calls[0].declaration.line == 2
    _commands(root, "box.cpp", "impl.cpp", flags=("-DOTHER=1",))
    assert run() == moved
    assert compiler.parse.call_count == 6
    assert run("new parser") == moved
    assert compiler.parse.call_count == 8
    for path in state.rglob("*"):
        if path.is_file():
            path.write_text("{")
    assert run("new parser") == moved
    assert compiler.parse.call_count == 10


def test_conversion_methods_and_non_type_arguments_use_registered_nodes(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "demo"
    root.mkdir()
    (root / "box.cpp").write_text(
        "struct X { operator int() const {return 42;} };\n"
        "template <int N> int times(int v) {return N*v;}\n"
        "template <class T> T identity(T v) {return v;}\n"
        "template<> double identity<double>(double v) {return 2*v;}\n"
        "void submit(int n) {}\n"
        "void use() { X x; submit(x); times<2>(3); identity(42); identity(1.0); }\n"
    )
    _commands(root, "box.cpp")
    calls = _index(root, monkeypatch)
    assert [
        (name, props.get("implicit")) for name, props in calls if "operator" in name
    ] == [
        ("box.X.operator_int", True),
    ]
    assert [
        (name, props.get("specialization"))
        for name, props in calls
        if name.startswith(("box.times", "box.identity"))
    ] == [
        ("box.times", "times<2>"),
        ("box.identity", "identity<int>"),
        ("box.identity<double>", "identity<double>"),
    ]


def test_conflicting_translation_units_leave_a_shared_site_to_the_parser(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "demo"
    root.mkdir()
    (root / "box.cpp").write_text(
        "int pick(int x) { return x; }\n"
        "int pick(double x) { return static_cast<int>(x); }\n"
        "int use() { return pick(ARG); }\n"
    )
    baseline = _index(root, monkeypatch)
    assert {name for name, _ in baseline} == {"box.pick", "box.pick@2"}
    _commands(root, "box.cpp", flags=("-DARG=1",))
    assert [name for name, _ in _index(root, monkeypatch)] == ["box.pick"]
    path = root / "compile_commands.json"
    commands = json.loads(path.read_text())
    _commands(root, "box.cpp", flags=("-DARG=2.0",))
    commands.extend(json.loads(path.read_text()))
    for order in (commands, list(reversed(commands))):
        path.write_text(json.dumps(order))
        assert _index(root, monkeypatch) == baseline


def test_new_calls_the_constructor_the_compiler_selects(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "demo"
    root.mkdir()
    (root / "box.cpp").write_text("""\
struct Item {
    Item(int n) {}
    Item(double d) {}
    ~Item() {}
};
template <class T> struct Holder { Holder(T v) {} };
struct Plain { int x; };
void use() {
    Item* a = new Item(1);
    Holder<int>* b = new Holder<int>(2);
    int* c = new (new Plain) int(3);
}
""")
    _commands(root, "box.cpp")
    calls = {
        name: props[cs.KEY_RESOLUTION] for name, props in _index(root, monkeypatch)
    }
    # Not `Item(double)`, and nothing for a class without a constructor. The
    # destructor runs at some `delete`, if at all, which no `new` proves.
    assert calls == {
        "box.Item.~Item": cs.EdgeResolution.HEURISTIC,
        "box.Item.Item": cs.EdgeResolution.EXACT,
        "box.Holder.Holder": cs.EdgeResolution.EXACT,
    }


def test_a_constructor_in_a_placement_argument_is_not_the_one_new_runs(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "demo"
    root.mkdir()
    (root / "box.cpp").write_text("""\
struct Pool { Pool(int n) {} };
void* operator new(decltype(sizeof(0)) size, Pool pool) { return nullptr; }
void use() { int* c = new (Pool(1)) int(3); }
""")
    _commands(root, "box.cpp")
    sites = {
        (props[cs.KEY_LINE], props[cs.KEY_COL])
        for name, props in _index(root, monkeypatch)
        if name == "box.Pool.Pool"
    }
    assert sites == {(3, 27)}


def test_new_runs_its_own_constructor_beside_a_placement_argument_of_its_type(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # PR #4276 review: the first construction of the type was the argument's.
    root = temp_repo / "demo"
    root.mkdir()
    (root / "box.cpp").write_text("""\
struct Item {
    Item() {}
    Item(int n) {}
    static void* operator new(decltype(sizeof(0)) size, Item item) { return nullptr; }
};
void use() {
    new (Item{}) Item(42);
}
""")
    _commands(root, "box.cpp")
    built = {
        (props[cs.KEY_COL], name): props[cs.KEY_RESOLUTION]
        for name, props in _index(root, monkeypatch)
        if ".Item.Item" in name
    }
    assert built == {
        (4, "box.Item.Item@3"): cs.EdgeResolution.EXACT,
        (9, "box.Item.Item"): cs.EdgeResolution.EXACT,
    }


def test_a_call_written_in_a_macro_argument_has_its_own_target(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "demo"
    root.mkdir()
    source = """\
int pick(int v) { return v; }
int pick(double v) { return 0; }
#define CHECK(x) do { if (!(x)) pick(0.5); } while (0)
#define TWICE(x) ((x) + (x))
void use() {
    CHECK(pick(1) == 1);
    CHECK(TWICE(pick(2)));
}
"""
    (root / "box.cpp").write_text(source)
    _commands(root, "box.cpp")
    lines = source.splitlines()
    written = {
        (name, props[cs.KEY_RESOLUTION])
        for name, props in _index(root, monkeypatch)
        if name.startswith("box.pick")
        and cs.KEY_COL in props
        and lines[props[cs.KEY_LINE] - 1][props[cs.KEY_COL] :].startswith("pick(")
    }
    # `pick(0.5)` is in the macro's body, so no argument calls `pick(double)`.
    assert written == {("box.pick", cs.EdgeResolution.EXACT)}


def test_a_c_call_joins_its_definition_in_another_language(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "demo"
    root.mkdir()
    (root / "api.h").write_text(
        '#ifdef __cplusplus\nextern "C" {\n#endif\nint api_open(int v);\n'
        "#ifdef __cplusplus\n}\n#endif\n"
    )
    (root / "api.cpp").write_text(
        '#include "api.h"\nextern "C" {\nint api_open(int v) { return v; }\n}\n'
    )
    (root / "other.c").write_text("static int api_open(int v) { return 0; }\n")
    (root / "box.c").write_text(
        '#include "api.h"\n#include <outside.h>\nvoid use(void) { api_open(1); lookalike(); }\n'
    )
    (root / "fake.c").write_text("void lookalike(void) {}\n")
    system = temp_repo / "system"
    system.mkdir()
    (system / "outside.h").write_text("void lookalike(void);\n")
    _commands(root, "box.c", "api.cpp", "other.c", flags=("-isystem", str(system)))
    database = root / "compile_commands.json"
    database.write_text(database.read_text().replace('"-std=c++17", ', ""))
    calls = {n: p[cs.KEY_RESOLUTION] for n, p in _index(root, monkeypatch)}
    # `lookalike` is declared outside the checkout, so its namesake is not it.
    assert calls == {"api.api_open": cs.EdgeResolution.EXACT}


def test_new_builds_the_class_the_compiler_names(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "demo"
    root.mkdir()
    (root / "out.h").write_text(
        "namespace db { namespace log { class Writer { public: explicit Writer(int n); }; } }\n"
    )
    (root / "out.cpp").write_text(
        '#include "out.h"\nnamespace db { namespace log { Writer::Writer(int n) {} } }\n'
    )
    (root / "box.cpp").write_text("""\
#include "out.h"
namespace db {
class Impl { struct Writer; void use(); };
struct Impl::Writer { explicit Writer(int* n) {} };
void Impl::use() { log::Writer* w = new log::Writer(1); }
}
""")
    _commands(root, "box.cpp", "out.cpp")
    monkeypatch.setattr(gu.settings, "CPP_FRONTEND", cs.CppFrontend.HYBRID)
    sink = MagicMock()
    run_updater(root, sink)
    reached = {
        (edge.args[1], edge.args[2][2])
        for edge in sink.ensure_relationship_batch.call_args_list
        if edge.args[0][2] == "demo.box.db.Impl.use"
        and edge.args[1] in ("CALLS", "INSTANTIATES")
    }
    assert reached == {
        ("INSTANTIATES", "demo.out.h.db.log.Writer"),
        ("CALLS", "demo.out.h.db.log.Writer.Writer"),
    }


@pytest.mark.parametrize("mode", [cs.CppFrontend.TREESITTER, cs.CppFrontend.HYBRID])
def test_an_array_of_pointers_builds_no_object(
    mode: cs.CppFrontend, temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "demo"
    root.mkdir()
    (root / "box.cpp").write_text("""\
struct Item { Item() {} };
void use(int n) { Item** list = new Item*[n]; }
void fill(int n) { Item* list = new Item[n]; }
""")
    _commands(root, "box.cpp")
    monkeypatch.setattr(gu.settings, "CPP_FRONTEND", mode)
    sink = MagicMock()
    run_updater(root, sink)
    callers = {
        edge.args[0][2]
        for edge in sink.ensure_relationship_batch.call_args_list
        if edge.args[1] in ("CALLS", "INSTANTIATES")
    }
    assert callers == {"demo.box.fill"}


def _edges(root: Path, monkeypatch: pytest.MonkeyPatch, *kinds: str) -> set[Edge]:
    monkeypatch.setattr(gu.settings, "CPP_FRONTEND", cs.CppFrontend.HYBRID)
    sink = MagicMock()
    run_updater(root, sink)
    return {
        (edge.args[0][2], str(edge.args[1]), edge.args[2][2])
        for edge in sink.ensure_relationship_batch.call_args_list
        if edge.args[1] in kinds
    }


def test_a_callback_handed_to_an_external_function_stays_referenced(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # PR #4232 review: the call has no target here, but what it is handed has.
    root = temp_repo / "demo"
    root.mkdir()
    (temp_repo / "bus.h").write_text("void subscribe(void (*)());\n")
    (root / "box.cpp").write_text(
        '#include "bus.h"\nvoid callback() {}\nvoid use() { subscribe(callback); }\n'
    )
    _commands(root, "box.cpp", flags=("-isystem", str(temp_repo)))
    assert ("demo.box.use", "REFERENCES", "demo.box.callback") in _edges(
        root, monkeypatch, "REFERENCES"
    )


def test_a_temporary_is_constructed_by_the_selected_overload_and_destroyed(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # PR #4232 review: `X(1)` was taken for a call to a method.
    root = temp_repo / "demo"
    root.mkdir()
    (root / "box.cpp").write_text(
        "struct X { X(int) {} X(const char*) {} ~X() {} };\nvoid use() { X(1); }\n"
    )
    _commands(root, "box.cpp")
    assert _edges(root, monkeypatch, "CALLS", "INSTANTIATES") == {
        ("demo.box.use", "INSTANTIATES", "demo.box.X"),
        ("demo.box.use", "CALLS", "demo.box.X.X"),
        ("demo.box.use", "CALLS", "demo.box.X.~X"),
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_units_that_disagree_on_a_definition_leave_its_calls_to_the_parser(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    # PR #4232 review: the unit read last named the target of every call.
    root = temp_repo / "demo"
    root.mkdir()
    (root / "api.h").write_text("int pick(int);\n")
    (root / "box.cpp").write_text('#include "api.h"\nint use() { return pick(1); }\n')
    (root / "impl.cpp").write_text(
        '#include "api.h"\n#ifdef FAST\nint pick(int v) { return v; }\n'
        "#else\nint pick(int v) { return v + 1; }\n#endif\n"
    )
    plain = _index(root, monkeypatch)
    path = root / "compile_commands.json"
    _commands(root, "box.cpp", "impl.cpp")
    commands = json.loads(path.read_text())
    _commands(root, "impl.cpp", flags=("-DFAST",))
    commands += json.loads(path.read_text())
    path.write_text(json.dumps(commands[::-1] if reverse else commands))
    assert _index(root, monkeypatch) == plain


def _span(line: int, name: str, end: int | None = None) -> CppDefinitionSpan:
    return CppDefinitionSpan(line, end or line, "Function", name)


def test_a_definition_is_found_among_nested_and_unsorted_spans() -> None:
    spans = _Spans(
        [_span(9, "last"), _span(1, "outer", 8), _span(3, "inner", 5), _span(4, "leaf")]
    )
    assert [spans.target(line, 0) for line in (0, 1, 3, 4, 5, 7, 9, 10)] == [
        None,
        ("Function", "outer"),
        ("Function", "inner"),
        ("Function", "leaf"),
        ("Function", "inner"),
        ("Function", "outer"),
        ("Function", "last"),
        None,
    ]
    assert _Spans([_span(1, "one"), _span(1, "two")]).target(1, 0) is None
    assert _Spans([_span(1, "one"), _span(1, "one")]).target(1, 0) == (
        "Function",
        "one",
    )


def test_a_header_of_many_definitions_joins_in_one_pass() -> None:
    # PR #4232 review: each call tried every definition of the callee's file.
    count = 20_000
    tried = 0

    class _Counted(CppDefinitionSpan):
        def contains(self, line: int, col: int) -> bool:
            nonlocal tried
            tried += 1
            return super().contains(line, col)

    spans = [_Counted(2 * n, 2 * n, "Function", f"f{n}") for n in range(count)]
    calls = [
        # Every other call names a line between two definitions.
        Invocation(
            "a.cpp", n, n + 1, Declaration("a.h", n, 0), f"u{n}", "", False, False
        )
        for n in range(2 * count)
    ]
    bound = bind(calls, {"a.h": spans}, {}, {"a.cpp"})
    assert len(bound["a.cpp"]) == count
    assert tried <= 6 * count


@pytest.mark.parametrize(
    ("asks", "cached"), [("<extra/pick.h>", True), ("PICK_HEADER", False)]
)
def test_a_cached_unit_notices_a_header_that_appears(
    tmp_path: Path, compiler: MagicMock, asks: str, cached: bool
) -> None:
    # PR #4232 review: `__has_include` read a header that was not there yet.
    from codebase_rag.parsers.cpp_frontend.frontend import collect_cpp_facts
    from codebase_rag.parsers.module_names import build_module_qn_map

    root = tmp_path / "repo"
    external = tmp_path / "external"
    root.mkdir()
    (external / "extra").mkdir(parents=True)
    (root / "box.cpp").write_text(
        "#define PICK_HEADER <extra/pick.h>\n"
        f"#if __has_include({asks})\n#define ARG 1.0\n#else\n#define ARG 1\n#endif\n"
        "void pick(int) {}\nvoid pick(double) {}\nvoid use() { pick(ARG); }\n"
    )
    _commands(root, "box.cpp", flags=("-isystem", str(external)))
    modules = build_module_qn_map(root, "demo")

    def picked() -> int:
        facts = collect_cpp_facts(
            root,
            "demo",
            root,
            None,
            modules,
            hybrid=True,
            state_dir=tmp_path / "state",
            fingerprint="current",
        )
        (call,) = facts.cpp_calls
        assert call.declaration
        return call.declaration.line

    assert picked() == 7
    assert picked() == 7
    assert compiler.parse.call_count == (1 if cached else 2)
    (external / "extra/pick.h").write_text("")
    assert picked() == 8
