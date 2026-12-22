"""Hybrid calls join by source range, even when several calls start together."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.parsers.cpp_frontend import cpp_frontend_available
from codebase_rag.parsers.emissions import FrontendEmitResult
from codebase_rag.tests.conftest import run_updater
from codebase_rag.types_defs import PropertyDict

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
        '#include "api.h"\nvoid use() { /* π */ pick(1); pick(1.0); }\n'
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import clang.cindex as ci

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
    compiler = MagicMock(wraps=ci.Index.create())
    monkeypatch.setattr(ci.Index, "create", lambda: compiler)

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
    assert fresh.facts and fresh.pending_macro_calls and fresh.cpp_calls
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
