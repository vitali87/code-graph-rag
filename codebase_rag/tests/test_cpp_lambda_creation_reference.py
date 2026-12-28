"""Issue #2732: a C++ lambda is reachable from the function that creates it.

A lambda is a value used where it is written, but its node got no incoming
CALLS or REFERENCES: the creation-site REFERENCES that keeps a Rust closure
reachable was Rust-only, so `cgr dead-code` reported every C++ lambda. A
lambda in a declaration (`auto sq = [...]`, `std::thread t([...])`) was also
DEFINEd by the module, because C++ lists `declaration` as a module boundary
and the parent walk stopped at the local declaration.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.dead_code import default_dead_code_config
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor
from evals.dead_code import cgr_dead_code

PROJECT = "cpplam"


LAM = """#include <algorithm>
#include <functional>
#include <thread>
#include <vector>

static int helper(int v) { return v * 2; }

int sorted_sum(std::vector<int> xs) {
    std::sort(xs.begin(), xs.end(), [](int a, int b) { return helper(a) < helper(b); });
    int total = 0;
    std::for_each(xs.begin(), xs.end(), [&total](int v) { total += v; });
    return total;
}

int local_lambda() {
    auto sq = [](int v) { return v * v; };
    return sq(3);
}

int stored_callback() {
    std::function<int(int)> cb = [](int v) { return v + 1; };
    return cb(1);
}

void spawn() {
    std::thread t([] { helper(1); });
    t.join();
}

int main() {
    spawn();
    return sorted_sum({3, 1, 2}) + local_lambda() + stored_callback();
}
"""


EXTRA = """#include <vector>

auto global_cmp = [](int a, int b) { return a < b; };

static int unused() {
    auto twice = [](int v) { return v * 2; };
    return twice(2);
}

struct Widget {
    int run();
};

int Widget::run() {
    auto inc = [](int v) { return v + 1; };
    return inc(1);
}
"""


def _index(root: Path, files: dict[str, str]) -> _StatefulIngestor:
    for rel, text in files.items():
        (root / rel).write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    missing = sorted(
        str(lang.value) for lang in (cs.SupportedLanguage.CPP,) if lang not in parsers
    )
    if missing:
        # A module-scoped fixture runs before the per-test grammar skip
        # hook is installed, so a base install must skip here.
        pytest.skip(f"{', '.join(missing)} parser not available")
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    return store


def _incoming(store: _StatefulIngestor, rel: str, leaf: str) -> set[str]:
    return {
        str(edge[1])
        for edge in store.keyed_edges
        if edge[2] == rel and str(edge[4]).endswith(f".{leaf}")
    }


@pytest.fixture(scope="module")
def lam(tmp_path_factory: pytest.TempPathFactory) -> _StatefulIngestor:
    root = tmp_path_factory.mktemp(PROJECT)
    return _index(root, {"lam.cpp": LAM})


@pytest.fixture(scope="module")
def extra(tmp_path_factory: pytest.TempPathFactory) -> _StatefulIngestor:
    root = tmp_path_factory.mktemp(PROJECT)
    return _index(root, {"extra.cpp": EXTRA})


def test_no_lambda_of_a_running_program_is_dead(tmp_path: Path) -> None:
    root = tmp_path / PROJECT
    root.mkdir()
    (root / "lam.cpp").write_text(LAM, encoding="utf-8")

    dead = cgr_dead_code(root, PROJECT, default_dead_code_config(False, False))

    assert not [qn for qn in dead if ".lambda_" in qn]


def test_a_lambda_in_an_out_of_class_method_is_referenced_by_the_method(
    extra: _StatefulIngestor,
) -> None:
    lambdas = {
        str(edge[4]) for edge in extra.keyed_edges if ".lambda_14_" in str(edge[4])
    }
    (inc,) = lambdas
    leaf = inc.rsplit(".", 1)[-1]

    assert _incoming(extra, cs.RelationshipType.REFERENCES.value, leaf) == {
        f"{PROJECT}.extra.Widget.run"
    }


def test_a_lambda_in_a_dead_function_stays_dead(tmp_path: Path) -> None:
    # `unused` is `static`: a function with external linkage is exported,
    # and an exported function is a root, so it would never be dead.
    root = tmp_path / PROJECT
    root.mkdir()
    (root / "extra.cpp").write_text(EXTRA, encoding="utf-8")

    dead = cgr_dead_code(root, PROJECT, default_dead_code_config(False, False))

    assert f"{PROJECT}.extra.unused" in dead
    assert [qn for qn in dead if ".lambda_5_" in qn]


def test_a_namespace_scope_lambda_is_still_defined_by_its_module(
    extra: _StatefulIngestor,
) -> None:
    (leaf,) = {
        str(edge[4]).rsplit(".", 1)[-1]
        for edge in extra.keyed_edges
        if ".lambda_2_" in str(edge[4])
    }

    assert _incoming(extra, cs.RelationshipType.DEFINES.value, leaf) == {
        f"{PROJECT}.extra"
    }
    assert _incoming(extra, cs.RelationshipType.REFERENCES.value, leaf) == set()


@pytest.mark.parametrize("capture", ["this", "*this", "&", "="])
@pytest.mark.parametrize("outside", [False, True])
def test_member_lambda_calls_its_base_and_is_invoked_by_local_name(
    tmp_path: Path, capture: str, outside: bool
) -> None:
    body = f"{{ auto f = [{capture}] {{ dispatch(); }}; f(); }}"
    source = "struct B { void dispatch() const {} };\nstruct D : B { void cap() " + (
        "; };\nvoid D::cap() " + body if outside else body + " };"
    )
    store = _index(tmp_path, {"x.cpp": source})
    (callback,) = {
        str(edge[4])
        for edge in store.keyed_edges
        if edge[2] == cs.RelationshipType.DEFINES and ".lambda_" in str(edge[4])
    }
    calls = {
        (str(edge[1]), str(edge[4]), store.props_for(edge).get(cs.KEY_RESOLUTION))
        for edge in store.keyed_edges
        if edge[2] == cs.RelationshipType.CALLS
    }
    assert calls == {
        (f"{PROJECT}.x.D.cap", callback, cs.EdgeResolution.EXACT),
        (callback, f"{PROJECT}.x.B.dispatch", cs.EdgeResolution.EXACT),
    }


def test_cpp_lambda_parameters_captures_and_locals_hide_the_member(
    tmp_path: Path,
) -> None:
    store = _index(
        tmp_path,
        {
            "x.cpp": """
struct B { void dispatch() {} };
struct D : B {
    void cap(void (*dispatch)()) {
        auto a = [](void (*dispatch)()) { dispatch(); };
        auto b = [this](void (*dispatch)()) { dispatch(); };
        auto c = [this, dispatch] { dispatch(); };
        auto d = [=] { dispatch(); };
        auto e = [this] { void (*dispatch)() = nullptr; dispatch(); };
        a(dispatch); b(dispatch); c(); d();
    }
};
"""
        },
    )
    assert not _incoming(store, cs.RelationshipType.CALLS, "dispatch")


def test_local_lambda_call_follows_the_innermost_declaration(tmp_path: Path) -> None:
    store = _index(
        tmp_path,
        {
            "x.cpp": """\
void f() {}
void run() {
    f();
    auto f = [] {};
    { auto f = [] {}; f(); }
    f();
}
"""
        },
    )
    calls = {
        store.props_for(edge)[cs.KEY_LINE]: str(edge[4])
        for edge in store.keyed_edges
        if edge[2] == cs.RelationshipType.CALLS and str(edge[1]).endswith(".run")
    }
    assert calls == {
        3: f"{PROJECT}.x.f",
        5: f"{PROJECT}.x.lambda_4_15",
        6: f"{PROJECT}.x.lambda_3_13",
    }


def test_nested_lambda_owns_body_while_creator_runs_initializer(tmp_path: Path) -> None:
    store = _index(
        tmp_path,
        {
            "x.cpp": """\
void setup() {}
struct B { void dispatch() {} };
struct D : B {
    void cap(void (*dispatch)()) {
        auto f = [this, x=(setup(), 1)] { auto inner = [&] { this->dispatch(); }; inner(); };
        f();
    }
};
"""
        },
    )
    calls = {
        (str(edge[1]), str(edge[4]))
        for edge in store.keyed_edges
        if edge[2] == cs.RelationshipType.CALLS
    }
    method = f"{PROJECT}.x.D.cap"
    outer = f"{PROJECT}.x.lambda_4_17"
    inner = f"{PROJECT}.x.lambda_4_55"
    assert calls == {
        (method, f"{PROJECT}.x.setup"),
        (method, outer),
        (outer, inner),
        (inner, f"{PROJECT}.x.B.dispatch"),
    }


def test_captured_callable_object_keeps_its_type(tmp_path: Path) -> None:
    store = _index(
        tmp_path,
        {
            "x.cpp": """
struct W { void operator()() {} };
struct Other { void operator()() {} };
void run(W& w) { auto f = [&w] { w(); }; f(); }
"""
        },
    )
    assert any(
        ".lambda_" in str(edge[1])
        and str(edge[4]) == f"{PROJECT}.x.W.{cs.CPP_OPERATOR_CALL_NAME}"
        and edge[2] == cs.RelationshipType.CALLS
        for edge in store.keyed_edges
    )


@pytest.mark.parametrize(
    ("body", "reached"),
    [
        ("auto a = [&] { auto b = [&] { w(); }; b(); }; a();", {"W"}),
        ("auto a = [&w] { auto b = [&w] { w(); }; b(); }; a();", {"W"}),
        ("auto a = [&](Other& w) { w(); };", {"Other"}),
        # The lambda between them takes, or declares, another object as `w`.
        ("auto a = [&](Other& w) { auto b = [&] { w(); }; b(); };", {"Other"}),
        ("auto a = [&] { Other w; auto b = [&] { w(); }; b(); }; a();", {"Other"}),
    ],
)
def test_an_inner_lambda_sees_what_the_outer_one_captured(
    tmp_path: Path, body: str, reached: set[str]
) -> None:
    store = _index(
        tmp_path,
        {
            "x.cpp": f"""
struct W {{ void operator()() {{}} }};
struct Other {{ void operator()() {{}} }};
void run(W& w) {{ {body} }}
"""
        },
    )
    suffix = f".{cs.CPP_OPERATOR_CALL_NAME}"
    assert {
        str(edge[4]).removesuffix(suffix).rpartition(".")[2]
        for edge in store.keyed_edges
        if edge[2] == cs.RelationshipType.CALLS and str(edge[4]).endswith(suffix)
    } == reached


def test_a_type_alias_hides_an_outer_lambda_of_its_name(tmp_path: Path) -> None:
    store = _index(
        tmp_path,
        {
            "x.cpp": """struct Thing { Thing() {} };
void run() {
    auto f = [] {};
    { using f = Thing; f(); }
    { typedef Thing f; f(); }
    f();
}
"""
        },
    )
    lines: dict[bool, set[object]] = {True: set(), False: set()}
    for edge in store.keyed_edges:
        if edge[2] == cs.RelationshipType.CALLS and str(edge[1]).endswith(".run"):
            is_lambda = ".lambda_" in str(edge[4])
            lines[is_lambda].add(store.props_for(edge)[cs.KEY_LINE])
    assert lines == {True: {6}, False: {4, 5}}


def test_captureless_lambda_can_call_base_static_method(tmp_path: Path) -> None:
    store = _index(
        tmp_path,
        {
            "x.cpp": """
struct Other { static void dispatch() {} };
struct B { static void dispatch() {} };
struct D : B { void run() { auto f = [] { dispatch(); }; f(); } };
"""
        },
    )
    assert any(
        ".lambda_" in str(edge[1])
        and str(edge[4]) == f"{PROJECT}.x.B.dispatch"
        and edge[2] == cs.RelationshipType.CALLS
        for edge in store.keyed_edges
    )


def test_range_structured_and_using_bindings_hide_outer_lambda(tmp_path: Path) -> None:
    store = _index(
        tmp_path,
        {
            "x.cpp": """namespace ns { void f() {} }
struct Pair { int n; void (*callback)(); };
void run(void (**items)(), Pair pair) {
    auto f = [] {};
    void (*values[1])() = {items[0]};
    for (auto f : values) f();
    { auto [a, f] = pair; f(); }
    { using ns::f; f(); }
    f();
}
"""
        },
    )
    assert {
        store.props_for(edge)[cs.KEY_LINE]
        for edge in store.keyed_edges
        if edge[2] == cs.RelationshipType.CALLS
        and str(edge[1]).endswith(".run")
        and ".lambda_" in str(edge[4])
    } == {9}


def test_a_write_to_the_variable_ends_the_lambda_it_held(tmp_path: Path) -> None:
    store = _index(
        tmp_path,
        {
            "x.cpp": """#include <functional>
void named() {}
void run(bool c) {
    std::function<void()> f = [] {};
    f();
    f = [] {};
    f();
    if (c) {
        f = [] {};
        f();
    }
    f();
    std::function<void()> g = [] {};
    g = named;
    g();
}
"""
        },
    )
    called = {
        store.props_for(edge)[cs.KEY_LINE]: str(edge[4]).rpartition(".")[2]
        for edge in store.keyed_edges
        if edge[2] == cs.RelationshipType.CALLS and str(edge[1]).endswith(".run")
    }
    assert called == {
        5: "lambda_3_30",
        7: "lambda_5_8",
        10: "lambda_8_12",
        15: "named",
    }


def test_a_capture_takes_no_type_from_a_hidden_declaration(tmp_path: Path) -> None:
    store = _index(
        tmp_path,
        {
            "x.cpp": """struct A { void go() {} };
struct B { void go() {} };
void run(A& obj) {
    auto known = [&] { obj.go(); };
}
void hide(A& obj) {
    {
        auto obj = B{};
        auto unknown = [&] { obj.go(); };
    }
}
"""
        },
    )
    exact = {
        store.props_for(edge)[cs.KEY_LINE]
        for edge in store.keyed_edges
        if edge[2] == cs.RelationshipType.CALLS
        and str(edge[4]).endswith(".A.go")
        and store.props_for(edge)[cs.KEY_RESOLUTION] == cs.EdgeResolution.EXACT
    }
    assert exact == {4}
