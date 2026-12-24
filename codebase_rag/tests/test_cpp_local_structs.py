# A struct defined inside a C++ function body (a functor, a visitor, a
# comparator) had no place in the graph. An anonymous one (`struct { void
# operator()(int) } enter_state;`, fmt's parse_format_specs) got no node at
# all, while the call pass still credited its body's calls to a phantom
# `module.operator_call` caller, so those CALLS rows failed to write. A named
# one landed at module level, where two functions each defining a `Checker`
# collide. And every call inside a local struct's methods was ALSO recorded as
# a direct call of the enclosing function (issue #2555).
#
# A local type is now scoped under the callable it is written in, the way a
# PHP anonymous class is (`<enclosing callable qn>.anonymous_<row>_<col>`,
# row/col 0-based) and the way a Python/Java local class already is
# (`<enclosing callable qn>.<Name>`); its members are Methods of it, and a call
# on a functor object binds to that type's operator().


from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.constants import NodeLabel, RelationshipType
from codebase_rag.tests.conftest import (
    get_node_names,
    get_relationships,
    run_updater,
)

_PROJECT = "cpplocal"


_PARSE = """\
void report_error(const char* msg) { (void)msg; }
int validate(int x) { return x > 0 ? x : 0; }

int parse(int n) {
  struct {                                  // anonymous local struct (fmt's parse_format_specs)
    int state = 0;
    void operator()(int s) {
      if (state >= s) report_error("bad state");
      state = s;
    }
  } enter_state;

  struct Checker {                          // named local struct
    int check(int v) { return validate(v); }
  } checker;

  enter_state(n);
  return checker.check(n);
}
"""


_M = f"{_PROJECT}.parse"


_PARSE_FN = f"{_M}.parse"


_ANON = f"{_PARSE_FN}.anonymous_4_2"


_CHECKER = f"{_PARSE_FN}.Checker"


_TWIN = """\
int first(int x) { return x; }
int second(int x) { return x; }

int f(int n) {
  struct Checker { int check(int v) { return first(v); } } c;
  return c.check(n);
}

int g(int n) {
  struct Checker { int check(int v) { return second(v); } } c;
  return c.check(n);
}
"""


_TWIN_M = f"{_PROJECT}.twin"


_WIDGET = """\
namespace ui {
class Widget {
public:
  int inline_run(int n) {
    struct Step { int go(int v) { return v + 1; } } step;
    return step.go(n);
  }
  int run(int n);
};

int Widget::run(int n) {
  struct Visitor { int visit(int v) { return v * 2; } } visitor;
  return visitor.visit(n);
}
}
"""


_WIDGET_CLASS = f"{_PROJECT}.widget.ui.Widget"


def _index(temp_repo: Path, mock_ingestor: MagicMock, **files: str) -> None:
    project = temp_repo / _PROJECT
    project.mkdir(exist_ok=True)
    for name, body in files.items():
        (project / f"{name}.cpp").write_text(body, encoding="utf-8")
    run_updater(project, mock_ingestor)


def _edges(mock_ingestor: MagicMock, rel: RelationshipType) -> set[tuple[str, str]]:
    return {
        (str(c.args[0][2]), str(c.args[2][2]))
        for c in get_relationships(mock_ingestor, rel)
    }


def _labelled_edges(
    mock_ingestor: MagicMock, rel: RelationshipType
) -> set[tuple[str, str, str, str]]:
    return {
        (str(c.args[0][0]), str(c.args[0][2]), str(c.args[2][0]), str(c.args[2][2]))
        for c in get_relationships(mock_ingestor, rel)
    }


def test_anonymous_local_struct_is_a_class_under_its_function(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, parse=_PARSE)

    assert _ANON in get_node_names(mock_ingestor, NodeLabel.CLASS)
    defines = _labelled_edges(mock_ingestor, RelationshipType.DEFINES)
    assert (NodeLabel.FUNCTION, _PARSE_FN, NodeLabel.CLASS, _ANON) in defines


def test_anonymous_local_struct_operator_call_is_its_method(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, parse=_PARSE)

    operator_call = f"{_ANON}.operator_call"
    assert operator_call in get_node_names(mock_ingestor, NodeLabel.METHOD)
    defines_method = _edges(mock_ingestor, RelationshipType.DEFINES_METHOD)
    assert (_ANON, operator_call) in defines_method
    functions = get_node_names(mock_ingestor, NodeLabel.FUNCTION)
    assert not {qn for qn in functions if qn.endswith(".operator_call")}, functions


def test_named_local_struct_is_scoped_under_its_function(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, parse=_PARSE)

    classes = get_node_names(mock_ingestor, NodeLabel.CLASS)
    assert _CHECKER in classes
    assert f"{_M}.Checker" not in classes
    assert f"{_CHECKER}.check" in get_node_names(mock_ingestor, NodeLabel.METHOD)
    defines = _labelled_edges(mock_ingestor, RelationshipType.DEFINES)
    assert (NodeLabel.FUNCTION, _PARSE_FN, NodeLabel.CLASS, _CHECKER) in defines
    calls = _edges(mock_ingestor, RelationshipType.CALLS)
    assert (f"{_CHECKER}.check", f"{_M}.validate") in calls


def test_local_struct_method_calls_do_not_leak_to_enclosing_function(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, parse=_PARSE)

    parse_calls = {
        dst
        for src, dst in _edges(mock_ingestor, RelationshipType.CALLS)
        if src == _PARSE_FN
    }
    assert f"{_M}.report_error" not in parse_calls
    assert f"{_M}.validate" not in parse_calls


def test_functor_typed_local_call_binds_to_its_operator_call(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The issue's expected row for parse: `operator()@17`, `check@18`.
    _index(temp_repo, mock_ingestor, parse=_PARSE)

    parse_calls = {
        dst
        for src, dst in _edges(mock_ingestor, RelationshipType.CALLS)
        if src == _PARSE_FN
    }
    assert parse_calls == {f"{_ANON}.operator_call", f"{_CHECKER}.check"}


def test_same_named_local_structs_in_two_functions_stay_apart(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, twin=_TWIN)

    f_checker = f"{_TWIN_M}.f.Checker"
    g_checker = f"{_TWIN_M}.g.Checker"
    classes = get_node_names(mock_ingestor, NodeLabel.CLASS)
    assert {f_checker, g_checker} <= classes
    assert not {qn for qn in classes if "@" in qn}, classes
    calls = _edges(mock_ingestor, RelationshipType.CALLS)
    assert (f"{_TWIN_M}.f", f"{f_checker}.check") in calls
    assert (f"{_TWIN_M}.g", f"{g_checker}.check") in calls
    assert (f"{_TWIN_M}.f", f"{g_checker}.check") not in calls
    assert (f"{_TWIN_M}.g", f"{f_checker}.check") not in calls
    assert (f"{f_checker}.check", f"{_TWIN_M}.first") in calls
    assert (f"{g_checker}.check", f"{_TWIN_M}.second") in calls


def test_local_struct_in_out_of_class_method_is_scoped_under_the_method(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, widget=_WIDGET)

    method = f"{_WIDGET_CLASS}.run"
    visitor = f"{method}.Visitor"
    assert visitor in get_node_names(mock_ingestor, NodeLabel.CLASS)
    defines = _labelled_edges(mock_ingestor, RelationshipType.DEFINES)
    assert (NodeLabel.METHOD, method, NodeLabel.CLASS, visitor) in defines
    calls = _edges(mock_ingestor, RelationshipType.CALLS)
    assert (method, f"{visitor}.visit") in calls


def test_overloads_keep_their_own_local_structs(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The second `over` registers as `over@4`; its local `L` is written in
    # it, so it lives under that qn and its caller binds to it, not to the
    # first overload's `L`.
    source = """\
int g1(int x) { return x; }
int g2(int x) { return x; }
int over(int n) { struct L { int a(int v) { return g1(v); } } l; return l.a(n); }
int over(double d) { struct L { int a(int v) { return g2(v); } } l; return l.a(1); }
"""
    _index(temp_repo, mock_ingestor, over=source)

    module = f"{_PROJECT}.over"
    first, second = f"{module}.over", f"{module}.over@4"
    assert {f"{first}.L", f"{second}.L"} <= get_node_names(
        mock_ingestor, NodeLabel.CLASS
    )
    defines = _labelled_edges(mock_ingestor, RelationshipType.DEFINES)
    assert (NodeLabel.FUNCTION, second, NodeLabel.CLASS, f"{second}.L") in defines
    calls = _edges(mock_ingestor, RelationshipType.CALLS)
    assert (first, f"{first}.L.a") in calls
    assert (second, f"{second}.L.a") in calls
    assert (second, f"{first}.L.a") not in calls


_STORED = """\
#include <functional>
#include <vector>

int weight(int x) { return x; }

void keep(std::vector<std::function<void(int)>>& values) {
  struct Fn { void operator()(int s) const { weight(s); } } functor;
  values.push_back(functor);
  values.push_back(Fn{});
}

void invoke(int n) {
  struct Go { void operator()(int s) const { weight(s); } } go;
  go(n);
}
"""


def test_stored_functor_is_referenced_not_called(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, stored=_STORED)

    module = f"{_PROJECT}.stored"
    operator_call = f"{module}.keep.Fn.operator_call"
    calls = _edges(mock_ingestor, RelationshipType.CALLS)
    assert (f"{module}.keep", operator_call) not in calls
    references = _edges(mock_ingestor, RelationshipType.REFERENCES)
    assert (f"{module}.keep", operator_call) in references


_BLOCK_SHADOWED_FIELD = """\
struct B { int ping() { return 1; } };

int f() {
  struct A {
    struct B { int ping() { return 2; } };
    ::B b;
    int in_block() { { B b; return b.ping(); } }
    int after_block() { { B b; (void)b; } return b.ping(); }
    int before_decl() { int r = b.ping(); B b; (void)b; return r; }
  } a;
  struct C {
    struct B { int ping() { return 3; } };
    B b;
    int after_block() { { ::B b; (void)b; } return b.ping(); }
    int in_block() { { ::B b; return b.ping(); } }
  } c;
  return a.in_block() + a.after_block() + a.before_decl() + c.after_block()
      + c.in_block();
}
"""


def test_block_local_hides_a_field_only_inside_its_block(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, block=_BLOCK_SHADOWED_FIELD)

    module = f"{_PROJECT}.block"
    calls = _edges(mock_ingestor, RelationshipType.CALLS)
    for caller in ("after_block", "before_decl"):
        assert (f"{module}.f.A.{caller}", f"{module}.B.ping") in calls
        assert (f"{module}.f.A.{caller}", f"{module}.f.A.B.ping") not in calls
    assert (f"{module}.f.C.after_block", f"{module}.f.C.B.ping") in calls
    assert (f"{module}.f.C.after_block", f"{module}.B.ping") not in calls
