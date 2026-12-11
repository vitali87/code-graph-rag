from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.cpp import CppTypeInferenceEngine
from codebase_rag.tests.conftest import (
    get_relationships,
    run_updater,
)

CPP_SOURCE = """
namespace ns {

class Alpha {
 public:
  int run() { return 1; }
};

class Zeta {
 public:
  int run() { return 2; }
};

int use_ptr(Zeta* z) { return z->run(); }

int use_val(Zeta z) { return z.run(); }

}  // namespace ns
"""


def _calls_to_run(mock_ingestor: MagicMock) -> dict[str, str]:
    # map caller-qn -> callee-qn for every CALLS edge whose callee is a `run`.
    out: dict[str, str] = {}
    for c in get_relationships(mock_ingestor, "CALLS"):
        callee = str(c.args[2][2])
        if callee.rsplit(".", 1)[-1] == "run":
            out[str(c.args[0][2])] = callee
    return out


def test_cpp_member_call_resolves_via_receiver_type(
    temp_repo: Path,
    mock_ingestor: MagicMock,
) -> None:
    project = temp_repo / "cpp_recv"
    project.mkdir()
    (project / "s.cpp").write_text(CPP_SOURCE, encoding="utf-8")

    run_updater(project, mock_ingestor)

    calls = _calls_to_run(mock_ingestor)
    ptr_caller = next(q for q in calls if q.endswith(".use_ptr"))
    val_caller = next(q for q in calls if q.endswith(".use_val"))

    assert calls[ptr_caller].endswith(".Zeta.run"), (
        f"z->run() should resolve to Zeta.run, got {calls[ptr_caller]}"
    )
    assert calls[val_caller].endswith(".Zeta.run"), (
        f"z.run() should resolve to Zeta.run, got {calls[val_caller]}"
    )


def _first_function_node(source: str):
    parsers, _ = load_parsers()
    tree = parsers["cpp"].parse(source.encode("utf-8"))

    def walk(node):
        if node.type == "function_definition":
            return node
        for child in node.children:
            if (found := walk(child)) is not None:
                return found
        return None

    node = walk(tree.root_node)
    assert node is not None
    return node


def test_cpp_reference_parameter_maps_to_type() -> None:
    node = _first_function_node("void f(Alpha& ar, Zeta* zp) { }")
    var_types = CppTypeInferenceEngine().build_local_variable_type_map(node)
    assert var_types.get("ar") == "Alpha", (
        f"reference parameter ar should map to Alpha, got {var_types}"
    )
    assert var_types.get("zp") == "Zeta", (
        f"pointer parameter zp should map to Zeta, got {var_types}"
    )


def test_cpp_multi_declarator_declaration_maps_all_names() -> None:
    node = _first_function_node("void f() { Zeta a, b; Foo* p, q; }")
    var_types = CppTypeInferenceEngine().build_local_variable_type_map(node)
    assert var_types.get("a") == "Zeta", (
        f"both a and b should map to Zeta, got {var_types}"
    )
    assert var_types.get("b") == "Zeta", (
        f"both a and b should map to Zeta, got {var_types}"
    )
    assert var_types.get("p") == "Foo", (
        f"both p and q should map to Foo, got {var_types}"
    )
    assert var_types.get("q") == "Foo", (
        f"both p and q should map to Foo, got {var_types}"
    )


def test_cpp_lambda_local_does_not_leak_into_enclosing_scope() -> None:
    node = _first_function_node("void f() { Zeta z; auto g = [](){ Alpha z; }; }")
    var_types = CppTypeInferenceEngine().build_local_variable_type_map(node)
    assert var_types.get("z") == "Zeta", (
        f"outer z should stay Zeta despite a lambda-local Alpha z, got {var_types}"
    )


_EXTERNAL_RECEIVER_SOURCE = """
#include <string>

namespace ns {

class Widget {
 public:
  int size() { return 1; }
};

int use(std::string s) { return s.size(); }

}  // namespace ns
"""


def test_cpp_external_receiver_call_is_not_rebound_to_first_party(
    temp_repo: Path,
    mock_ingestor: MagicMock,
) -> None:
    project = temp_repo / "cpp_ext"
    project.mkdir()
    (project / "s.cpp").write_text(_EXTERNAL_RECEIVER_SOURCE, encoding="utf-8")

    run_updater(project, mock_ingestor)

    # `use` calls std::string::size, which is external; no CALLS edge from it to
    # the first-party Widget.size may be emitted.
    bad = [
        (str(c.args[0][2]), str(c.args[2][2]))
        for c in get_relationships(mock_ingestor, "CALLS")
        if str(c.args[0][2]).endswith(".use")
        and str(c.args[2][2]).endswith(".Widget.size")
    ]
    assert not bad, (
        f"std::string.size() must not resolve to first-party Widget.size, got {bad}"
    )
