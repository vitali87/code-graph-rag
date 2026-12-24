# Dart CALLS extraction (follow-up to #140): the tree-sitter-dart grammar
# has no call-expression node (an invocation is an identifier or selector
# chain followed by a `selector` holding an `argument_part`),
# and it splits every definition into a signature node plus a SIBLING
# function_body, so both call capture and caller attribution need
# Dart-specific handling. Also fixes named constructors: the grammar's
# `name` field on constructor_signature is the CLASS identifier, which
# collapsed `Greeter.named` into a duplicate `Greeter` method.


from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.parsers.dart import utils as dart_utils
from codebase_rag.tests.conftest import run_updater

SKIP = "dart"


APP_DART = """
int helper(int x) {
  return x + 1;
}

class Greeter {
  String name;
  Greeter(this.name);
  Greeter.named(String n) : name = n;

  String greet() {
    return sayHello(name);
  }

  String describe() {
    return this.greet();
  }

  String sayHello(String who) {
    return 'hi ' + who;
  }

  static Greeter create() {
    return Greeter('static');
  }
}

void main() {
  var g = Greeter('world');
  var n = Greeter.named('x');
  var s = Greeter.create();
  helper(41);
}
"""


@pytest.fixture
def dart_calls_project(temp_repo: Path) -> Path:
    root = temp_repo / "dcalls"
    root.mkdir()
    (root / "app.dart").write_text(APP_DART, encoding="utf-8")
    return root


def _edges(mock_ingestor: MagicMock, rel: str) -> set[tuple[str, str]]:
    return {
        (str(c.args[0][2]), str(c.args[2][2]))
        for c in mock_ingestor.ensure_relationship_batch.call_args_list
        if str(c.args[1]) == rel
    }


def _has(edges: set[tuple[str, str]], src_suffix: str, dst_suffix: str) -> bool:
    return any(
        src.endswith(src_suffix) and dst.endswith(dst_suffix) for src, dst in edges
    )


def test_module_function_call(dart_calls_project: Path, mock_ingestor: MagicMock):
    run_updater(dart_calls_project, mock_ingestor, skip_if_missing=SKIP)
    calls = _edges(mock_ingestor, cs.RelationshipType.CALLS.value)
    assert _has(calls, ".app.main", ".app.helper"), sorted(calls)


def test_same_class_method_call(dart_calls_project: Path, mock_ingestor: MagicMock):
    run_updater(dart_calls_project, mock_ingestor, skip_if_missing=SKIP)
    calls = _edges(mock_ingestor, cs.RelationshipType.CALLS.value)
    # implicit-this member call
    assert _has(calls, ".Greeter.greet", ".Greeter.sayHello"), sorted(calls)
    # explicit this.method()
    assert _has(calls, ".Greeter.describe", ".Greeter.greet"), sorted(calls)


def test_construction_emits_instantiates_and_ctor_call(
    dart_calls_project: Path, mock_ingestor: MagicMock
):
    run_updater(dart_calls_project, mock_ingestor, skip_if_missing=SKIP)
    calls = _edges(mock_ingestor, cs.RelationshipType.CALLS.value)
    inst = _edges(mock_ingestor, cs.RelationshipType.INSTANTIATES.value)
    assert _has(inst, ".app.main", ".app.Greeter"), sorted(inst)
    assert _has(calls, ".app.main", ".Greeter.Greeter"), sorted(calls)
    # construction inside a static method of the class itself
    assert _has(calls, ".Greeter.create", ".Greeter.Greeter"), sorted(calls)


def test_named_constructor_registers_and_receives_call(
    dart_calls_project: Path, mock_ingestor: MagicMock
):
    run_updater(dart_calls_project, mock_ingestor, skip_if_missing=SKIP)
    methods = {
        str(c.args[1].get("qualified_name"))
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if str(c.args[0]) == cs.NodeLabel.METHOD.value
    }
    # the grammar's name field on constructor_signature is the CLASS name;
    # the ctor's declared name is its LAST identifier
    assert any(q.endswith(".Greeter.named") for q in methods), sorted(methods)
    assert not any("Greeter@" in q for q in methods), sorted(methods)

    calls = _edges(mock_ingestor, cs.RelationshipType.CALLS.value)
    assert _has(calls, ".app.main", ".Greeter.named"), sorted(calls)


def test_static_method_call_via_class_name(
    dart_calls_project: Path, mock_ingestor: MagicMock
):
    run_updater(dart_calls_project, mock_ingestor, skip_if_missing=SKIP)
    calls = _edges(mock_ingestor, cs.RelationshipType.CALLS.value)
    assert _has(calls, ".app.main", ".Greeter.create"), sorted(calls)


def test_body_calls_not_attributed_to_module(
    dart_calls_project: Path, mock_ingestor: MagicMock
):
    run_updater(dart_calls_project, mock_ingestor, skip_if_missing=SKIP)
    calls = _edges(mock_ingestor, cs.RelationshipType.CALLS.value)
    # helper(41) runs inside main's body; the signature/body split must not
    # leak it up to the module
    assert not _has(calls, "dcalls.app", ".app.helper") or _has(
        calls, ".app.main", ".app.helper"
    ), sorted(calls)
    module_sources = {src for src, _ in calls if src.endswith("dcalls.app")}
    assert not module_sources, sorted(calls)


def test_generated_calls_scan_bindings_once_per_caller(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = "int helper(int x) => x;\n" + "".join(
        f"final value{i} = helper({i});\n" for i in range(100)
    )
    (temp_repo / "generated.dart").write_text(source, encoding="utf-8")
    with patch.object(
        dart_utils, "dart_binding_spans", wraps=dart_utils.dart_binding_spans
    ) as scans:
        run_updater(temp_repo, mock_ingestor, skip_if_missing=SKIP)
    assert scans.call_count <= 1
    calls = [
        c
        for c in mock_ingestor.ensure_relationship_batch.call_args_list
        if str(c.args[1]) == cs.RelationshipType.CALLS.value
        and str(c.args[2][2]).endswith(".helper")
    ]
    assert len(calls) == 100
