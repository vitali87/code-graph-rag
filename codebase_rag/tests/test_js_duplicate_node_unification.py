# One JS/TS source function must yield a single graph node: named passes claim
# spans first and deferred anonymous registration fills only unclaimed spans,
# with nested definitions and Pass-3 calls attributing to the surviving node.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_relationships, run_updater


def _function_nodes_by_location(
    mock_ingestor: MagicMock,
) -> dict[tuple[str, int], set[str]]:
    by_loc: dict[tuple[str, int], set[str]] = {}
    for call in mock_ingestor.ensure_node_batch.call_args_list:
        if str(call.args[0]) not in (
            cs.NodeLabel.FUNCTION.value,
            cs.NodeLabel.METHOD.value,
        ):
            continue
        props = call.args[1]
        path, start = props.get(cs.KEY_PATH), props.get(cs.KEY_START_LINE)
        if path is not None and start is not None:
            by_loc.setdefault((str(path), int(start)), set()).add(
                props[cs.KEY_QUALIFIED_NAME]
            )
    return by_loc


def _assert_single_node_per_location(mock_ingestor: MagicMock) -> None:
    duplicated = {
        loc: qns
        for loc, qns in _function_nodes_by_location(mock_ingestor).items()
        if len(qns) > 1
    }
    assert not duplicated, duplicated


def _all_function_qns(mock_ingestor: MagicMock) -> set[str]:
    return {
        qn
        for qn_set in _function_nodes_by_location(mock_ingestor).values()
        for qn in qn_set
    }


def _defines_pairs(mock_ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (str(call.args[0][2]), str(call.args[2][2]))
        for call in get_relationships(mock_ingestor, cs.RelationshipType.DEFINES.value)
    }


def test_named_exports_object_literals_prototypes_and_callbacks_unify_nodes(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "binary.js").write_text(
        "exports.readByte = function (b) { return b > 127 ? b - 256 : b; };\n"
    )
    (temp_repo / "hello.js").write_text(
        'var helloHandler = { hello_func: function (r) { return "Hi " + r; } };\n'
    )
    (temp_repo / "connection.js").write_text(
        "var Connection = (exports.Connection = function (s) { this.stream = s; });\n"
    )
    (temp_repo / "reader.js").write_text(
        "function Reader(buf) { this.buf = buf; }\n"
        "Reader.prototype.readAll = function () { return this.buf; };\n"
    )
    (temp_repo / "timer.js").write_text(
        "setTimeout(function () { return 42; }, 100);\n"
    )
    (temp_repo / "word.js").write_text(
        "function shift(b) { return b << 1; }\n"
        "exports.readWord = function (b) { return shift(b); };\n"
    )
    run_updater(temp_repo, mock_ingestor, skip_if_missing="javascript")

    project = temp_repo.name
    qns = _all_function_qns(mock_ingestor)
    assert f"{project}.binary.readByte" in qns
    assert any(qn.endswith("hello_func") for qn in qns)
    assert f"{project}.connection.Connection" in qns
    assert not any(
        cs.DUP_QN_MARKER in qn for qn in qns if qn.startswith(f"{project}.connection.")
    )
    assert f"{project}.reader.Reader.readAll" in qns
    assert any(
        qn.startswith(f"{project}.timer.")
        and qn.rsplit(cs.SEPARATOR_DOT, 1)[-1].startswith(cs.PREFIX_ANONYMOUS)
        for qn in qns
    )
    _assert_single_node_per_location(mock_ingestor)

    callers = {
        str(call.args[0][2])
        for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS.value)
        if str(call.args[2][2]) == f"{project}.word.shift"
    }
    assert f"{project}.word.readWord" in callers


def test_same_line_named_functions_each_keep_one_node(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "same_line.js").write_text(
        "exports.a = function () { return 1; }; exports.b = function () { return 2; };\n"
    )
    run_updater(temp_repo, mock_ingestor, skip_if_missing="javascript")

    project = temp_repo.name
    qns = _all_function_qns(mock_ingestor)
    assert f"{project}.same_line.a" in qns
    assert f"{project}.same_line.b" in qns
    assert not any(cs.DUP_QN_MARKER in qn for qn in qns)
    assert not any(
        qn.rsplit(cs.SEPARATOR_DOT, 1)[-1].startswith(cs.PREFIX_ANONYMOUS) for qn in qns
    )


def test_nested_functions_parent_to_claimed_and_disambiguated_enclosing_nodes(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "transport.js").write_text(
        "exports.receiver = function (cb) { return function (d) { return cb(d); }; };\n"
    )
    (temp_repo / "suite.js").write_text(
        'register("first", function t(x) { return x; });\n'
        'register("second", function t(y) { return function inner() { return y; }; });\n'
    )
    (temp_repo / "eager.js").write_text(
        "exports.receiver = function (cb) {\n"
        "  function helper(d) { return cb(d); }\n"
        "  return helper;\n};\n"
    )
    run_updater(temp_repo, mock_ingestor, skip_if_missing="javascript")

    pairs = _defines_pairs(mock_ingestor)
    assert any(
        parent.endswith(".transport.receiver")
        and cs.PREFIX_ANONYMOUS in child.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        for parent, child in pairs
    ), pairs
    inner_parents = {parent for parent, child in pairs if child.endswith(".inner")}
    assert any(cs.DUP_QN_MARKER in parent for parent in inner_parents), inner_parents
    helper_parents = {parent for parent, child in pairs if child.endswith(".helper")}
    assert any(parent.endswith(".eager.receiver") for parent in helper_parents), (
        helper_parents
    )
