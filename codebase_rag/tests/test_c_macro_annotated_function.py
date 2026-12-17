from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_nodes, get_relationships, run_updater

PROJECT = "c_macro_fn"


MODULE_QN = f"{PROJECT}.api"


HELPER = "static void helper(void) {}\n\n"


def _index(temp_repo: Path, mock_ingestor: MagicMock, source: str) -> None:
    project = temp_repo / PROJECT
    project.mkdir()
    (project / "Makefile").write_text("all:\n\tgcc -o api api.c\n")
    (project / "api.c").write_text(source)
    run_updater(project, mock_ingestor, skip_if_missing="c")


def _functions(mock_ingestor: MagicMock) -> dict[str, dict]:
    return {
        call[0][1][cs.KEY_QUALIFIED_NAME]: call[0][1]
        for call in get_nodes(mock_ingestor, cs.NodeLabel.FUNCTION)
    }


def _calls(mock_ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2])
        for c in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
    }


def _assert_named_with_calls(
    mock_ingestor: MagicMock, name: str, callee: str = "helper"
) -> None:
    functions = _functions(mock_ingestor)
    qn = f"{MODULE_QN}.{name}"
    assert qn in functions, sorted(functions)
    assert functions[qn][cs.KEY_NAME] == name
    assert not [q for q in functions if cs.PREFIX_ANONYMOUS in q], sorted(functions)
    assert (qn, f"{MODULE_QN}.{callee}") in _calls(mock_ingestor)


def test_macro_split_function_takes_return_type_from_split_declaration(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        f"{HELPER}int CJSON_CDECL main2(void)\n{{\n    helper();\n    return 0;\n}}\n",
    )
    props = _functions(mock_ingestor)[f"{MODULE_QN}.main2"]
    assert props[cs.KEY_RETURN_TYPE] == "int"
    assert props[cs.KEY_START_LINE] == 3
    assert props[cs.KEY_END_LINE] == 7


def test_cjson_test_main_is_named_main_and_calls_its_helpers(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # DaveGamble/cJSON test.c: `main` went anonymous, so it was no entry
    # point and both of its callees were reported as dead code.
    _index(
        temp_repo,
        mock_ingestor,
        "static void print_preallocated(void) {}\n"
        "static void create_objects(void) {}\n"
        "\n"
        "int CJSON_CDECL main(void)\n"
        "{\n"
        "    create_objects();\n"
        "    print_preallocated();\n"
        "    return 0;\n"
        "}\n",
    )
    _assert_named_with_calls(mock_ingestor, "main", "create_objects")
    assert (f"{MODULE_QN}.main", f"{MODULE_QN}.print_preallocated") in _calls(
        mock_ingestor
    )


def test_macro_invocation_statement_is_not_a_function(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        "DECLARE_THING(widget);\nREGISTER_HOOK(on_start)\nint counter;\n",
    )
    assert _functions(mock_ingestor) == {}


def test_function_pointer_declarations_are_not_functions(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        "int (*on_event)(void);\n"
        "typedef int (*callback_t)(void);\n"
        "int CJSON_CDECL (*hook)(void);\n"
        "static int (*handlers[4])(int);\n",
    )
    assert _functions(mock_ingestor) == {}
