"""Every branch of a C# conditional is read, not just the first (PR 4342).

tree-sitter-c-sharp 0.25 makes one token of everything from an `#elif` or
`#else` to the `#endif`, so what only those branches declare is read again.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.cpp.preproc_recovery import parse_with_preproc_recovery
from codebase_rag.parsers.utils import safe_decode_text, syntax_faults
from codebase_rag.tests.conftest import get_node_names, run_updater

SKIP = "c_sharp"


def _methods(source: str) -> list[str | None]:
    parser = load_parsers()[0].get(cs.SupportedLanguage.CSHARP)
    if parser is None:
        pytest.skip("c_sharp parser not available")
    code = source.encode()
    root = parse_with_preproc_recovery(
        parser, code, cs.SupportedLanguage.CSHARP
    ).root_node
    assert not syntax_faults(root)
    names: list[tuple[int, str | None]] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == cs.TS_CSHARP_METHOD_DECLARATION:
            name = node.child_by_field_name(cs.FIELD_NAME)
            assert name is not None
            # Reading the branches moves nothing.
            assert code[name.start_byte : name.end_byte] == name.text
            names.append((name.start_byte, safe_decode_text(name)))
        stack.extend(node.children)
    return [name for _, name in sorted(names)]


def test_members_of_every_branch_are_read() -> None:
    assert _methods(
        "class C {\n"
        "#if A\n"
        "    void First() { }\n"
        "#elif B // the other build\n"
        "    void Second() { }\n"
        "#else\n"
        "#if D\n"
        "    void Third() { }\n"
        "# else\n"
        "    void Fourth() { }\n"
        "#endif\n"
        "    void Fifth() { }\n"
        "#endif\n"
        "    void Last() { }\n"
        "}\n"
    ) == ["First", "Second", "Third", "Fourth", "Fifth", "Last"]


def test_an_empty_first_branch_hides_nothing() -> None:
    assert _methods("class C {\n#if A\n#else\n    void Other() { }\n#endif\n}\n") == [
        "Other"
    ]


def test_alternatives_for_one_place_keep_the_first() -> None:
    """Two bodies or two headers cannot stand side by side, and a conditional
    whose branches can is still read beside one whose cannot."""
    assert _methods(
        "class C {\n"
        "    void Body()\n"
        "#if A\n"
        "        => X();\n"
        "#else\n"
        "        => Y();\n"
        "#endif\n"
        "#if A\n"
        "    void Header(int a) {\n"
        "#else\n"
        "    void Header() {\n"
        "#endif\n"
        "    }\n"
        "#if A\n"
        "    void One() { }\n"
        "#else\n"
        "    void Two() { }\n"
        "#endif\n"
        "}\n"
    ) == ["Body", "Header", "One", "Two"]


def test_a_branch_that_does_not_parse_beside_the_first_leaves_the_others() -> None:
    assert _methods(
        "class C {\n"
        "#if A\n"
        "    void One() { }\n"
        "#else\n"
        "    void Two() { }\n"
        "#endif\n"
        "#if A\n"
        "    void Three() { }\n"
        "#else\n"
        "    void Four( { }\n"
        "#endif\n"
        "#if A\n"
        "    void Five() { }\n"
        "#else\n"
        "    void Six() { }\n"
        "#endif\n"
        "}\n"
    ) == ["One", "Two", "Three", "Five", "Six"]


def test_a_member_stays_in_the_first_of_two_namespaces(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "branches"
    project.mkdir()
    (project / "C.cs").write_text(
        "#if A\nnamespace N;\n#else\nnamespace M;\n#endif\npublic class C { }\n",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)
    assert [
        name.rsplit(".", 2)[-2:]
        for name in get_node_names(mock_ingestor, cs.NodeLabel.CLASS.value)
    ] == [["N", "C"]]


def test_a_directive_in_a_string_is_text() -> None:
    assert _methods(
        'class C {\n    string s = @"\n#if A\n#else\n#endif\n";\n    void M() { }\n}\n'
    ) == ["M"]


def test_a_class_of_the_other_branch_reaches_the_graph(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "branches"
    project.mkdir()
    (project / "C.cs").write_text(
        "namespace N;\n"
        "#if A\n"
        "public class Old { }\n"
        "#else\n"
        "public class New\n"
        "{\n"
        "    public void Run() { }\n"
        "}\n"
        "#endif\n",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)
    assert {
        name.rsplit(".", 1)[-1]
        for name in get_node_names(mock_ingestor, cs.NodeLabel.CLASS.value)
    } == {"Old", "New"}
    assert {
        name.rsplit(".", 1)[-1]
        for name in get_node_names(mock_ingestor, cs.NodeLabel.METHOD.value)
    } == {"Run"}


def test_a_declaration_starts_at_its_conditional_attribute(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """Not at the `#if` above it: the compiler's own span starts there."""
    project = temp_repo / "branches"
    project.mkdir()
    (project / "C.cs").write_text(
        "#if A\n[Obsolete]\n#endif\npublic class C\n{\n"
        "#if A\n    [Obsolete]\n#endif\n    public void M() { }\n}\n",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)
    starts = {
        call.args[1][cs.KEY_NAME]: call.args[1][cs.KEY_START_LINE]
        for call in mock_ingestor.ensure_node_batch.call_args_list
        if call.args[0] in (cs.NodeLabel.CLASS.value, cs.NodeLabel.METHOD.value)
    }
    assert starts == {"C": 2, "M": 7}
