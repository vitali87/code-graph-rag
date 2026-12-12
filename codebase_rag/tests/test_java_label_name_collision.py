from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.constants import NODE_UNIQUE_CONSTRAINTS, NodeLabel
from codebase_rag.tests.conftest import (
    get_node_names,
    get_nodes,
    get_qualified_names,
    get_relationships,
    run_updater,
)
from codebase_rag.types_defs import NodeType


@pytest.fixture
def java_label_collision_project(temp_repo: Path) -> Path:
    project_path = temp_repo / "java_label_collision"
    project_path.mkdir()
    src = project_path / "src" / "main" / "java" / "com" / "example"
    src.mkdir(parents=True)
    return project_path


def _src_dir(project: Path) -> Path:
    return project / "src" / "main" / "java" / "com" / "example"


def _has_qn_ending(qns: set[str], suffix: str) -> bool:
    return any(qn.endswith(suffix) for qn in qns)


def test_types_named_like_graph_labels_keep_node_types_and_defines(
    java_label_collision_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    src = _src_dir(java_label_collision_project)
    files = {
        "Interface.java": "package com.example;\npublic interface Interface { void doSomething(); }\n",
        "Enum.java": "package com.example;\npublic enum Enum { VALUE_A, VALUE_B }\n",
        "Class.java": "package com.example;\npublic class Class { public void run() {} }\n",
        "Function.java": "package com.example;\npublic class Function { public void execute() {} }\n",
        "Method.java": "package com.example;\npublic class Method { public void invoke() {} }\n",
        "Module.java": "package com.example;\npublic class Module { public void load() {} }\n",
    }
    for name, data in files.items():
        (src / name).write_text(data, encoding="utf-8")
    run_updater(java_label_collision_project, mock_ingestor, skip_if_missing="java")

    interface_qns = get_qualified_names(get_nodes(mock_ingestor, NodeType.INTERFACE))
    enum_qns = get_qualified_names(get_nodes(mock_ingestor, NodeType.ENUM))
    class_qns = get_node_names(mock_ingestor, NodeType.CLASS)

    assert _has_qn_ending(interface_qns, ".Interface"), interface_qns
    assert not [qn for qn in class_qns if qn.endswith(".Interface")]
    assert _has_qn_ending(enum_qns, ".Enum"), enum_qns
    assert not [qn for qn in class_qns if qn.endswith(".Enum")]
    for cls_suffix in (".Class", ".Function", ".Method", ".Module"):
        assert _has_qn_ending(class_qns, cls_suffix), class_qns

    non_class_qns = get_node_names(mock_ingestor, NodeType.FUNCTION) | get_node_names(
        mock_ingestor, NodeType.METHOD
    )
    assert not [
        qn for qn in non_class_qns if qn.endswith((".Function", ".Method", ".Module"))
    ]

    defines_targets = {
        (str(rel.args[2][2]), rel.args[2][0])
        for rel in get_relationships(mock_ingestor, "DEFINES")
        if len(rel.args) >= 3
        and isinstance(rel.args[2], tuple)
        and len(rel.args[2]) >= 3
    }
    assert any(
        qn.endswith(".Interface") and label == NodeType.INTERFACE
        for qn, label in defines_targets
    )
    assert any(
        qn.endswith(".Enum") and label == NodeType.ENUM for qn, label in defines_targets
    )


def test_class_implementing_interface_named_interface(
    java_label_collision_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    src = _src_dir(java_label_collision_project)
    (src / "Interface.java").write_text(
        "package com.example;\npublic interface Interface { void doSomething(); }\n",
        encoding="utf-8",
    )
    (src / "Implementor.java").write_text(
        "package com.example;\n"
        "public class Implementor implements Interface {\n"
        "    public void doSomething() {}\n"
        "}\n",
        encoding="utf-8",
    )
    run_updater(java_label_collision_project, mock_ingestor, skip_if_missing="java")

    assert _has_qn_ending(
        get_node_names(mock_ingestor, NodeType.INTERFACE), ".Interface"
    )
    assert _has_qn_ending(get_node_names(mock_ingestor, NodeType.CLASS), ".Implementor")
    assert any(
        isinstance(rel.args[0], tuple)
        and len(rel.args[0]) >= 3
        and str(rel.args[0][2]).endswith(".Implementor")
        for rel in get_relationships(mock_ingestor, "IMPLEMENTS")
        if len(rel.args) >= 3
    )


def test_all_node_labels_have_constraints() -> None:
    assert NODE_UNIQUE_CONSTRAINTS[NodeLabel.INTERFACE] == "qualified_name"
    assert NODE_UNIQUE_CONSTRAINTS[NodeLabel.ENUM] == "qualified_name"
    for label in NodeLabel:
        assert label.value in NODE_UNIQUE_CONSTRAINTS, (
            f"NodeLabel.{label.name} ('{label.value}') missing from NODE_UNIQUE_CONSTRAINTS"
        )
