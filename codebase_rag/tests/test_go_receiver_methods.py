from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.constants import (
    KEY_QUALIFIED_NAME,
    NodeLabel,
    RelationshipType,
)
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_nodes,
    get_relationships,
)


@pytest.fixture
def go_methods_project(temp_repo: Path) -> Path:
    project_path = temp_repo / "go_methods_test"
    project_path.mkdir()
    (project_path / "go.mod").write_text(
        encoding="utf-8", data="module go_methods_test\n\ngo 1.22\n"
    )
    (project_path / "shapes.go").write_text(
        encoding="utf-8",
        data="""package shapes

type Point struct {
\tX int
\tY int
}

type Celsius float64

func (p Point) Area() float64 {
\treturn 0.0
}

func (p *Point) Scale(f float64) {
\tp.X = p.X * int(f)
}

func (c Celsius) ToFahrenheit() float64 {
\treturn float64(c)*9/5 + 32
}

func NewPoint(x int, y int) Point {
\treturn Point{X: x, Y: y}
}
""",
    )
    return project_path


def _method_qns(mock_ingestor: MagicMock) -> set[str]:
    return {
        str(node[0][1].get(KEY_QUALIFIED_NAME))
        for node in get_nodes(mock_ingestor, NodeLabel.METHOD)
    }


def test_go_value_receiver_method_is_method_node(
    go_methods_project: Path, mock_ingestor: MagicMock
) -> None:
    # Value receiver, pointer receiver, defined-type receiver, free function
    # exclusion, and DEFINES_METHOD edges on the shared shapes.go fixture.
    create_and_run_updater(go_methods_project, mock_ingestor, skip_if_missing="go")
    project = go_methods_project.name
    methods = _method_qns(mock_ingestor)
    assert f"{project}.shapes.Point.Area" in methods
    assert f"{project}.shapes.Point.Scale" in methods
    assert f"{project}.shapes.Celsius.ToFahrenheit" in methods

    function_qns = {
        str(node[0][1].get(KEY_QUALIFIED_NAME))
        for node in get_nodes(mock_ingestor, NodeLabel.FUNCTION)
    }
    assert f"{project}.shapes.NewPoint" in function_qns
    assert f"{project}.shapes.Area" not in function_qns
    assert f"{project}.shapes.Point.Area" not in function_qns

    defines_method = get_relationships(
        mock_ingestor, RelationshipType.DEFINES_METHOD.value
    )
    pairs = {(call[0][0][2], call[0][2][2]) for call in defines_method}
    assert (f"{project}.shapes.Point", f"{project}.shapes.Point.Area") in pairs
    assert (
        f"{project}.shapes.Celsius",
        f"{project}.shapes.Celsius.ToFahrenheit",
    ) in pairs


def test_go_crossfile_method_binds_to_declaring_type(temp_repo: Path) -> None:
    # Cross-file package binding, external `_test` package invisibility, and
    # production binding past an external-test decoy.
    xfile = temp_repo / "go_xfile_test"
    xfile.mkdir()
    (xfile / "go.mod").write_text("module go_xfile_test\n\ngo 1.22\n", encoding="utf-8")
    (xfile / "types.go").write_text(
        "package shapes\n\ntype Point struct {\n\tX int\n}\n", encoding="utf-8"
    )
    (xfile / "ops.go").write_text(
        "package shapes\n\nfunc (p Point) Scale(k int) int {\n\treturn p.X * k\n}\n",
        encoding="utf-8",
    )
    x_ingestor = MagicMock()
    create_and_run_updater(xfile, x_ingestor, skip_if_missing="go")
    assert f"{xfile.name}.types.Point.Scale" in _method_qns(x_ingestor)
    pairs = {
        (call[0][0][2], call[0][2][2])
        for call in get_relationships(x_ingestor, RelationshipType.DEFINES_METHOD.value)
    }
    assert (f"{xfile.name}.types.Point", f"{xfile.name}.types.Point.Scale") in pairs

    ext = temp_repo / "go_extpkg_test"
    ext.mkdir()
    (ext / "go.mod").write_text("module go_extpkg_test\n\ngo 1.22\n", encoding="utf-8")
    (ext / "types_test.go").write_text(
        "package shapes_test\n\ntype Point struct {\n\tX int\n}\n", encoding="utf-8"
    )
    (ext / "ops_test.go").write_text(
        "package shapes\n\nfunc (p Point) Scale(k int) int {\n\treturn k\n}\n",
        encoding="utf-8",
    )
    ext_ingestor = MagicMock()
    create_and_run_updater(ext, ext_ingestor, skip_if_missing="go")
    ext_qns = _method_qns(ext_ingestor)
    assert f"{ext.name}.types_test.Point.Scale" not in ext_qns, ext_qns
    assert f"{ext.name}.ops_test.Point.Scale" in ext_qns, ext_qns

    decoy = temp_repo / "go_decoy_test"
    decoy.mkdir()
    (decoy / "go.mod").write_text("module go_decoy_test\n\ngo 1.22\n", encoding="utf-8")
    (decoy / "types.go").write_text(
        "package shapes\n\ntype Point struct {\n\tX int\n}\n", encoding="utf-8"
    )
    (decoy / "decoy_test.go").write_text(
        "package shapes_test\n\ntype Point struct{}\n", encoding="utf-8"
    )
    (decoy / "ops_test.go").write_text(
        "package shapes\n\nfunc (p Point) Scale(k int) int {\n\treturn p.X * k\n}\n",
        encoding="utf-8",
    )
    decoy_ingestor = MagicMock()
    create_and_run_updater(decoy, decoy_ingestor, skip_if_missing="go")
    decoy_qns = _method_qns(decoy_ingestor)
    assert f"{decoy.name}.types.Point.Scale" in decoy_qns, decoy_qns
    assert f"{decoy.name}.decoy_test.Point.Scale" not in decoy_qns, decoy_qns


def test_container_resolution_uses_directory_for_disambiguated_modules(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `svc/types.go` beside `svc/types.py` is the module `svc.types.go`, one
    # segment deeper than its package's other files, so a package read off the
    # qualified names would hold `ops.go` and `types.go` apart. The method
    # still belongs to the type of its directory.
    root = temp_repo / "proj"
    (root / "svc").mkdir(parents=True)
    for name, source in (
        ("go.mod", "module example.com/proj\n\ngo 1.22\n"),
        ("svc/types.go", "package shapes\n\ntype Point struct{ X int }\n"),
        ("svc/types.py", "class Point:\n    pass\n"),
        (
            "svc/ops.go",
            "package shapes\n\nfunc (p Point) Scale(k int) int { return p.X * k }\n",
        ),
    ):
        (root / name).write_text(source, encoding="utf-8")
    create_and_run_updater(root, mock_ingestor, skip_if_missing="go")
    owners = {
        call[0][0][2]
        for call in get_relationships(
            mock_ingestor, RelationshipType.DEFINES_METHOD.value
        )
        if call[0][2][2].endswith(".Scale")
    }
    assert owners == {"proj.svc.types.go.Point"}
