from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import get_nodes, run_updater

TS_CODE = (
    "interface Greeter {\n"
    "    greet(): string;\n"
    "}\n\n"
    "enum Direction {\n"
    "    Up = 'UP',\n"
    "    Down = 'DOWN',\n"
    "}\n\n"
    "class MyGreeter implements Greeter {\n"
    "    greet(): string { return 'hi'; }\n"
    "}\n"
)

CPP_MODULE_INTERFACE = "export module mymod;\nexport int add(int a, int b);\n"

CPP_MODULE_IMPL = "module mymod;\nint add(int a, int b) { return a + b; }\n"


@pytest.fixture(scope="module")
def parsers_and_queries() -> tuple:
    return load_parsers()


@pytest.fixture
def python_project(temp_repo: Path) -> Path:
    project_path = temp_repo / "abs_path_test"
    project_path.mkdir()

    pkg_dir = project_path / "mypkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("")

    (pkg_dir / "mymodule.py").write_text(
        "class MyClass:\n"
        "    def my_method(self):\n"
        "        pass\n"
        "\n"
        "def my_function():\n"
        "    pass\n"
    )

    misc_dir = project_path / "misc"
    misc_dir.mkdir()
    (misc_dir / "notes.txt").write_text("not a package")

    (project_path / "standalone.py").write_text("def standalone_func():\n    pass\n")

    return project_path


def test_python_nodes_have_resolved_posix_absolute_path_and_project_has_none(
    python_project: Path,
    mock_ingestor: MagicMock,
    parsers_and_queries: tuple,
) -> None:
    if cs.SupportedLanguage.PYTHON not in parsers_and_queries[0]:
        pytest.skip("Python parser not available")
    run_updater(python_project, mock_ingestor)

    for label, needs_rel in (
        (cs.NodeLabel.FILE, False),
        (cs.NodeLabel.MODULE, False),
        (cs.NodeLabel.PACKAGE, False),
        (cs.NodeLabel.FUNCTION, True),
        (cs.NodeLabel.CLASS, True),
        (cs.NodeLabel.METHOD, True),
        (cs.NodeLabel.FOLDER, False),
    ):
        nodes = get_nodes(mock_ingestor, label)
        assert len(nodes) > 0, label
        for node_call in nodes:
            props = node_call[0][1]
            abs_path = props[cs.KEY_ABSOLUTE_PATH]
            assert Path(abs_path).is_absolute() and "\\" not in abs_path
            if label == cs.NodeLabel.FILE:
                assert abs_path == Path(abs_path).resolve().as_posix()
            if needs_rel:
                assert cs.KEY_PATH in props

    mymodule_nodes = [
        c
        for c in get_nodes(mock_ingestor, cs.NodeLabel.MODULE)
        if c[0][1].get(cs.KEY_NAME) == "mymodule.py"
    ]
    assert len(mymodule_nodes) == 1
    assert (
        mymodule_nodes[0][0][1][cs.KEY_ABSOLUTE_PATH]
        == (python_project / "mypkg" / "mymodule.py").resolve().as_posix()
    )

    project_nodes = get_nodes(mock_ingestor, cs.NodeLabel.PROJECT)
    assert project_nodes and all(
        cs.KEY_ABSOLUTE_PATH not in c[0][1] for c in project_nodes
    )


def test_typescript_interface_and_enum_nodes_have_absolute_path(
    temp_repo: Path,
    mock_ingestor: MagicMock,
    parsers_and_queries: tuple,
) -> None:
    if cs.SupportedLanguage.TS not in parsers_and_queries[0]:
        pytest.skip("TypeScript parser not available")
    project_path = temp_repo / "ts_abs_test"
    project_path.mkdir()
    (project_path / "types.ts").write_text(TS_CODE)
    run_updater(project_path, mock_ingestor)

    for label in (cs.NodeLabel.INTERFACE, cs.NodeLabel.ENUM):
        nodes = get_nodes(mock_ingestor, label)
        assert nodes and all(
            Path(c[0][1][cs.KEY_ABSOLUTE_PATH]).is_absolute() for c in nodes
        )


def test_cpp_module_interface_and_implementation_have_absolute_path(
    temp_repo: Path,
    mock_ingestor: MagicMock,
    parsers_and_queries: tuple,
) -> None:
    if cs.SupportedLanguage.CPP not in parsers_and_queries[0]:
        pytest.skip("C++ parser not available")
    project_path = temp_repo / "cpp_abs_test"
    project_path.mkdir()
    (project_path / "mymod.cppm").write_text(CPP_MODULE_INTERFACE)
    (project_path / "mymod_impl.cpp").write_text(CPP_MODULE_IMPL)
    run_updater(project_path, mock_ingestor)

    for label in (
        cs.NodeLabel.MODULE_INTERFACE,
        cs.NodeLabel.MODULE_IMPLEMENTATION,
    ):
        for node_call in get_nodes(mock_ingestor, label):
            assert Path(node_call[0][1][cs.KEY_ABSOLUTE_PATH]).is_absolute()
