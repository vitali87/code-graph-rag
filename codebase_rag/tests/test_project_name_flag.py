from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import _MockIngestor, get_node_names
from codebase_rag.utils.path_utils import derive_project_name


@pytest.fixture(scope="module")
def parsers_and_queries() -> tuple[dict, dict]:
    return load_parsers()


def _make_updater(
    repo_path: Path,
    ingestor: MagicMock,
    parsers_and_queries: tuple[dict, dict],
    project_name: str | None = None,
) -> GraphUpdater:
    parsers, queries = parsers_and_queries
    return GraphUpdater(
        ingestor=ingestor,
        repo_path=repo_path,
        parsers=parsers,
        queries=queries,
        project_name=project_name,
    )


def test_default_explicit_and_directory_edge_case_project_names(
    temp_repo: Path, mock_ingestor: MagicMock, parsers_and_queries: tuple[dict, dict]
) -> None:
    default_name = temp_repo.resolve().name
    for val in (None, "", "   "):
        assert (
            _make_updater(
                temp_repo, mock_ingestor, parsers_and_queries, project_name=val
            ).project_name
            == default_name
        )

    for explicit in ("MyProject", "my-cool-project", "com.example.app"):
        assert (
            _make_updater(
                temp_repo, mock_ingestor, parsers_and_queries, project_name=explicit
            ).project_name
            == explicit
        )

    for dirname, override in (
        ("src", "BlazingRenderer"),
        ("main", "ActualProjectName"),
    ):
        sub = temp_repo / dirname
        sub.mkdir()
        assert (
            _make_updater(
                sub, mock_ingestor, parsers_and_queries, project_name=override
            ).project_name
            == override
        )
        assert (
            _make_updater(sub, mock_ingestor, parsers_and_queries).project_name
            == dirname
        )

    ver = temp_repo / "v1.3.2"
    ver.mkdir()
    assert (
        _make_updater(
            ver, mock_ingestor, parsers_and_queries, project_name="my-library"
        ).project_name
        == "my-library"
    )
    ver_default = _make_updater(ver, mock_ingestor, parsers_and_queries).project_name
    assert ver_default == derive_project_name(ver) and ver_default.startswith(
        "v1_3_2__"
    )

    nested = temp_repo / "BRender" / "BlazingRenderer"
    nested.mkdir(parents=True)
    assert (
        _make_updater(
            nested, mock_ingestor, parsers_and_queries, project_name="BlazingRenderer"
        ).project_name
        == "BlazingRenderer"
    )


def test_factory_and_processor_project_name_propagation(
    temp_repo: Path, mock_ingestor: MagicMock, parsers_and_queries: tuple[dict, dict]
) -> None:
    parsers, queries = parsers_and_queries
    capture = resolve_capture(["io"])
    pos = GraphUpdater(
        mock_ingestor,
        temp_repo,
        parsers,
        queries,
        None,
        None,
        "positional-project",
        capture,
        True,
    )
    assert (
        pos.capture is capture
        and pos.skip_embeddings is True
        and pos.project_named is True
    )

    default_u = _make_updater(temp_repo, mock_ingestor, parsers_and_queries)
    assert default_u.factory.project_name == temp_repo.resolve().name

    custom = _make_updater(
        temp_repo, mock_ingestor, parsers_and_queries, project_name="CustomName"
    )
    for obj in (
        custom.factory,
        custom.factory.structure_processor,
        custom.factory.import_processor,
        custom.factory.definition_processor,
        custom.factory.call_processor,
        custom.factory.type_inference,
    ):
        assert obj.project_name == "CustomName"


def test_qualified_name_integration_with_override_and_default(
    tmp_path: Path, parsers_and_queries: tuple[dict, dict]
) -> None:
    repo = tmp_path / "sample_repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "hello.py").write_text("def greet():\n    pass\n", encoding="utf-8")
    (repo / "models.py").write_text("class User:\n    pass\n", encoding="utf-8")
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "core.py").write_text("def run():\n    pass\n", encoding="utf-8")

    m_override = _MockIngestor()
    _make_updater(repo, m_override, parsers_and_queries, project_name="MyApp").run(
        force=True
    )
    assert "MyApp.hello" in get_node_names(m_override, "Module")
    assert "MyApp.models.User" in get_node_names(m_override, "Class")
    funcs = get_node_names(m_override, "Function")
    assert {"MyApp.hello.greet", "MyApp.pkg.core.run"} <= funcs
    assert "sample_repo.hello.greet" not in funcs

    m_default = _MockIngestor()
    _make_updater(repo, m_default, parsers_and_queries).run(force=True)
    assert "sample_repo.hello.greet" in get_node_names(m_default, "Function")
