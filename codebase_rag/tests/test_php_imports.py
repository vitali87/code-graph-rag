from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships


def test_php_use_statement_import(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    project_path = temp_repo / "php_imports_test"
    project_path.mkdir()

    (project_path / "Controller.php").write_text(
        encoding="utf-8",
        data="""<?php
namespace App\\Controller;

use App\\Service\\ProductService;
use App\\Repository\\ProductRepository as Repo;

class ProductController {
    public function index() {
        $service = new ProductService();
    }
}
""",
    )

    (project_path / "ProductService.php").write_text(
        encoding="utf-8",
        data="""<?php
namespace App\\Service;

class ProductService {
    public function getAll() { return []; }
}
""",
    )

    parsers, queries = load_parsers()
    if "php" not in parsers:
        pytest.skip("php parser not available")

    updater = GraphUpdater(
        ingestor=mock_ingestor,
        repo_path=project_path,
        parsers=parsers,
        queries=queries,
    )
    updater.run()

    import_rels = get_relationships(mock_ingestor, "IMPORTS")
    assert len(import_rels) >= 1

    controller_module = f"{project_path.name}.Controller"
    import_mapping = updater.factory.import_processor.import_mapping
    if controller_module in import_mapping:
        mapping = import_mapping[controller_module]
        assert "ProductService" in mapping
        assert mapping["ProductService"] == "App.Service.ProductService"
        assert "Repo" in mapping
        assert mapping["Repo"] == "App.Repository.ProductRepository"


def test_php_multiple_use_statements(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    project_path = temp_repo / "php_multi_imports"
    project_path.mkdir()

    (project_path / "app.php").write_text(
        encoding="utf-8",
        data="""<?php
use Foo\\Bar;
use Baz\\Qux;

function run() {
    $b = new Bar();
    $q = new Qux();
}
""",
    )

    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=mock_ingestor,
        repo_path=project_path,
        parsers=parsers,
        queries=queries,
    )
    updater.run()

    app_module = f"{project_path.name}.app"
    mapping = updater.factory.import_processor.import_mapping.get(app_module, {})
    assert "Bar" in mapping
    assert "Qux" in mapping


def test_absolute_use_does_not_create_empty_or_dotted_external_modules(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "php_absolute"
    project.mkdir()
    (project / "main.php").write_text(
        r"""<?php
namespace App;
use Vendor\Widget as V;
use \Vendor\Widget as W;
use \Gadget;
use Gadget as G;
use \Vendor\{Service as S, Tools\Runner as R};
use function \Vendor\work;
use const \Vendor\LIMIT;
""",
        encoding="utf-8",
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing="php")
    mapping = updater.factory.import_processor.import_mapping["php_absolute.main"]
    assert mapping == {
        "V": "Vendor.Widget",
        "W": "Vendor.Widget",
        "S": "Vendor.Service",
        "R": "Vendor.Tools.Runner",
        "work": "Vendor.work",
        "LIMIT": "Vendor.LIMIT",
    }
    imports = get_relationships(mock_ingestor, cs.RelationshipType.IMPORTS)
    assert {edge.args[2][2] for edge in imports} == {
        "Vendor",
        "Vendor.Tools",
        "Vendor.work",
    }
