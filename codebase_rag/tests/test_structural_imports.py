"""First-party imports in the structural tier (#3182)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor


def _imports(tmp_path: Path, files: dict[str, str]) -> set[tuple[str, str, str, str]]:
    for name, source in files.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(source, encoding="utf-8")
    sink = MagicMock()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=sink,
        repo_path=tmp_path,
        project_name="demo",
        parsers=parsers,
        queries=queries,
    ).run()
    return {
        (
            c.args[0][2],
            str(c.args[2][0]),
            c.args[2][2],
            (c.kwargs.get("properties") or {}).get(cs.KEY_IMPORTED_NAME, ""),
        )
        for c in sink.ensure_relationship_batch.call_args_list
        if c.args[1] == cs.RelationshipType.IMPORTS
    }


def test_structural_paths_are_relative_to_the_source(tmp_path: Path) -> None:
    edges = _imports(
        tmp_path,
        {
            "rb/app.rb": 'require_relative "util"\nrequire "acme/api"\nrequire "json"\n',
            "rb/util.rb": 'require_relative "app"\n',
            "rb/lib/acme/api.rb": "class Api; end",
            "sh/app.sh": "source ./lib.sh\n. ../shared.bash\n",
            "sh/lib.sh": "echo hi",
            "shared.bash": "echo hi",
            "nix/app.nix": "{ a = import ./util.nix; b = import ./dir; }",
            "nix/util.nix": "{}",
            "nix/dir/default.nix": "{}",
            "sol/App.sol": 'import "./Util.sol";\nimport {Foo as F, Bar} from "../Types.sol";',
            "sol/Util.sol": "contract Util {}",
            "Types.sol": "contract Foo {} contract Bar {}",
        },
    )
    assert edges == {
        ("demo.rb.app_rb", "Module", "demo.rb.util_rb", ""),
        ("demo.rb.app_rb", "Module", "demo.rb.lib.acme.api_rb", ""),
        ("demo.rb.app_rb", "ExternalModule", "json", ""),
        ("demo.rb.util_rb", "Module", "demo.rb.app_rb", ""),
        ("demo.sh.app_sh", "Module", "demo.sh.lib_sh", ""),
        ("demo.sh.app_sh", "Module", "demo.shared_bash", ""),
        ("demo.nix.app_nix", "Module", "demo.nix.util_nix", ""),
        ("demo.nix.app_nix", "Module", "demo.nix.dir.default_nix", ""),
        ("demo.sol.App_sol", "Module", "demo.sol.Util_sol", ""),
        ("demo.sol.App_sol", "Module", "demo.Types_sol", "Foo"),
        ("demo.sol.App_sol", "Module", "demo.Types_sol", "Bar"),
    }


def test_packages_and_module_declarations(tmp_path: Path) -> None:
    edges = _imports(
        tmp_path,
        {
            "hs/App.hs": "module App where\nimport qualified Data.Util as U\nimport Data.List\n",
            "hs/src/Data/Util.hs": "module Data.Util where\nfoo = 2",
            "ex/main.ex": "alias MyApp.Util\nimport MyApp.Helpers\nuse Plug\n",
            "ex/lib/choices.ex": "defmodule MyApp.Util do\nend\ndefmodule MyApp.Helpers do\nend",
            "kt/Main.kt": "package app\nimport com.acme.Store as S\nimport com.acme.*\nimport not.local.Thing\n",
            "kt/Records.kt": "package com.acme\nclass Store",
            "kt/More.kt": "package com.acme\nfun extra() = 2",
            "sw/Sources/App/F.swift": "import Model\nimport Foundation",
            "sw/Sources/Model/A.swift": "class User {}",
            "sw/Sources/Model/B.swift": "class Item {}",
        },
    )
    assert edges == {
        ("demo.hs.App_hs", "Module", "demo.hs.src.Data.Util_hs", ""),
        ("demo.hs.App_hs", "ExternalModule", "Data.List", ""),
        ("demo.ex.main_ex", "Module", "demo.ex.lib.choices_ex", "Util"),
        ("demo.ex.main_ex", "Module", "demo.ex.lib.choices_ex", "Helpers"),
        ("demo.ex.main_ex", "ExternalModule", "Plug", ""),
        ("demo.kt.Main_kt", "Module", "demo.kt.Records_kt", "Store"),
        ("demo.kt.Main_kt", "Module", "demo.kt.Records_kt", "*"),
        ("demo.kt.Main_kt", "Module", "demo.kt.More_kt", "*"),
        ("demo.kt.Main_kt", "ExternalModule", "not.local.Thing", ""),
        ("demo.sw.Sources.App.F_swift", "Module", "demo.sw.Sources.Model.A_swift", ""),
        ("demo.sw.Sources.App.F_swift", "Module", "demo.sw.Sources.Model.B_swift", ""),
        ("demo.sw.Sources.App.F_swift", "ExternalModule", "Foundation", ""),
    }


def test_ambiguous_and_outside_targets_have_no_internal_edges(tmp_path: Path) -> None:
    edges = _imports(
        tmp_path,
        {
            "app.rb": 'require "shared"\nrequire_relative "../escape"\nrequire_relative "unknown"\n',
            "one/lib/shared.rb": "def same; end",
            "two/lib/shared.rb": "def same; end",
            "Main.kt": "import foo.Bar",
            "a/X.kt": "package foo\nclass Bar",
            "b/X.kt": "package foo\nclass Bar",
        },
    )
    assert {target for _, label, target, _ in edges if label == "ExternalModule"} == {
        "shared",
        "../escape",
        "unknown",
        "foo.Bar",
    }
    assert all(label == "ExternalModule" for _, label, _, _ in edges)


def test_test_load_paths_and_expanded_ruby_paths(tmp_path: Path) -> None:
    edges = _imports(
        tmp_path,
        {
            "app/spec/example.rb": "require 'spec_helper'\nrequire 'logger'\nrequire File.expand_path('fixture', __dir__)",
            "app/spec/spec_helper.rb": "",
            "other/spec/spec_helper.rb": "",
            "app/spec/fixture.rb": "",
            "app/lib/internal/logger.rb": "",
        },
    )
    assert edges == {
        ("demo.app.spec.example_rb", "Module", "demo.app.spec.spec_helper_rb", ""),
        ("demo.app.spec.example_rb", "Module", "demo.app.spec.fixture_rb", ""),
        ("demo.app.spec.example_rb", "ExternalModule", "logger", ""),
    }


@pytest.mark.parametrize("reingest", [False, True], ids=["sync", "reingest"])
def test_provider_change_relinks_unchanged_importer(
    tmp_path: Path, reingest: bool
) -> None:
    from codebase_rag.tests.test_handoff import _embedded_graph
    from codebase_rag.tests.test_incremental_js_module_exports import (
        _lines,
        _updater,
        _write,
    )

    repo = tmp_path / "repo"
    _write(
        repo,
        {
            "App.sol": 'import "./Util.sol";',
            "use.rb": 'require_relative "tools"',
            "tools.rb": "def work; end",
        },
    )
    with _embedded_graph(tmp_path / "graph.sqlite") as sink:
        _updater(repo, sink, None).run(force=True)
        _write(repo, {"Util.sol": "contract Util {}"})
        (repo / "tools.rb").unlink()
        updater = _updater(repo, sink, None)
        if reingest:
            updater.reingest(["Util.sol", "tools.rb"])
        else:
            updater.run()
        synced = [line for line in _lines(sink, repo) if "IMPORTS" in line]
    with _embedded_graph(tmp_path / "full.sqlite") as sink:
        _updater(repo, sink, tmp_path / "clean").run(force=True)
        clean = [line for line in _lines(sink, repo) if "IMPORTS" in line]
    assert synced == clean
    assert any("demo.Util_sol" in line for line in synced)
    assert any("tools" in line and "ExternalModule" in line for line in synced)


def test_overloaded_functions_and_haskell_symbols(tmp_path: Path) -> None:
    edges = _imports(
        tmp_path,
        {
            "Main.kt": "import foo.convert",
            "First.kt": "package foo\nfun Int.convert() = this",
            "Second.kt": "package foo\nfun String.convert() = this",
            "App.hs": "module App where\nimport Data.Util (Box(..), ping)",
            "Util.hs": "module Data.Util where\ndata Box = Box Int\nping = 1",
        },
    )
    assert edges == {
        ("demo.Main_kt", "Module", "demo.First_kt", "convert"),
        ("demo.Main_kt", "Module", "demo.Second_kt", "convert"),
        ("demo.App_hs", "Module", "demo.Util_hs", "Box"),
        ("demo.App_hs", "Module", "demo.Util_hs", "ping"),
    }


def test_site_columns_are_bytes_even_after_leading_whitespace(tmp_path: Path) -> None:
    from codebase_rag.tests.test_ast_grep_tier import _run

    prefix = '  puts "é"; '
    line = prefix + 'require_relative "util"'
    graph = _run(tmp_path, {"app.rb": "\n\n" + line, "util.rb": "42"})
    (site,) = (
        c.kwargs["properties"]
        for c in graph.ensure_relationship_batch.call_args_list
        if c.args[1] == cs.RelationshipType.IMPORTS
    )
    assert site == {
        cs.KEY_LINE: 3,
        cs.KEY_END_LINE: 3,
        cs.KEY_COL: len(prefix.encode()),
        cs.KEY_END_COL: len(line.encode()),
    }


def test_haskell_imports_without_names_keep_their_module(tmp_path: Path) -> None:
    edges = _imports(
        tmp_path,
        {
            "App.hs": (
                "module App where\nimport Orphans ()\nimport Data.List ()\n"
                "import Util hiding (ping)\n"
            ),
            "Orphans.hs": "module Orphans where\n",
            "Util.hs": "module Util where\nping = 1\npong = 2\n",
        },
    )
    assert edges == {
        ("demo.App_hs", "Module", "demo.Orphans_hs", ""),
        ("demo.App_hs", "Module", "demo.Util_hs", ""),
        ("demo.App_hs", "ExternalModule", "Data.List", ""),
    }


@pytest.mark.parametrize(
    ("files", "relationship", "edited"),
    [
        (
            {"app.rb": 'require_relative "util"\n', "util.rb": "def ping; end\n"},
            cs.RelationshipType.IMPORTS,
            "app.rb",
        ),
        (
            {
                "app.f90": "subroutine app()\n  call util()\nend subroutine app\n",
                "util.f90": "subroutine util()\n  call far()\nend subroutine util\n",
                "far.f90": "subroutine far()\nend subroutine far\n",
            },
            cs.RelationshipType.CALLS,
            "app.f90",
        ),
    ],
)
def test_updating_one_file_keeps_its_links_to_unchanged_files(
    tmp_path: Path,
    files: dict[str, str],
    relationship: cs.RelationshipType,
    edited: str,
) -> None:
    if edited.endswith(".f90"):
        pytest.importorskip("tree_sitter_fortran")
    root = tmp_path / "demo"
    root.mkdir()
    for name, source in files.items():
        (root / name).write_text(source, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()

    def links() -> set[tuple[str, ...]]:
        return {edge for edge in store.edges if edge[2] == relationship}

    GraphUpdater(ingestor=store, repo_path=root, parsers=parsers, queries=queries).run()
    before = links()
    assert before
    with (root / edited).open("a", encoding="utf-8") as file:
        file.write("\n")
    GraphUpdater(
        ingestor=store,
        repo_path=root / edited,
        parsers=parsers,
        queries=queries,
        project_name="demo",
    ).run()
    assert links() == before
