import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import (
    _MockIngestor,
    get_node_names,
    get_relationships,
    run_updater,
)


@pytest.fixture
def cpp_single_file(temp_repo: Path) -> Path:
    test_file = temp_repo / "cmGlobalFastbuildGenerator.cxx"
    test_file.write_text(
        encoding="utf-8",
        data="""
#include <map>
#include <set>
#include <string>

static std::map<std::string, std::string> const compilerIdToFastbuildFamily = {
    {"GNU", "gcc"},
    {"Clang", "clang"},
};

static std::set<std::string> const supportedLanguages = {
    "C",
    "CXX",
};

template <class T>
T generateAlias(std::string const& name) { return T(); }

static void helperFunc() {}

class FastbuildTarget {
public:
    void GenerateAliases();
};

void FastbuildTarget::GenerateAliases() {
    auto alias = generateAlias("test");
}

void freeFunction() {
    helperFunc();
}
""",
    )
    return test_file


@pytest.fixture
def ran_single_file_updater(cpp_single_file: Path, mock_ingestor: MagicMock) -> None:
    from codebase_rag.graph_updater import GraphUpdater
    from codebase_rag.parser_loader import load_parsers

    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=mock_ingestor,
        repo_path=cpp_single_file,
        parsers=parsers,
        queries=queries,
    )
    updater.run()


def test_single_file_and_directory_repo_path_graph(
    ran_single_file_updater: None,
    temp_repo: Path,
    mock_ingestor: MagicMock,
) -> None:
    functions = get_node_names(mock_ingestor, "Function")
    methods = get_node_names(mock_ingestor, "Method")
    classes = get_node_names(mock_ingestor, "Class")
    assert any("generateAlias" in qn for qn in functions)
    assert any("helperFunc" in qn for qn in functions)
    assert any("freeFunction" in qn for qn in functions)
    assert any("GenerateAliases" in qn for qn in methods)
    assert any("FastbuildTarget" in qn for qn in classes)
    assert len(get_relationships(mock_ingestor, "DEFINES")) >= 3
    assert len(get_relationships(mock_ingestor, "DEFINES_METHOD")) >= 1
    assert len(get_relationships(mock_ingestor, "CALLS")) >= 1

    project = temp_repo / "normal_project"
    project.mkdir()
    (project / "main.cpp").write_text(
        "void doStuff() {}\nint main() { doStuff(); return 0; }\n", encoding="utf-8"
    )
    dir_mock = _MockIngestor()
    run_updater(project, dir_mock)
    dir_funcs = get_node_names(dir_mock, "Function")
    assert any("doStuff" in qn for qn in dir_funcs)
    assert any("main" in qn for qn in dir_funcs)


class TestSingleFileRunScope:
    @staticmethod
    def _three_module_project(tmp_path: Path, name: str = "scoped") -> Path:
        repo = tmp_path / name
        repo.mkdir()
        (repo / "__init__.py").touch()
        (repo / "module_a.py").write_text(
            "class Alpha:\n    def greet(self):\n        return 1\n", encoding="utf-8"
        )
        (repo / "module_b.py").write_text("def func_b():\n    pass\n", encoding="utf-8")
        return repo

    @staticmethod
    def _nested_project(tmp_path: Path, name: str = "nested") -> Path:
        repo = tmp_path / name
        pkg = repo / "pkg"
        pkg.mkdir(parents=True)
        (repo / "__init__.py").touch()
        (repo / "root_module.py").write_text(
            "def at_the_root():\n    pass\n", encoding="utf-8"
        )
        (pkg / "__init__.py").touch()
        (pkg / "module_a.py").write_text(
            "class Alpha:\n    def greet(self):\n        return 1\n", encoding="utf-8"
        )
        (pkg / "module_b.py").write_text("def func_b():\n    pass\n", encoding="utf-8")
        return repo

    @staticmethod
    def _swept_module_keys(ingestor: MagicMock) -> set[str]:
        deleted = {
            call.args[1][cs.KEY_PATH]
            for call in ingestor.execute_write.call_args_list
            if call.args and call.args[0] == cs.CYPHER_DELETE_MODULE
        }
        readded = {
            call[0][1][cs.KEY_PATH]
            for call in ingestor.ensure_node_batch.call_args_list
            if call[0][0] == cs.NodeLabel.MODULE and cs.KEY_PATH in call[0][1]
        }
        return deleted - readded

    def test_single_file_run_preserves_siblings_cache_mtimes_and_edits(
        self, tmp_path: Path
    ) -> None:
        parsers, queries = load_parsers()

        # Full build -> single-file run: no swept siblings, cache & dir mtimes preserved.
        repo = self._three_module_project(tmp_path, "basic")
        GraphUpdater(_MockIngestor(), repo, parsers, queries).run()
        mtimes_path = state_file(repo, cs.DIR_MTIMES_FILENAME)
        mtimes_before = json.loads(mtimes_path.read_text(encoding="utf-8"))
        assert mtimes_before
        second = _MockIngestor()
        GraphUpdater(second, repo / "module_a.py", parsers, queries).run()
        assert self._swept_module_keys(second) == set()
        assert set(
            json.loads(
                state_file(repo, cs.HASH_CACHE_FILENAME).read_text(encoding="utf-8")
            )
        ) == {"__init__.py", "module_a.py", "module_b.py"}
        assert json.loads(mtimes_path.read_text(encoding="utf-8")) == mtimes_before

        # Sibling edited before single-file run is still indexed on the next project run.
        repo_edit = self._three_module_project(tmp_path, "scoped")
        GraphUpdater(_MockIngestor(), repo_edit, parsers, queries).run()
        (repo_edit / "module_b.py").write_text(
            "def renamed_b():\n    pass\n", encoding="utf-8"
        )
        GraphUpdater(_MockIngestor(), repo_edit / "module_a.py", parsers, queries).run()
        third = _MockIngestor()
        GraphUpdater(third, repo_edit, parsers, queries).run()
        assert "scoped.module_b.renamed_b" in get_node_names(third, "Function")

        # Lombok-stale siblings survive single-file run.
        repo_lom = self._three_module_project(tmp_path, "lom")
        GraphUpdater(_MockIngestor(), repo_lom, parsers, queries).run()
        state_file(repo_lom, cs.DELOMBOK_STATE_FILENAME).write_text(
            json.dumps({"identity": "stale", "keys": ["module_b.py"], "lombok": "x"}),
            encoding="utf-8",
        )
        u_lom = GraphUpdater(
            _MockIngestor(), repo_lom / "module_a.py", parsers, queries
        )
        u_lom.run()
        assert u_lom._delombok_stale_keys == {"module_b.py"}
        assert "module_b.py" in json.loads(
            state_file(repo_lom, cs.HASH_CACHE_FILENAME).read_text(encoding="utf-8")
        )

        # Sibling hashes survive regardless of force=False / force=True.
        for force in (False, True):
            r_force = self._three_module_project(tmp_path, f"force_{force}")
            GraphUpdater(_MockIngestor(), r_force, parsers, queries).run()
            GraphUpdater(
                _MockIngestor(), r_force / "module_a.py", parsers, queries
            ).run(force=force)
            cache = json.loads(
                state_file(r_force, cs.HASH_CACHE_FILENAME).read_text(encoding="utf-8")
            )
            assert {"module_a.py", "module_b.py"} <= set(cache), force

    def test_single_file_run_cacheless_and_target_delete_before_reingest(
        self, tmp_path: Path
    ) -> None:
        parsers, queries = load_parsers()
        graph_rows = [
            {cs.KEY_PATH: "module_a.py"},
            {cs.KEY_PATH: "module_b.py"},
            {cs.KEY_PATH: "__init__.py"},
        ]

        # Cacheless single-file run must not publish a one-entry cache.
        repo = self._three_module_project(tmp_path, "cacheless_pub")
        GraphUpdater(_MockIngestor(), repo, parsers, queries).run()
        state_file(repo, cs.HASH_CACHE_FILENAME).unlink()
        single = _MockIngestor()
        single.fetch_all.return_value = graph_rows
        GraphUpdater(single, repo / "module_a.py", parsers, queries).run()
        (repo / "module_b.py").write_text(
            "def module_b_function():\n    return 99\n", encoding="utf-8"
        )
        project = _MockIngestor()
        project.fetch_all.return_value = graph_rows
        GraphUpdater(project, repo, parsers, queries).run()
        deleted = {
            call.args[1][cs.KEY_PATH]
            for call in project.execute_write.call_args_list
            if call.args and call.args[0] == cs.CYPHER_DELETE_MODULE
        }
        assert "module_b.py" in deleted

        # Already-indexed target is deleted before reingest under cached, forced, and cacheless runs.
        for force, drop_cache in ((False, False), (True, False), (False, True)):
            r = self._three_module_project(tmp_path, f"del_{force}_{drop_cache}")
            GraphUpdater(_MockIngestor(), r, parsers, queries).run()
            cache_path = state_file(r, cs.HASH_CACHE_FILENAME)
            assert cache_path.is_file()
            if drop_cache:
                cache_path.unlink()
            second = _MockIngestor()
            second.fetch_all.return_value = graph_rows[:2]
            GraphUpdater(second, r / "module_a.py", parsers, queries).run(force=force)
            del_paths = {
                call.args[1][cs.KEY_PATH]
                for call in second.execute_write.call_args_list
                if call.args and call.args[0] == cs.CYPHER_DELETE_MODULE
            }
            assert "module_a.py" in del_paths, (force, drop_cache)

    def test_subdirectory_target_skips_path_prune_but_sweeps_edgeless_orphans(
        self, tmp_path: Path
    ) -> None:
        from codebase_rag.services.resource_cleanup import (
            CYPHER_DELETE_UNANCHORED_RESOURCES,
        )

        parsers, queries = load_parsers()
        repo = self._nested_project(tmp_path)
        GraphUpdater(_MockIngestor(), repo, parsers, queries).run()

        second = _MockIngestor()
        second.fetch_all.return_value = [
            {cs.KEY_PATH: "root_module.py", "qualified_name": "nested.root_module"},
            {cs.KEY_PATH: "pkg/module_a.py", "qualified_name": "nested.pkg.module_a"},
            {cs.KEY_PATH: "pkg/module_b.py", "qualified_name": "nested.pkg.module_b"},
            {
                cs.KEY_PATH: "pkg/deleted_module.py",
                "qualified_name": "nested.pkg.deleted_module",
            },
        ]
        single = GraphUpdater(
            ingestor=second,
            repo_path=repo / "pkg" / "module_a.py",
            parsers=parsers,
            queries=queries,
            project_name="nested",
        )
        assert single.repo_path == repo
        single.run()

        assert self._swept_module_keys(second) == set()
        issued = {
            call.args[0] for call in second.execute_write.call_args_list if call.args
        }
        assert cs.CYPHER_DELETE_ORPHAN_EXTERNAL_MODULES in issued
        assert CYPHER_DELETE_UNANCHORED_RESOURCES in issued
