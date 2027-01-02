"""`--engine-mode`: the suite on the Python engine, the Rust engine, or both.

docs/reports/PHASE1_SEAMS.md, section 2. The plugin's tests run a session of
their own in a child process, with the plugin loaded as `addopts` loads it, so
neither this session's mode nor its autouse wrappers around `GraphUpdater.run`
reach the session under test. The last test checks the suite's pass-failure
gate in this session.
"""

from __future__ import annotations

import fnmatch
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.tests import engine_modes
from codebase_rag.tests.conftest import create_and_run_updater

PLUGIN = ("-p", "codebase_rag.tests.engine_modes", "-p", "no:cacheprovider")

# What a test reads of its engine selection: the setting, the variable, and
# what a `cgr` it starts says about the selection it read.
SELECTION_PROBE = """
import os
import subprocess
import sys

import pytest

from codebase_rag.config import settings

CLI = "from codebase_rag.cli import app; app()"


def report(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "m.py").write_text("def f():\\n    return 1\\n", encoding="utf-8")
    child = subprocess.run(
        [sys.executable, "-c", CLI, "index", "--repo-path", str(repo),
         "-o", str(tmp_path / "index")],
        # Uncoloured: loguru colours its default sink on CI runners
        # (GITHUB_ACTIONS), and the lines are compared as text.
        env={
            **os.environ, "LOGURU_LEVEL": "DEBUG", "LOGURU_COLORIZE": "0",
            "PYTHONUTF8": "1",
        },
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=300,
    )
    assert child.returncode == 0, child.stderr
    said = [
        line.split(" - ", 1)[1]
        for line in child.stderr.splitlines()
        if "Index engine" in line or "CGR_INDEX_ENGINE" in line
    ]
    name = os.environ["PYTEST_CURRENT_TEST"].split("::")[-1].split(" ")[0]
    print(f"\\nPROBE {name} SETTING={settings.INDEX_ENGINE}")
    print(f"PROBE {name} VARIABLE={os.environ.get('CGR_INDEX_ENGINE')}")
    print(f"PROBE {name} CHILD={said}")


def test_mode(tmp_path):
    report(tmp_path)


@pytest.mark.index_engine("go=rust")
def test_marked(tmp_path):
    report(tmp_path)


@pytest.fixture
def own_selection(monkeypatch):
    monkeypatch.setattr(settings, "INDEX_ENGINE", "python")
    monkeypatch.setenv("CGR_INDEX_ENGINE", "python")


def test_own(own_selection, tmp_path):
    report(tmp_path)
"""

# The child's line for `rust` asked through the default, for the languages
# this build runs on Python alone: every one but Go, JavaScript, TypeScript,
# TSX and Python. Go asked by name runs on Rust and is no line.
CHILD_RUST_DEFAULT = (
    "Index engine: this build cannot index rust, scala, java, c, cpp, "
    "php, lua, c_sharp, dart, sql, julia, lean, systemverilog on Rust, so they "
    "index on Python"
)

# Indexes a small Java repository into an embedded graph, as a test of the suite
# does, and counts the scratch indexes `both` makes. No language is indexed on
# both engines between two ports, so Java, which Python indexes, stands for one
# under way: `_compared` runs these sessions with a preview of it.
INDEXING = """
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.engine_modes import not_compared

JAVA = (
    "class Main {\\n"
    "  static int helper() { return 1; }\\n"
    "  static int main() { return helper(); }\\n"
    "}\\n"
)


@pytest.fixture
def replicas(monkeypatch):
    made = []
    original = GraphUpdater.replica

    def counted(self, ingestor, **kwargs):
        made.append(kwargs.get("index_engine"))
        return original(self, ingestor, **kwargs)

    monkeypatch.setattr(GraphUpdater, "replica", counted)
    return made


def java_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "Main.java").write_text(JAVA, encoding="utf-8")
    return repo


def index(target, tmp_path):
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=MagicMock(), repo_path=target, parsers=parsers, queries=queries,
        skip_embeddings=True, state_dir=tmp_path / "state",
    )
    updater.run()
    return updater
"""

COMPARISONS = """
GO = "package main\\n\\nfunc helper() int { return 1 }\\n\\nfunc main() { helper() }\\n"


def test_kept_on_python(replicas, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "INDEX_ENGINE", "python")
    updater = index(java_repo(tmp_path), tmp_path)
    assert updater.rust_languages == cs.RUST_ONLY_LANGUAGES
    assert replicas == []


def test_go_and_js_on_rust_alone(replicas, tmp_path):
    # Python no longer indexes these, so there is nothing to compare them with.
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "main.go").write_text(GO, encoding="utf-8")
    (repo / "main.js").write_text("export function run() {}\\n", encoding="utf-8")
    index(repo, tmp_path)
    assert replicas == []


def test_java_on_rust(replicas, tmp_path):
    updater = index(java_repo(tmp_path), tmp_path)
    assert updater.rust_languages == cs.RUST_ONLY_LANGUAGES | {
        cs.SupportedLanguage.JAVA, cs.SupportedLanguage.PYTHON
    }
    # Once with every language on Python, once with the test's own selection.
    assert [selection is None for selection in replicas] == [False, True]


def test_no_file_on_rust(replicas, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "m.lua").write_text("function f() return 1 end\\n", encoding="utf-8")
    index(repo, tmp_path)
    assert replicas == []


def test_each_state_once(replicas, tmp_path):
    repo = java_repo(tmp_path)
    updater = index(repo, tmp_path)
    updater.run()
    assert len(replicas) == 2
    (repo / "Extra.java").write_text("class Extra {}\\n", encoding="utf-8")
    updater.run()
    assert len(replicas) == 4


def test_left_out(replicas, tmp_path):
    repo = java_repo(tmp_path)
    updater = index(repo, tmp_path)
    (repo / "Extra.java").write_text("class Extra {}\\n", encoding="utf-8")
    with not_compared():
        updater.run()
    assert len(replicas) == 2
    # The two graphs have not had the edit yet, so the next run gives it them.
    updater.run()
    assert len(replicas) == 4


def test_single_file(replicas, tmp_path):
    repo = java_repo(tmp_path)
    index(repo / "Main.java", tmp_path)
    assert replicas == []
"""

NEVER_COMPARED = """
def test_java_on_rust(replicas, tmp_path):
    index(java_repo(tmp_path), tmp_path)
    assert replicas == []
"""

# One edge dropped and one property changed on the Rust side's graph.
PLANTED = """
from codebase_rag.tests import engine_modes


@pytest.fixture
def planted(monkeypatch):
    original = engine_modes.scratch_index

    def plant(updater, engine, scratch, apply):
        export = original(updater, engine, scratch, apply)
        if engine == cs.IndexEngine.RUST:
            export["relationships"] = [
                rel for rel in export["relationships"] if rel["type"] != "CALLS"
            ]
            for node in export["nodes"]:
                if "File" in node["labels"]:
                    node["properties"]["extension"] = ".jar"
        return export

    monkeypatch.setattr(engine_modes, "scratch_index", plant)


def test_planted(planted, tmp_path):
    index(java_repo(tmp_path), tmp_path)
"""

# A pass that raises on a Lua file, whose calls both engines leave to it:
# each scratch run swallows it as the test's own run does.
SWALLOWED = """
from codebase_rag.parsers.call_processor import CallProcessor


@pytest.fixture
def broken_calls(monkeypatch):
    original = CallProcessor._ingest_function_calls

    def boom(self, node, caller, kind, module, language, *args, **kwargs):
        if language == cs.SupportedLanguage.LUA:
            raise RuntimeError("pass exploded")
        original(self, node, caller, kind, module, language, *args, **kwargs)

    monkeypatch.setattr(CallProcessor, "_ingest_function_calls", boom)


def mixed_repo(tmp_path):
    repo = java_repo(tmp_path)
    (repo / "tool.lua").write_text("function run() print() end\\n", encoding="utf-8")
    return repo


def test_swallowed(broken_calls, tmp_path):
    index(mixed_repo(tmp_path), tmp_path)
"""

# A Rust side that does not finish.
RAISING = """
from codebase_rag.tests import engine_modes


@pytest.fixture
def rust_raises(monkeypatch):
    original = engine_modes.scratch_index

    def raise_on_rust(updater, engine, scratch, apply):
        if engine == cs.IndexEngine.RUST:
            raise RuntimeError("the Rust side stopped")
        return original(updater, engine, scratch, apply)

    monkeypatch.setattr(engine_modes, "scratch_index", raise_on_rust)


def test_raising(rust_raises, tmp_path):
    index(java_repo(tmp_path), tmp_path)
"""

# A test that syncs after an edit, and one that re-ingests: the comparison
# follows each on its two scratch graphs. The Rust side's graph is planted
# with a difference only once its scratch graph held an index before.
FOLLOWED = """
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests import engine_modes

EXTRA = "class Extra { static int extra() { return Main.helper(); } }\\n"


@pytest.fixture
def planted_on_sync(monkeypatch):
    original = engine_modes.scratch_index

    def plant(updater, engine, scratch, apply):
        followed = (scratch / engine_modes.SCRATCH_GRAPH).exists()
        export = original(updater, engine, scratch, apply)
        if followed and engine == cs.IndexEngine.RUST:
            export["relationships"] = [
                rel for rel in export["relationships"] if rel["type"] != "CALLS"
            ]
        return export

    monkeypatch.setattr(engine_modes, "scratch_index", plant)


def test_synced(replicas, planted_on_sync, tmp_path):
    repo = java_repo(tmp_path)
    updater = index(repo, tmp_path)
    (repo / "Extra.java").write_text(EXTRA, encoding="utf-8")
    updater.run()
    # The same files again leave nothing to do.
    updater.run()
    assert len(replicas) == 4


def test_reingested(replicas, planted_on_sync, tmp_path):
    repo = java_repo(tmp_path)
    parsers, queries = load_parsers()
    with MemgraphIngestor(
        host="unused", port=0, dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as ingestor:
        ingestor.ensure_constraints()
        updater = GraphUpdater(
            ingestor=ingestor, repo_path=repo, parsers=parsers, queries=queries,
            skip_embeddings=True, state_dir=tmp_path / "state",
        )
        updater.run()
        (repo / "Extra.java").write_text(EXTRA, encoding="utf-8")
        updater.reingest([repo / "Extra.java"])
    assert len(replicas) == 4
"""

# What the comparison's runs leave out of a test's measures: a test that
# stands in for the hand-off writers sees no call to them, while the
# comparison still writes and compares its files; and a run with no grammar
# for its language on Rust is not compared at all.
UNDISTURBED = """
from codebase_rag import graph_updater as gu
from codebase_rag.tests import engine_modes

WRITERS = ("clear_handoffs", "write_file_plan", "write_project_index")


@pytest.fixture
def handed_off(monkeypatch):
    written = []
    original = engine_modes.scratch_index

    def listed(updater, engine, scratch, apply):
        export = original(updater, engine, scratch, apply)
        handoffs = scratch / engine_modes.SCRATCH_HANDOFF
        written.append(sorted(path.name for path in handoffs.iterdir()))
        return export

    monkeypatch.setattr(engine_modes, "scratch_index", listed)
    return written


def test_writers_stood_in_for(handed_off, monkeypatch, tmp_path):
    writers = {name: MagicMock() for name in WRITERS}
    for name, writer in writers.items():
        monkeypatch.setattr(gu, name, writer)
    index(java_repo(tmp_path), tmp_path)
    assert handed_off == [["files.txt", "index.txt"]] * 2
    for name, writer in writers.items():
        assert not writer.called, name


def test_no_grammar(replicas, tmp_path):
    parsers, queries = load_parsers()
    python = cs.SupportedLanguage.PYTHON
    updater = GraphUpdater(
        ingestor=MagicMock(), repo_path=java_repo(tmp_path),
        parsers={python: parsers[python]}, queries={python: queries[python]},
        skip_embeddings=True, state_dir=tmp_path / "state",
    )
    updater.run()
    assert cs.SupportedLanguage.JAVA in updater.rust_languages
    assert replicas == []
"""

# Differences planted in the Rust side's hand-off files, as its run left
# them in its scratch hand-off directory: a definition missing from the
# project index (and the CALLS edge it would get), two files of the plan in
# another order, and a plan in another format version.
PLANTED_HANDOFFS = """
from codebase_rag.tests import engine_modes


def plant(edit):
    @pytest.fixture
    def planted(monkeypatch):
        original = engine_modes.scratch_index

        def edited(updater, engine, scratch, apply):
            export = original(updater, engine, scratch, apply)
            if engine == cs.IndexEngine.RUST:
                edit(scratch / engine_modes.SCRATCH_HANDOFF, export)
            return export

        monkeypatch.setattr(engine_modes, "scratch_index", edited)

    return planted


def drop_helper(handoffs, export):
    index = handoffs / "index.txt"
    lines = index.read_bytes().split(b"\\n")
    kept = [line for line in lines if not line.startswith(b"definition\\trepo.Main.Main.helper()\\t")]
    index.write_bytes(b"\\n".join(kept))
    export["relationships"] = [
        rel for rel in export["relationships"] if rel["type"] != "CALLS"
    ]


def swap_files(handoffs, export):
    plan = handoffs / "files.txt"
    header, first, second, *rest = plan.read_bytes().split(b"\\n")
    plan.write_bytes(b"\\n".join([header, second, first, *rest]))


def newer_version(handoffs, export):
    plan = handoffs / "files.txt"
    plan.write_bytes(plan.read_bytes().replace(b" files.txt 1\\n", b" files.txt 2\\n", 1))


index_planted = plant(drop_helper)
order_planted = plant(swap_files)
version_planted = plant(newer_version)


def two_java_files(tmp_path):
    repo = java_repo(tmp_path)
    (repo / "Zeta.java").write_text("class Zeta {}\\n", encoding="utf-8")
    return repo


def test_index(index_planted, tmp_path):
    index(java_repo(tmp_path), tmp_path)


def test_order(order_planted, tmp_path):
    index(two_java_files(tmp_path), tmp_path)


def test_version(version_planted, tmp_path):
    index(java_repo(tmp_path), tmp_path)
"""

# What a run sees of its selection in a session-scoped fixture, a
# module-scoped one, and the test itself, with and without the marker.
SCOPED_PROBE = """
import os
from unittest.mock import MagicMock

import pytest

from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers


def selection(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "m.py").write_text("def f():\\n    return 1\\n", encoding="utf-8")
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=MagicMock(), repo_path=repo, parsers=parsers, queries=queries,
        skip_embeddings=True, state_dir=tmp_path / "state",
    )
    updater.run()
    return (
        f"setting={settings.INDEX_ENGINE} "
        f"variable={os.environ.get('CGR_INDEX_ENGINE')} "
        f"updater={updater.index_engine.default}"
    )


@pytest.fixture(scope="session")
def session_selection(tmp_path_factory):
    return selection(tmp_path_factory.mktemp("session"))


@pytest.fixture(scope="module")
def module_selection(tmp_path_factory):
    return selection(tmp_path_factory.mktemp("module"))


def test_fixtures(session_selection, module_selection, tmp_path):
    print(f"\\nPROBE session {session_selection}")
    print(f"PROBE module {module_selection}")
    print(f"PROBE test {selection(tmp_path)}")


@pytest.mark.index_engine("python")
def test_marked(session_selection, module_selection, tmp_path):
    print(f"\\nPROBE marked-test {selection(tmp_path)}")
"""

# Java on Rust inside a broader-scoped fixture, with the scratch indexes
# counted and, for `planted`, one edge dropped and one property changed on the
# Rust side. Two tests use `planted`; one uses neither fixture.
SCOPED_COMPARISON = """
from codebase_rag.tests import engine_modes


def plant(original):
    def planted(updater, engine, scratch, apply):
        export = original(updater, engine, scratch, apply)
        if engine == cs.IndexEngine.RUST:
            export["relationships"] = [
                rel for rel in export["relationships"] if rel["type"] != "CALLS"
            ]
            for node in export["nodes"]:
                if "File" in node["labels"]:
                    node["properties"]["extension"] = ".jar"
        return export

    return planted


def index_java_on_rust(tmp_path, plant_difference):
    made = []
    with pytest.MonkeyPatch.context() as mp:
        original = GraphUpdater.replica

        def counted(self, ingestor, **kwargs):
            made.append(kwargs.get("index_engine"))
            return original(self, ingestor, **kwargs)

        mp.setattr(GraphUpdater, "replica", counted)
        if plant_difference:
            mp.setattr(engine_modes, "scratch_index", plant(engine_modes.scratch_index))
        index(java_repo(tmp_path), tmp_path)
    return made


@pytest.fixture(scope="{scope}")
def equal(tmp_path_factory):
    return index_java_on_rust(tmp_path_factory.mktemp("equal"), False)


@pytest.fixture(scope="{scope}")
def planted(tmp_path_factory):
    return index_java_on_rust(tmp_path_factory.mktemp("planted"), True)


def test_equal(equal):
    # Compared, once with every language on Python and once on the test's
    # own selection, and found the same.
    assert len(equal) == 2


def test_planted_first(planted):
    assert len(planted) == 2


def test_planted_second(planted):
    assert len(planted) == 2


def test_unrelated():
    pass
"""

PLANTED_EDGE = '- E\tCALLS\tMethod\t"repo.Main.Main.main()"\tMethod\t"repo.Main.Main.helper()"\t{*}'
PLANTED_NODE = (
    '- N\tFile\t"<root>/Main.java"\t{"extension":".java","name":"Main.java","path":"Main.java"}',
    '+ N\tFile\t"<root>/Main.java"\t{"extension":".jar","name":"Main.java","path":"Main.java"}',
)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # This session's own mode sets CGR_INDEX_ENGINE; the session under test
    # starts from none, as CI's does. Go and TypeScript stay on tree-sitter,
    # so no index runs their type checkers.
    for name in (
        engine_modes.INDEX_ENGINE_ENV,
        engine_modes.PARITY_DIFF_DIR_ENV,
        "LOGURU_LEVEL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CGR_HOME", str(tmp_path / "cgr-home"))
    monkeypatch.setenv("GO_FRONTEND", cs.GoFrontend.TREESITTER.value)
    monkeypatch.setenv("TS_FRONTEND", cs.TsFrontend.TREESITTER.value)


@pytest.fixture
def grammars() -> None:
    from codebase_rag.parser_loader import load_parsers

    parsers, _queries = load_parsers()
    for language in (cs.SupportedLanguage.GO, cs.SupportedLanguage.JAVA):
        if language not in parsers:
            pytest.skip(f"{language} parser not available")


def _run(pytester: pytest.Pytester, *args: str) -> pytest.RunResult:
    return pytester.runpytest_subprocess(*PLUGIN, *args)


def _compared(pytester: pytest.Pytester, *args: str) -> pytest.RunResult:
    """A session in which Java is indexed on both engines."""
    return _run(pytester, "--engine-preview", "java", *args)


def _printed(result: pytest.RunResult, test: str) -> list[str]:
    """What the session's `test` printed of its selection, in order."""
    prefix = f"PROBE {test} "
    return [
        line.removeprefix(prefix) for line in result.outlines if line.startswith(prefix)
    ]


def _report(result: pytest.RunResult, after: int = 0) -> list[str]:
    """The lines of the first engine report in the session's output, or the
    first after its line `after`."""
    lines = result.outlines
    start = next(
        i
        for i, line in enumerate(lines)
        if i >= after and line.startswith("Python and Rust engines differ on ")
    )
    end = start + 1
    while end < len(lines) and lines[end].startswith("  "):
        end += 1
    return lines[start:end]


def _reports(result: pytest.RunResult) -> dict[str, list[str]]:
    """Each engine report in the session's output, by the test that failed
    at teardown with it."""
    marker = "ERROR at teardown of "
    return {
        line.strip("_ ").removeprefix(marker): _report(result, i)
        for i, line in enumerate(result.outlines)
        if marker in line
    }


@pytest.mark.parametrize("mode", ["python", "rust", "both"])
def test_the_header_names_the_mode(
    pytester: pytest.Pytester, clean_env: None, mode: str
) -> None:
    pytester.makepyfile("def test_nothing():\n    pass\n")

    result = _run(pytester, "--engine-mode", mode)

    result.assert_outcomes(passed=1)
    assert f"engine mode: {mode}" in result.outlines


def test_the_mode_is_python_unless_asked(
    pytester: pytest.Pytester, clean_env: None
) -> None:
    pytester.makepyfile("def test_nothing():\n    pass\n")

    result = _run(pytester)

    result.assert_outcomes(passed=1)
    assert "engine mode: python" in result.outlines


def test_an_unknown_mode_is_refused(pytester: pytest.Pytester, clean_env: None) -> None:
    pytester.makepyfile("def test_nothing():\n    pass\n")

    result = _run(pytester, "--engine-mode", "fortran")

    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "invalid choice: 'fortran'" in result.stderr.str()


def test_python_mode_leaves_the_selection_alone(
    pytester: pytest.Pytester, clean_env: None
) -> None:
    pytester.makepyfile(SELECTION_PROBE)

    result = _run(pytester, "-s", "--engine-mode", "python", "-k", "test_mode")

    result.assert_outcomes(passed=1)
    assert _printed(result, "test_mode") == [
        "SETTING=auto",
        "VARIABLE=None",
        "CHILD=[]",
    ]


@pytest.mark.parametrize("mode", ["rust", "both"])
def test_rust_and_both_put_the_test_and_its_cgr_on_rust(
    pytester: pytest.Pytester, clean_env: None, mode: str
) -> None:
    pytester.makepyfile(SELECTION_PROBE)

    result = _run(pytester, "-s", "--engine-mode", mode)

    result.assert_outcomes(passed=3)
    assert _printed(result, "test_mode") == [
        "SETTING=rust",
        "VARIABLE=rust",
        f"CHILD={[CHILD_RUST_DEFAULT]}",
    ]
    # The marker and a test's own fixture each win over the mode.
    assert _printed(result, "test_marked") == [
        "SETTING=go=rust",
        "VARIABLE=go=rust",
        "CHILD=[]",
    ]
    assert _printed(result, "test_own") == [
        "SETTING=python",
        "VARIABLE=python",
        "CHILD=[]",
    ]


def test_the_marker_applies_in_python_mode_too(
    pytester: pytest.Pytester, clean_env: None
) -> None:
    pytester.makepyfile(SELECTION_PROBE)

    result = _run(pytester, "-s", "-k", "test_marked")

    result.assert_outcomes(passed=1)
    assert _printed(result, "test_marked") == [
        "SETTING=go=rust",
        "VARIABLE=go=rust",
        "CHILD=[]",
    ]


def test_an_invalid_marker_value_fails_its_test(
    pytester: pytest.Pytester, clean_env: None
) -> None:
    pytester.makepyfile(
        "import pytest\n\n\n"
        '@pytest.mark.index_engine("go=fortran")\n'
        "def test_marked():\n    pass\n"
    )

    result = _run(pytester, "--engine-mode", "rust")

    result.assert_outcomes(errors=1)
    assert any(
        "'fortran' is not an engine; use one of auto, python, rust." in line
        for line in result.outlines
    ), result.outlines


def test_both_compares_only_what_has_moved(
    pytester: pytest.Pytester, clean_env: None, grammars: None
) -> None:
    # Nothing asked for, Go and JavaScript, which Rust alone indexes, Java on
    # Rust and equal to itself, a repository with no file on Rust, one state compared
    # once and an edited one again, a run left out and the next one compared,
    # and a single-file target: each of these passes with no report.
    pytester.makepyfile(INDEXING + COMPARISONS)

    result = _compared(pytester, "--engine-mode", "both")

    result.assert_outcomes(passed=7)
    assert not any("engines differ" in line for line in result.outlines)


@pytest.mark.parametrize("mode", ["python", "rust"])
def test_python_and_rust_modes_never_compare(
    pytester: pytest.Pytester, clean_env: None, grammars: None, mode: str
) -> None:
    pytester.makepyfile(INDEXING + NEVER_COMPARED)

    result = _compared(pytester, "--engine-mode", mode)

    result.assert_outcomes(passed=1)


def test_a_planted_difference_is_reported_as_exactly_its_lines(
    pytester: pytest.Pytester,
    clean_env: None,
    grammars: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diff_dir = pytester.path / "parity"
    monkeypatch.setenv(engine_modes.PARITY_DIFF_DIR_ENV, str(diff_dir))
    pytester.makepyfile(INDEXING + PLANTED)

    result = _compared(pytester, "--engine-mode", "both")

    # The test's own run passed; the comparison fails it at teardown.
    result.assert_outcomes(passed=1, errors=1)
    report = _report(result)
    heading, files, index, graph, *diff = report
    assert fnmatch.fnmatch(
        heading, "Python and Rust engines differ on *repo (java on Rust)"
    )
    # The hand-offs, in pipeline order before the graph, agree.
    assert [files, index] == ["  files: same", "  index: same"]
    assert graph == (
        "  graph: 2 lines only on Python, 1 only on Rust  <- first difference"
    )
    assert len(diff) == 3, report
    assert fnmatch.fnmatch(diff[0], f"    {PLANTED_EDGE}"), diff
    assert diff[1:] == [f"    {line}" for line in PLANTED_NODE]

    # Both sides' hand-off files, the graph among them, and each whole
    # difference, under the test's id.
    test_dir = (
        diff_dir
        / "test_a_planted_difference_is_reported_as_exactly_its_lines.py__test_planted"
        / "1"
    )
    written = sorted(
        p.relative_to(test_dir).as_posix() for p in diff_dir.rglob("*") if p.is_file()
    )
    assert written == [
        "files.diff",
        "graph.diff",
        "index.diff",
        "python/files.txt",
        "python/graph.txt",
        "python/index.txt",
        "rust/files.txt",
        "rust/graph.txt",
        "rust/index.txt",
    ]
    differences = (test_dir / "graph.diff").read_text(encoding="utf-8").splitlines()
    assert len(differences) == 3
    assert fnmatch.fnmatch(differences[0], PLANTED_EDGE)
    assert differences[1:] == list(PLANTED_NODE)
    for artefact, version in (("files", 1), ("index", 4)):
        assert (test_dir / f"{artefact}.diff").read_bytes() == b""
        python = (test_dir / "python" / f"{artefact}.txt").read_bytes()
        assert python.startswith(f"# cgr handoff {artefact}.txt {version}\n".encode())
        assert (test_dir / "rust" / f"{artefact}.txt").read_bytes() == python


def test_both_reports_the_hand_offs_before_the_graph_marking_the_first_difference(
    pytester: pytest.Pytester, clean_env: None, grammars: None
) -> None:
    pytester.makepyfile(INDEXING + PLANTED_HANDOFFS)

    result = _compared(pytester, "--engine-mode", "both")

    result.assert_outcomes(passed=3, errors=3)
    reports = _reports(result)
    assert sorted(reports) == ["test_index", "test_order", "test_version"]
    # A definition the Rust side's index lacks: the first stage at which the
    # engines part is the index, and the graph differs after it.
    assert reports["test_index"][1:] == [
        "  files: same",
        "  index: 1 lines only on Python, 0 only on Rust  <- first difference",
        '    - definition\trepo.Main.Main.helper()\t{"label":"Method"}',
        "  graph: 1 lines only on Python, 0 only on Rust",
        reports["test_index"][-1],
    ]
    assert fnmatch.fnmatch(reports["test_index"][-1], f"    {PLANTED_EDGE}")
    # The same files in another order: the plan is compared in order.
    order = reports["test_order"][1:]
    assert order[0] == (
        "  files: 1 lines only on Python, 1 only on Rust  <- first difference"
    )
    assert fnmatch.fnmatch(order[1], '    + file\tZeta.java\t{"language":"java",*}')
    assert fnmatch.fnmatch(order[2], '    - file\tZeta.java\t{"language":"java",*}')
    assert order[3:] == ["  index: same", "  graph: same"]
    # Another format version: its lines are not compared, its header names it.
    assert reports["test_version"][1:] == [
        "  files: 1 lines only on Python, 1 only on Rust  <- first difference",
        "    - # cgr handoff files.txt 1",
        "    + # cgr handoff files.txt 2",
        "  index: same",
        "  graph: same",
    ]


def test_a_failure_a_scratch_run_swallows_is_reported(
    pytester: pytest.Pytester, clean_env: None, grammars: None
) -> None:
    pytester.makepyfile(INDEXING + SWALLOWED)

    result = _compared(pytester, "--engine-mode", "both")

    result.assert_outcomes(passed=1, errors=1)
    report = _report(result)
    # Each run swallows the pass's failure for the function and its file.
    swallowed = [
        "    Failed to process calls in repo.tool.run (tool.lua)*",
        "    Failed to process calls in *tool.lua: pass exploded",
    ]
    expected = [
        "  files: same",
        "  index: same",
        "  graph: same",
        "  Python run swallowed 2 pass failures:",
        *swallowed,
        "  Rust run swallowed 2 pass failures:",
        *swallowed,
    ]
    assert len(report) == 1 + len(expected), report
    assert all(map(fnmatch.fnmatch, report[1:], expected)), report


def test_a_failure_the_test_judges_is_no_difference(
    pytester: pytest.Pytester, clean_env: None, grammars: None
) -> None:
    # The gate stands in for conftest's, which a nested run does not load.
    gate = """

@pytest.fixture
def _fail_on_swallowed_pass_errors():
    return []


def test_swallowed_alike(
    broken_calls, tmp_path, _fail_on_swallowed_pass_errors
):
    index(mixed_repo(tmp_path), tmp_path)


def test_swallowed_on_one_side(
    broken_calls, tmp_path, monkeypatch, _fail_on_swallowed_pass_errors
):
    from codebase_rag.tests import engine_modes

    original = engine_modes._side
    monkeypatch.setattr(
        engine_modes,
        "_side",
        lambda updater, engine, *rest: original(updater, engine, *rest)._replace(
            failures=[f"only on {engine}"]
        ),
    )
    index(mixed_repo(tmp_path), tmp_path)
"""
    pytester.makepyfile(INDEXING + SWALLOWED + gate)

    result = _compared(
        pytester, "--engine-mode", "both", "-k", "swallowed_alike or one_side"
    )

    result.assert_outcomes(passed=2, errors=1, deselected=1)
    report = _report(result)
    assert report[4:] == [
        "  Python run swallowed 1 pass failure:",
        "    only on python",
        "  Rust run swallowed 1 pass failure:",
        "    only on rust",
    ]


def test_a_scratch_run_that_raises_is_reported_not_compared(
    pytester: pytest.Pytester, clean_env: None, grammars: None
) -> None:
    pytester.makepyfile(INDEXING + RAISING)

    result = _compared(pytester, "--engine-mode", "both")

    # The test's own run returned; the scratch run's error is the report's.
    result.assert_outcomes(passed=1, errors=1)
    report = _report(result)
    assert report[1:6] == [
        "  files: not compared",
        "  index: not compared",
        "  graph: not compared",
        "  Rust run raised:",
        "    Traceback (most recent call last):",
    ]
    assert report[-1] == "    RuntimeError: the Rust side stopped"


def test_both_follows_a_sync_and_a_reingest_on_its_scratch_graphs(
    pytester: pytest.Pytester,
    clean_env: None,
    grammars: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diff_dir = pytester.path / "parity"
    monkeypatch.setenv(engine_modes.PARITY_DIFF_DIR_ENV, str(diff_dir))
    pytester.makepyfile(INDEXING + FOLLOWED)

    result = _compared(pytester, "--engine-mode", "both")

    # Each first index is the same on both sides; the planted difference
    # shows on the run after it alone.
    result.assert_outcomes(passed=2, errors=2)
    reports = _reports(result)
    synced, reingested = reports["test_synced"], reports["test_reingested"]
    assert fnmatch.fnmatch(
        synced[0],
        "Python and Rust engines differ on *repo (java on Rust) after a sync",
    )
    # A sync's plan is compared, its project index is not: Python's then
    # holds what it read back from the graph, the engine's a fresh index's.
    assert synced[1:4] == [
        "  files: same",
        "  index: not compared",
        "  graph: 2 lines only on Python, 0 only on Rust  <- first difference",
    ]
    assert fnmatch.fnmatch(
        reingested[0],
        "Python and Rust engines differ on *repo (java on Rust) after a re-ingest",
    )
    assert reingested[1:4] == [
        "  files: not compared",
        "  index: not compared",
        "  graph: 2 lines only on Python, 0 only on Rust  <- first difference",
    ]
    # The sync was applied to the graphs the first run left: its plan
    # re-parses the new file alone.
    plan = (
        diff_dir
        / "test_both_follows_a_sync_and_a_reingest_on_its_scratch_graphs.py__test_synced"
        / "2"
        / "python"
        / "files.txt"
    ).read_text(encoding="utf-8")
    assert [line for line in plan.splitlines() if line.startswith("reparse")] == [
        'reparse\tExtra.java\t{"reason":"new"}',
    ]


def test_the_comparison_leaves_hand_off_stand_ins_and_grammarless_runs_alone(
    pytester: pytest.Pytester, clean_env: None, grammars: None
) -> None:
    pytester.makepyfile(INDEXING + UNDISTURBED)

    result = _compared(pytester, "--engine-mode", "both")

    result.assert_outcomes(passed=2)


@pytest.mark.parametrize("mode", ["rust", "both"])
def test_broader_scoped_fixtures_index_on_the_mode_and_the_marker_wins_in_its_test(
    pytester: pytest.Pytester, clean_env: None, mode: str
) -> None:
    # A session- or module-scoped fixture is set up before any function-scoped
    # one, so the mode is applied for the whole session, not per test.
    pytester.makepyfile(SCOPED_PROBE)

    result = _run(pytester, "-s", "--engine-mode", mode)

    result.assert_outcomes(passed=2)
    on_rust = ["setting=rust variable=rust updater=rust"]
    assert _printed(result, "session") == on_rust
    assert _printed(result, "module") == on_rust
    assert _printed(result, "test") == on_rust
    assert _printed(result, "marked-test") == [
        "setting=python variable=python updater=python"
    ]


def test_python_mode_leaves_broader_scoped_fixtures_alone(
    pytester: pytest.Pytester, clean_env: None
) -> None:
    pytester.makepyfile(SCOPED_PROBE)

    result = _run(pytester, "-s")

    result.assert_outcomes(passed=2)
    default = ["setting=auto variable=None updater=auto"]
    assert _printed(result, "session") == default
    assert _printed(result, "module") == default
    assert _printed(result, "test") == default
    assert _printed(result, "marked-test") == [
        "setting=python variable=python updater=python"
    ]


@pytest.mark.parametrize("scope", ["module", "session"])
def test_both_compares_a_broader_scoped_fixtures_run_and_reports_on_its_tests(
    pytester: pytest.Pytester, clean_env: None, grammars: None, scope: str
) -> None:
    pytester.makepyfile(INDEXING + SCOPED_COMPARISON.replace("{scope}", scope))

    result = _compared(pytester, "--engine-mode", "both")

    # Each test that uses the fixture fails at teardown with the report; the
    # tests that do not pass.
    result.assert_outcomes(passed=4, errors=2)
    teardowns = [
        line.strip("_ ") for line in result.outlines if "ERROR at teardown" in line
    ]
    assert teardowns == [
        "ERROR at teardown of test_planted_first",
        "ERROR at teardown of test_planted_second",
    ]
    lines = result.outlines
    found_in = f"In the {scope}-scoped fixture 'planted', which this test uses:"
    starts = [i for i, line in enumerate(lines) if line == found_in]
    assert len(starts) == 2, lines
    assert all(
        lines[i + 1].startswith("Python and Rust engines differ on ") for i in starts
    )
    report = _report(result)
    heading, files, index, graph, *diff = report
    assert fnmatch.fnmatch(
        heading, "Python and Rust engines differ on *repo (java on Rust)"
    )
    assert [files, index] == ["  files: same", "  index: same"]
    assert graph == (
        "  graph: 2 lines only on Python, 1 only on Rust  <- first difference"
    )
    assert len(diff) == 3, report
    assert fnmatch.fnmatch(diff[0], f"    {PLANTED_EDGE}"), diff
    assert diff[1:] == [f"    {line}" for line in PLANTED_NODE]


MODULES = """
from codebase_rag import engine_frame


@pytest.fixture
def planted_modules(monkeypatch):
    original = engine_frame.frame_module_plan

    def plant(*args):
        return tuple(
            (f"{qn}.renamed", path, language) for qn, path, language in original(*args)
        )

    monkeypatch.setattr(engine_frame, "frame_module_plan", plant)


def module_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.lua").write_text("X = 1\\n", encoding="utf-8")
    return repo


def test_probe():
    check = type(engine_frame.CHECK).__name__
    print(f"\\nPROBE test_probe ENABLED={engine_frame.ENABLED} CHECK={check}")


def test_modules_clean(tmp_path):
    index(module_repo(tmp_path), tmp_path)


def test_modules_planted(planted_modules, tmp_path):
    updater = index(module_repo(tmp_path), tmp_path)
    modules = sorted(updater.factory.definition_processor.module_qn_to_file_path)
    print(f"\\nPROBE test_modules_planted {modules}")
"""


@pytest.mark.parametrize("mode", ["both", "rust"])
def test_every_fresh_index_checks_the_frame_s_module_names_failing_on_a_difference(
    pytester: pytest.Pytester, clean_env: None, mode: str
) -> None:
    pytester.makepyfile(INDEXING + MODULES)

    result = _run(pytester, "-s", "--engine-mode", mode)

    # The planted run's own test passed, and fails at teardown. Its run puts
    # Go on Rust, so pass 2 names its modules by the frame's plan: `rust`,
    # with the frame on, keeps the plan's names where the two differ, and
    # `both` goes on with Python's (engine_frame.CHECK).
    result.assert_outcomes(passed=3, errors=1)
    assert _printed(result, "test_probe") == [
        f"ENABLED={mode == 'rust'} CHECK=FramePlanCheck"
    ]
    assert any(
        "ERROR at teardown of test_modules_planted" in line for line in result.outlines
    )
    assert _printed(result, "test_modules_planted") == [
        "['repo.a.renamed']" if mode == "rust" else "['repo.a']"
    ]
    start = next(
        i
        for i, line in enumerate(result.outlines)
        if line.startswith("The frame's module names differ from Python's on ")
    )
    heading, removed, added = result.outlines[start : start + 3]
    assert heading.endswith(": 1 lines only in Python's, 1 only in the frame's")
    assert fnmatch.fnmatch(
        removed, '    - module\t*.a\t{"language":"lua","path":"a.lua"}'
    )
    assert fnmatch.fnmatch(
        added, '    + module\t*.a.renamed\t{"language":"lua","path":"a.lua"}'
    )


def test_python_mode_leaves_the_frame_alone(
    pytester: pytest.Pytester, clean_env: None
) -> None:
    pytester.makepyfile(INDEXING + MODULES)

    result = _run(pytester, "-s", "--engine-mode", "python")

    # As users run it: on, with no check, so a planted difference in the
    # remaining shadow-compared hook (module names) warns once and keeps
    # Python's module map instead of failing.
    result.assert_outcomes(passed=3)
    assert _printed(result, "test_probe") == ["ENABLED=True CHECK=NoneType"]
    warned = [
        line
        for line in [*result.outlines, *result.errlines]
        if "The Rust engine's module names" in line
    ]
    assert len(warned) == 1
    assert any("test_modules_planted0" in line for line in warned)


@pytest.mark.index_engine("python=python")
def test_the_pass_failure_gate_leaves_scratch_runs_to_the_comparison(
    temp_repo: Path,
    mock_ingestor: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    _fail_on_swallowed_pass_errors: list[str],
) -> None:
    # A scratch run happens inside the test's own `run`, while the gate
    # listens; what it logs is the comparison's to report, not the gate's.
    # Logged from a stage only `run` calls, once: the suite's grammar probe
    # calls others, such as `_register_generated_sources`, before the run
    # whenever a grammar is missing, as on a base install.
    (temp_repo / "m.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    original = GraphUpdater._process_files
    scratch: list[str] = []

    def log_both(self: GraphUpdater, force: bool = False) -> None:
        logger.error("Failed to process calls in the test's own run")
        with engine_modes.swallowed_failures(cs.IndexEngine.RUST) as failures:
            logger.error("Failed to process calls in a scratch run")
        scratch.extend(failures)
        original(self, force)

    monkeypatch.setattr(GraphUpdater, "_process_files", log_both)

    create_and_run_updater(temp_repo, mock_ingestor)

    assert _fail_on_swallowed_pass_errors == [
        "Failed to process calls in the test's own run"
    ]
    assert scratch == ["Failed to process calls in a scratch run"]
    _fail_on_swallowed_pass_errors.clear()
