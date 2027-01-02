# Jedi Python semantic frontend, stage 1 of issue #1183. The heuristics
# approximate re-export chains, decorated callables, and MRO dispatch; the
# frontend's compiler-grade facts resolve them exactly and prove externality
# for calls leaving the repo. Off (the default) everything stays byte-for-byte
# heuristic; ambiguity emits no fact, never a guess.
from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.frontends.protocol import SemanticFacts
from codebase_rag.tests.engine_modes import not_compared

jedi = pytest.importorskip("jedi")

from codebase_rag.parsers.py_frontend import frontend as py_fe  # noqa: E402
from codebase_rag.parsers.py_frontend.frontend import (  # noqa: E402
    _byte_to_char_col,
    _CallSite,
    _char_to_byte_col,
    _record_site,
    run_python_frontend,
)


@pytest.fixture(autouse=True)
def _isolated_jedi_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # pytest-xdist workers otherwise share jedi's on-disk pickle cache and
    # race it (EOFError: Ran out of input on CI); each test gets its own.
    # A fresh cache makes cold typeshed inference slow on loaded CI workers;
    # budget degradation has its own test that overrides this to -1.0.
    monkeypatch.setattr(jedi.settings, "cache_directory", str(tmp_path / "jedi-cache"))
    monkeypatch.setattr(py_fe, "_FILE_BUDGET_SECONDS", 60.0)


CALLS = cs.RelationshipType.CALLS.value


def _calls_edges_for(
    tmp_path: Path, files: dict[str, str], mode: cs.PythonFrontend
) -> set:
    parsers, queries = load_parsers()
    repo = tmp_path / "proj"
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    previous = settings.PYTHON_FRONTEND
    settings.PYTHON_FRONTEND = mode
    try:
        mock = MagicMock()
        GraphUpdater(
            ingestor=mock,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=ALL_ENABLED,
        ).run()
    finally:
        settings.PYTHON_FRONTEND = previous
    return {
        (c.args[0][2], c.args[2][2])
        for c in mock.ensure_relationship_batch.call_args_list
        if str(c.args[1]) == CALLS
    }


_DYNAMIC_ALIAS_REEXPORT = {
    "pkg/__init__.py": "from . import impl\nf = impl.real_fn\n",
    "pkg/impl.py": "def real_fn():\n    return 1\n",
    "caller.py": "from pkg import f\n\n\ndef use():\n    f()\n",
}


def test_jedi_resolves_reexports_decorators_and_repo_local_shadow(
    tmp_path: Path,
) -> None:
    # 1) Plain re-export chain resolves to the definition.
    calls = _calls_edges_for(
        tmp_path / "reexport",
        {
            "pkg/__init__.py": "from .impl import f\n",
            "pkg/impl.py": "def f():\n    return 1\n",
            "caller.py": "from pkg import f\n\n\ndef use():\n    f()\n",
        },
        cs.PythonFrontend.JEDI,
    )
    assert ("proj.caller.use", "proj.pkg.impl.f") in calls

    # 2) Assignment-bound alias is the JEDI vs HEURISTIC discriminator.
    jedi_calls = _calls_edges_for(
        tmp_path / "aliased_jedi", _DYNAMIC_ALIAS_REEXPORT, cs.PythonFrontend.JEDI
    )
    assert ("proj.caller.use", "proj.pkg.impl.real_fn") in jedi_calls
    heur_calls = _calls_edges_for(
        tmp_path / "aliased_heur",
        _DYNAMIC_ALIAS_REEXPORT,
        cs.PythonFrontend.HEURISTIC,
    )
    assert ("proj.caller.use", "proj.pkg.impl.real_fn") not in heur_calls

    # 3) Decorated callable (`@functools.wraps`) still resolves.
    deco_calls = _calls_edges_for(
        tmp_path / "decorated",
        {
            "deco.py": (
                "import functools\n\n\ndef wrap(fn):\n"
                "    @functools.wraps(fn)\n    def inner(*a, **k):\n"
                "        return fn(*a, **k)\n\n    return inner\n\n\n"
                "@wrap\ndef work():\n    return 1\n"
            ),
            "caller.py": "from deco import work\n\n\ndef use():\n    work()\n",
        },
        cs.PythonFrontend.JEDI,
    )
    assert ("proj.caller.use", "proj.deco.work") in deco_calls

    # 4) Repo-local `os.py` shadows stdlib (script-dir precedence).
    shadow_calls = _calls_edges_for(
        tmp_path / "local_shadow",
        {
            "os.py": "def getenv(key):\n    return key\n",
            "caller.py": 'import os\n\n\ndef use():\n    os.getenv("X")\n',
        },
        cs.PythonFrontend.JEDI,
    )
    assert ("proj.caller.use", "proj.os.getenv") in shadow_calls


def test_src_package_beats_installed_click(tmp_path: Path) -> None:
    files = {
        "src/click/__init__.py": "from .utils import echo\n",
        "src/click/utils.py": "def echo(message): return message\n",
        "tests/test_echo.py": 'import click\n\ndef test_echo():\n    click.echo("hi")\n',
    }
    calls = _calls_edges_for(tmp_path, files, cs.PythonFrontend.JEDI)
    assert ("proj.tests.test_echo.test_echo", "proj.src.click.utils.echo") in calls
    repo = tmp_path / "proj"
    # Only the edited caller may be submitted on a later incremental run.
    facts = run_python_frontend(repo, [repo / "tests/test_echo.py"])
    assert (
        facts.resolved_call_sites[("tests/test_echo.py", 4, 10, "echo")].target_file
        == "src/click/utils.py"
    )


@pytest.mark.parametrize(
    "config",
    [
        '[tool.setuptools.packages.find]\nwhere = ["python"]',
        '[tool.setuptools.package-dir]\n"" = "python"',
        '[tool.poetry]\npackages = [{ include = "click", from = "python" }]',
        '[tool.hatch.build.targets.wheel]\npackages = ["python/click.py"]',
    ],
)
def test_declared_source_root_beats_installed_module(
    tmp_path: Path, config: str
) -> None:
    (tmp_path / "pyproject.toml").write_text(config, encoding="utf-8")
    (tmp_path / "python").mkdir()
    (tmp_path / "python/click.py").write_text(
        "def echo(s): return s\n", encoding="utf-8"
    )
    caller = tmp_path / "test_local.py"
    caller.write_text('import click\nclick.echo("hi")\n', encoding="utf-8")
    facts = run_python_frontend(tmp_path, [caller])
    assert (
        facts.resolved_call_sites[("test_local.py", 2, 6, "echo")].target_file
        == "python/click.py"
    )


def test_an_installed_copy_cannot_disprove_a_remapped_import(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.setuptools.package-dir]\nclick = "impl"\n', encoding="utf-8"
    )
    (tmp_path / "impl").mkdir()
    (tmp_path / "impl/__init__.py").write_text(
        "def echo(s): return s\n", encoding="utf-8"
    )
    caller = tmp_path / "caller.py"
    caller.write_text(
        'import click, os\nclick.echo("hi")\nos.getenv("X")\n', encoding="utf-8"
    )
    facts = run_python_frontend(tmp_path, [caller])
    assert ("caller.py", 2, 6, "echo") not in facts.external_sites
    assert ("caller.py", 3, 3, "getenv") in facts.external_sites


def test_only_python_sources_can_shadow_an_installed_name(tmp_path: Path) -> None:
    (tmp_path / "click").mkdir()
    (tmp_path / "click/manual.md").write_text("Docs", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_bytes(b"\xff")
    caller = tmp_path / "caller.py"
    caller.write_text('import click\nclick.echo("hi")\n', encoding="utf-8")
    facts = run_python_frontend(tmp_path, [caller])
    assert ("caller.py", 2, 6, "echo") in facts.external_sites


def test_src_package_does_not_shadow_installed_module(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src/click.py").write_text("def echo(s): return s\n", encoding="utf-8")
    caller = tmp_path / "caller.py"
    caller.write_text(
        'import click\nimport src.click\nclick.echo("hi")\nsrc.click.echo("hi")\n',
        encoding="utf-8",
    )
    facts = run_python_frontend(tmp_path, [caller])
    assert ("caller.py", 3, 6, "echo") in facts.external_sites
    assert ("caller.py", 3, 6, "echo") not in facts.resolved_call_sites
    assert (
        facts.resolved_call_sites[("caller.py", 4, 10, "echo")].target_file
        == "src/click.py"
    )


def test_nested_src_inside_package_does_not_shadow_installed_module(
    tmp_path: Path,
) -> None:
    (tmp_path / "pkg/src").mkdir(parents=True)
    (tmp_path / "pkg/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg/src/click.py").write_text(
        "def echo(s): return s\n", encoding="utf-8"
    )
    caller = tmp_path / "caller.py"
    caller.write_text('import click\nclick.echo("hi")\n', encoding="utf-8")
    facts = run_python_frontend(tmp_path, [caller])
    assert ("caller.py", 2, 6, "echo") in facts.external_sites
    assert ("caller.py", 2, 6, "echo") not in facts.resolved_call_sites


def test_nested_package_under_package_ancestor_does_not_become_root(
    tmp_path: Path,
) -> None:
    # Codex P2, PR #4102: `pkg/__init__.py` + `pkg/src/json/__init__.py` must
    # not promote `pkg/src` into an implicit search root that shadows stdlib `json`.
    (tmp_path / "pkg/src/json").mkdir(parents=True)
    (tmp_path / "pkg/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg/src/json/__init__.py").write_text(
        "def loads(s): return s\n", encoding="utf-8"
    )
    caller = tmp_path / "caller.py"
    caller.write_text('import json\njson.loads("{}")\n', encoding="utf-8")
    facts = run_python_frontend(tmp_path, [caller])
    assert ("caller.py", 2, 5, "loads") in facts.external_sites
    assert ("caller.py", 2, 5, "loads") not in facts.resolved_call_sites


def test_namespace_fragment_preserves_external_stdlib_fact(tmp_path: Path) -> None:
    # Codex P2, PR #4102: `json/example.py` without `json/__init__.py` is a
    # namespace fragment that cannot shadow stdlib `json`, so Jedi's external
    # fact for `json.loads` must be preserved.
    (tmp_path / "json").mkdir()
    (tmp_path / "json/example.py").write_text(
        "def loads(s): return s\n", encoding="utf-8"
    )
    caller = tmp_path / "caller.py"
    caller.write_text('import json\njson.loads("{}")\n', encoding="utf-8")
    facts = run_python_frontend(tmp_path, [caller])
    assert ("caller.py", 2, 5, "loads") in facts.external_sites
    assert ("caller.py", 2, 5, "loads") not in facts.resolved_call_sites


def test_stdlib_call_is_proven_external(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "caller.py").write_text(
        'import os\n\n\ndef use():\n    os.getenv("X")\n', encoding="utf-8"
    )
    facts = run_python_frontend(repo, [repo / "caller.py"])
    assert ("caller.py", 5, 7, "getenv") in facts.external_sites
    assert not facts.resolved_call_sites


def test_budget_exhaustion_degrades_to_heuristics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(py_fe, "_FILE_BUDGET_SECONDS", -1.0)
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "a.py").write_text("import os\n\n\ndef f():\n    os.getenv('X')\n")
    facts = run_python_frontend(repo, [repo / "a.py"])
    assert not facts.resolved_call_sites
    assert not facts.external_sites


def test_unicode_call_site_and_column_conversions() -> None:
    source = 'x = "café"; obj.método(1)\nfrom m import fn\nfn()\n'
    collector = _CallSite()
    collector.visit(ast.parse(source))
    sites = {(name, line, col) for name, line, col in collector.sites}
    method_col = len('x = "café"; obj.'.encode())
    assert ("método", 1, method_col) in sites
    assert ("fn", 3, 0) in sites

    # Pin byte<->char column conversions both round-trip AND to absolute offsets.
    line = 'x = "café" + f("a")'
    assert line.index("é") == 8
    for char_col in range(len(line)):
        byte_col = _char_to_byte_col(line, char_col)
        assert _byte_to_char_col(line, byte_col) == char_col
    assert _char_to_byte_col(line, 8) == 8
    assert _char_to_byte_col(line, 9) == 10
    assert _char_to_byte_col(line, 12) == 13
    assert _char_to_byte_col(line, 15) == 16
    assert _byte_to_char_col(line, 10) == 9
    assert _byte_to_char_col(line, 13) == 12
    assert _byte_to_char_col(line, 16) == 15


def test_record_site_degrades_on_parso_cache_keyerror() -> None:
    script = MagicMock()
    script.infer.side_effect = KeyError("evicted")
    facts = SemanticFacts()
    _record_site(
        script, ["x = obj.method()\n"], "a.py", ("method", 1, 8), Path("/repo"), facts
    )
    assert not facts.resolved_call_sites
    assert not facts.external_sites


def test_parso_cache_eviction_does_not_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parso import cache

    monkeypatch.setattr(cache, "_CACHED_SIZE_TRIGGER", 5)
    monkeypatch.setattr(py_fe, "_FILE_BUDGET_SECONDS", 60.0)
    repo = tmp_path / "proj" / "pkg"
    repo.mkdir(parents=True)
    source = (
        "import asyncio\n\n\nasync def f():\n    return None\n\n\n"
        "def g():\n    return asyncio.iscoroutinefunction(f)\n"
    )
    files = []
    for index in range(8):
        path = repo / f"m{index}.py"
        path.write_text(source, encoding="utf-8")
        files.append(path)
    assert run_python_frontend(repo.parent, files) is not None


def test_python_frontend_failure_leaves_heuristics_in_charge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag.parsers.frontends.registry import FRONTENDS

    def crash(*_args, **_kwargs):
        raise RuntimeError("parser cache")

    monkeypatch.setattr(settings, "PYTHON_FRONTEND", cs.PythonFrontend.JEDI)
    monkeypatch.setattr(FRONTENDS[cs.SupportedLanguage.PYTHON], "run", crash)
    sites: dict = {}
    externals: set = set()
    updater = MagicMock()
    updater.repo_path = tmp_path
    updater._parsed_files = [(tmp_path / "a.py", cs.SupportedLanguage.PYTHON)]
    updater.factory.definition_processor.python_call_sites = sites
    updater.factory.definition_processor.python_external_sites = externals
    GraphUpdater._run_python_frontend(updater)
    assert sites == {}
    assert externals == set()


def test_jedi_attribute_error_only_loses_the_failing_site(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    caller = tmp_path / "caller.py"
    caller.write_text("import impl\nimpl.first()\nimpl.broken()\nimpl.last()\n")
    (tmp_path / "impl.py").write_text(
        "def first(): pass\ndef broken(): pass\ndef last(): pass\n"
    )
    infer = jedi.Script.infer

    def fail_one_site(
        script: jedi.Script, line: int, column: int
    ) -> list[jedi.api.classes.Name]:
        if line == 3:
            raise AttributeError(
                "'_PseudoTreeNameClass' object has no attribute 'list_type_vars'"
            )
        return infer(script, line, column)

    monkeypatch.setattr(jedi.Script, "infer", fail_one_site)
    facts = run_python_frontend(tmp_path, [caller])
    assert set(facts.resolved_call_sites) == {
        ("caller.py", 2, 5, "first"),
        ("caller.py", 4, 5, "last"),
    }
    assert not facts.external_sites


def test_excluded_declared_source_root_preserves_external_verdict(
    tmp_path: Path,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.setuptools.packages.find]\nwhere = ["vendor_py"]\n',
        encoding="utf-8",
    )
    (tmp_path / "vendor_py").mkdir()
    (tmp_path / "vendor_py/click.py").write_text(
        "def echo(s): return s\n", encoding="utf-8"
    )
    caller = tmp_path / "caller.py"
    caller.write_text('import click\nclick.echo("hi")\n', encoding="utf-8")

    facts = run_python_frontend(
        tmp_path, [caller], exclude_paths=frozenset({"vendor_py"})
    )
    assert ("caller.py", 2, 6, "echo") in facts.external_sites
    assert ("caller.py", 2, 6, "echo") not in facts.resolved_call_sites


def test_excluded_package_dir_remap_preserves_external_verdict(
    tmp_path: Path,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.setuptools.package-dir]\nclick = "excluded_impl"\n',
        encoding="utf-8",
    )
    (tmp_path / "excluded_impl").mkdir()
    (tmp_path / "excluded_impl/__init__.py").write_text(
        "def echo(s): return s\n", encoding="utf-8"
    )
    caller = tmp_path / "caller.py"
    caller.write_text('import click\nclick.echo("hi")\n', encoding="utf-8")

    facts = run_python_frontend(
        tmp_path, [caller], exclude_paths=frozenset({"excluded_impl"})
    )
    assert ("caller.py", 2, 6, "echo") in facts.external_sites
    assert ("caller.py", 2, 6, "echo") not in facts.resolved_call_sites


@not_compared()
def test_updater_passes_exclude_paths_to_python_frontend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag.parsers.frontends.registry import FRONTENDS

    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "pyproject.toml").write_text(
        '[tool.setuptools.packages.find]\nwhere = ["vendor_py"]\n',
        encoding="utf-8",
    )
    (repo / "vendor_py").mkdir()
    (repo / "vendor_py/click.py").write_text(
        "def echo(s): return s\n", encoding="utf-8"
    )
    (repo / "other.py").write_text("def echo(s): return s\n", encoding="utf-8")
    (repo / "caller.py").write_text(
        'import click\nclick.echo("hi")\n', encoding="utf-8"
    )
    monkeypatch.setattr(settings, "PYTHON_FRONTEND", cs.PythonFrontend.JEDI)
    frontend = FRONTENDS[cs.SupportedLanguage.PYTHON]
    seen_excludes: list[frozenset[str] | None] = []
    real_run = frontend.run

    def spy_run(*args, **kwargs):
        seen_excludes.append(kwargs.get("exclude_paths"))
        return real_run(*args, **kwargs)

    monkeypatch.setattr(frontend, "run", spy_run)
    parsers, queries = load_parsers()
    ingestor = MagicMock()
    updater = GraphUpdater(
        ingestor=ingestor,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        exclude_paths=frozenset({"vendor_py"}),
    )
    updater.run(force=True)
    assert seen_excludes == [frozenset({"vendor_py"})]
    assert (
        "caller.py",
        2,
        6,
        "echo",
    ) in updater.factory.definition_processor.python_external_sites
    calls = {
        (c.args[0][2], c.args[2][2])
        for c in ingestor.ensure_relationship_batch.call_args_list
        if c.args[1] == cs.RelationshipType.CALLS
    }
    assert ("proj.caller", "proj.other.echo") not in calls


def test_source_free_or_file_excluded_package_dir_remap_preserves_external_verdict(
    tmp_path: Path,
) -> None:
    docs_repo = tmp_path / "docs_only"
    docs_repo.mkdir()
    (docs_repo / "pyproject.toml").write_text(
        '[tool.setuptools.package-dir]\nclick = "impl"\n', encoding="utf-8"
    )
    (docs_repo / "impl").mkdir()
    (docs_repo / "impl/README.md").write_text("Docs\n", encoding="utf-8")
    docs_caller = docs_repo / "caller.py"
    docs_caller.write_text('import click\nclick.echo("hi")\n', encoding="utf-8")
    docs_facts = run_python_frontend(docs_repo, [docs_caller])
    assert ("caller.py", 2, 6, "echo") in docs_facts.external_sites

    filtered_repo = tmp_path / "filtered_files"
    filtered_repo.mkdir()
    (filtered_repo / "pyproject.toml").write_text(
        '[tool.setuptools.package-dir]\nclick = "impl"\n', encoding="utf-8"
    )
    (filtered_repo / "impl").mkdir()
    (filtered_repo / "impl/__init__.py").write_text(
        "def echo(s): return s\n", encoding="utf-8"
    )
    filtered_caller = filtered_repo / "caller.py"
    filtered_caller.write_text('import click\nclick.echo("hi")\n', encoding="utf-8")
    filtered_facts = run_python_frontend(
        filtered_repo, [filtered_caller], exclude_paths=frozenset({"impl/__init__.py"})
    )
    assert ("caller.py", 2, 6, "echo") in filtered_facts.external_sites


def test_symlinked_pyproject_manifest_is_ignored_for_jedi_roots(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "excluded").mkdir()
    target_manifest = repo / "excluded/pyproject.toml"
    target_manifest.write_text(
        '[tool.setuptools.packages.find]\nwhere = ["vendor_py"]\n',
        encoding="utf-8",
    )
    try:
        (repo / "pyproject.toml").symlink_to(target_manifest)
    except OSError:
        pytest.skip("symlinks unavailable")
    (repo / "vendor_py").mkdir()
    (repo / "vendor_py/click.py").write_text(
        "def echo(s): return s\n", encoding="utf-8"
    )
    caller = repo / "caller.py"
    caller.write_text('import click\nclick.echo("hi")\n', encoding="utf-8")

    facts = run_python_frontend(repo, [caller], exclude_paths=frozenset({"excluded"}))
    assert ("caller.py", 2, 6, "echo") in facts.external_sites
