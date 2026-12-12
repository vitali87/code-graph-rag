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

jedi = pytest.importorskip("jedi")


@pytest.fixture(autouse=True)
def _isolated_jedi_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # pytest-xdist workers otherwise share jedi's on-disk pickle cache and
    # race it (EOFError: Ran out of input on CI); each test gets its own.
    monkeypatch.setattr(jedi.settings, "cache_directory", str(tmp_path / "jedi-cache"))


from codebase_rag.parsers.py_frontend import frontend as py_fe  # noqa: E402
from codebase_rag.parsers.py_frontend.frontend import (  # noqa: E402
    _byte_to_char_col,
    _CallSite,
    _char_to_byte_col,
    run_python_frontend,
)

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


_ALIASED_REEXPORT = {
    "pkg/__init__.py": "from .impl import real_fn as f\n",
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

    # 2) Aliased re-export is the JEDI vs HEURISTIC discriminator.
    jedi_calls = _calls_edges_for(
        tmp_path / "aliased_jedi", _ALIASED_REEXPORT, cs.PythonFrontend.JEDI
    )
    assert ("proj.caller.use", "proj.pkg.impl.real_fn") in jedi_calls
    heur_calls = _calls_edges_for(
        tmp_path / "aliased_heur", _ALIASED_REEXPORT, cs.PythonFrontend.HEURISTIC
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


def test_stdlib_call_is_proven_external(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A cold jedi cache makes the first stdlib inference slow; the budget is
    # not what this test measures, so give it room (loaded CI workers).
    monkeypatch.setattr(py_fe, "_FILE_BUDGET_SECONDS", 60.0)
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
