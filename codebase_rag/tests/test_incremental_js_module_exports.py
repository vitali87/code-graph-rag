"""A sync that re-parses only an importer resolves its calls through an
unchanged module's exports as a fresh index does.

`module.exports = function f() {}` makes the whole module one function, and
`const f = require("./m"); f()` calls it. Pass 2 records that export when it
parses the exporter. A sync or a re-ingest that re-parsed only the importer
read the unchanged exporter's imports back, but not its export, so the call
bound by its name alone (`heuristic`) or, where the local name matches no
name the module defines, not at all, while a fresh index binds it `exact`.
The ES-module default export and the named CommonJS exports are checked
beside it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.canonical_graph import canonical, difference
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.conftest import force_mtime_after_cache
from codebase_rag.tests.test_handoff import _embedded_graph

_PROJECT = "demo"
_IMPORTER = "a.js"
_DIRECT_ANONYMOUS = "module.exports = function () {\n  return 1;\n};\n"
_REQUIRE_MAKE = 'const make = require("./m");\nmake();\n'

# Each case: the exporting files the edit leaves alone, and the importer it
# edits.
CASES: dict[str, tuple[dict[str, str], str]] = {
    "direct_named": (
        {"m.js": "module.exports = function f() {\n  return 1;\n};\n"},
        'const f = require("./m");\nf();\n',
    ),
    # The local name matches nothing the module defines: only the recorded
    # export leads the call there.
    "direct_renamed": (
        {"m.js": "module.exports = function f() {\n  return 1;\n};\n"},
        _REQUIRE_MAKE,
    ),
    "direct_anonymous": ({"m.js": _DIRECT_ANONYMOUS}, _REQUIRE_MAKE),
    "direct_arrow": ({"m.js": "module.exports = () => 1;\n"}, _REQUIRE_MAKE),
    # `./lib` names the directory, whose module is `lib/index.js`.
    "direct_directory_index": (
        {"lib/index.js": _DIRECT_ANONYMOUS},
        'const make = require("./lib");\nmake();\n',
    ),
    "esm_default": (
        {"m.js": "export default function g() {\n  return 1;\n}\n"},
        'import make from "./m";\nmake();\n',
    ),
    "exports_property": (
        {
            "m.js": "exports.x = function () {\n  return 1;\n};\n"
            "module.exports.y = function () {\n  return 2;\n};\n"
        },
        'const m = require("./m");\nm.x();\nm.y();\n',
    ),
}


def _write(repo: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding=cs.ENCODING_UTF8)


def _updater(
    repo: Path, ingestor: MemgraphIngestor, state_dir: Path | None
) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=ingestor,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        state_dir=state_dir,
    )


def _lines(ingestor: MemgraphIngestor, repo: Path) -> list[str]:
    export = json.loads(json.dumps(ingestor.export_graph_to_dict()))
    return canonical(export, repo)


def _fresh_index(repo: Path, scratch: Path) -> list[str]:
    with _embedded_graph(scratch / "fresh.sqlite") as ingestor:
        _updater(repo, ingestor, scratch / "fresh-state").run(force=True)
        return _lines(ingestor, repo)


@pytest.mark.parametrize("reingest", [False, True], ids=["sync", "reingest"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_editing_the_importer_leaves_the_graph_a_fresh_index_writes(
    case: str, reingest: bool, tmp_path: Path
) -> None:
    if cs.SupportedLanguage.JS not in load_parsers()[0]:
        pytest.skip("javascript parser not available")
    exporters, importer = CASES[case]
    repo = tmp_path / "repo"
    _write(repo, {**exporters, _IMPORTER: importer})
    with _embedded_graph(tmp_path / "graph.sqlite") as ingestor:
        # The checkout's own state directory, which the stamp reads.
        _updater(repo, ingestor, None).run(force=True)
        _write(repo, {_IMPORTER: importer + "// edited\n"})
        force_mtime_after_cache(repo, repo / _IMPORTER)
        # A new updater, as each `cgr` sync and each MCP re-ingest builds:
        # it holds only what it parses and reads back from the graph.
        updater = _updater(repo, ingestor, None)
        if reingest:
            updater.reingest([_IMPORTER])
        else:
            updater.run()
        synced = _lines(ingestor, repo)

    differs = difference(_fresh_index(repo, tmp_path), synced)
    assert not differs, "- a fresh index, + the sync:\n" + "\n".join(differs)
