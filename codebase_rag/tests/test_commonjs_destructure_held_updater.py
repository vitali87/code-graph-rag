"""A held updater's sync keeps the CommonJS destructuring fallback's edges.

`readConfig` and `readCache` each destructure `load` from a module of their
own. `parse_imports` keeps one binding per name, the later `./cache`, so the
fallback (`_ingest_missing_import_patterns`) queues the IMPORTS edge to
`./config` itself, and remembers the pair so that a file destructuring two
names from one module queues it once. The memory outlived the parse. The
watcher and the MCP server hold one updater across syncs, so when a sync
re-parsed the file the pair was still remembered, nothing was queued, and the
edge the sync had deleted with the file's old rows never came back. A new
updater's sync, like a fresh index, keeps it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.test_incremental_interface_skip import (
    PROJECT,
    Snapshot,
    _clean,
    _diff,
    _edit_after_cache,
    _materialise,
    _snapshot,
    _updater,
)
from evals.cgr_graph import _StatefulIngestor

MAIN = (
    "function readConfig() {\n"
    "  const { load } = require('./config');\n"
    "  return load();\n"
    "}\n\n"
    "function readCache() {\n"
    "  const { load } = require('./cache');\n"
    "  return load();\n"
    "}\n\n"
    "module.exports = { readConfig, readCache };\n"
)
CONFIG = "function load() {\n  return 1;\n}\n\nmodule.exports = { load };\n"
CACHE = "function load() {\n  return 2;\n}\n\nmodule.exports = { load };\n"
FILES = {"main.js": MAIN, "config.js": CONFIG, "cache.js": CACHE}

# The importer edited, and its provider edited, which re-parses the importer
# as one of its callers.
EDITS = {
    "importer": {"main.js": "// edited\n" + MAIN},
    "provider": {
        "config.js": CONFIG
        + "\nfunction extra() {\n  return 3;\n}\n\nmodule.exports.extra = extra;\n"
    },
}

FALLBACK_EDGE = (
    cs.NodeLabel.MODULE.value,
    f"{PROJECT}.main",
    cs.RelationshipType.IMPORTS.value,
    cs.NodeLabel.MODULE.value,
    f"{PROJECT}.config",
)


def _has_fallback_edge(snapshot: Snapshot) -> bool:
    return any(edge[:5] == FALLBACK_EDGE for edge in snapshot[1])


@pytest.mark.parametrize("edited", sorted(EDITS))
@pytest.mark.parametrize("sync", ["run", "reingest"])
def test_a_held_updaters_sync_keeps_the_fallbacks_import_edge(
    tmp_path: Path, edited: str, sync: str
) -> None:
    root = tmp_path / PROJECT
    _materialise(root, FILES)
    store = _StatefulIngestor()
    updater = _updater(store, root)
    updater.run(force=True)
    assert _has_fallback_edge(_snapshot(store))

    edits = EDITS[edited]
    _edit_after_cache(root, edits)
    if sync == "run":
        updater.run()
    else:
        updater.reingest([root / rel for rel in edits])

    synced = _snapshot(store)
    assert _has_fallback_edge(synced)
    assert not (difference := _diff(synced, _clean(root))), difference
