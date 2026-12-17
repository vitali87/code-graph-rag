"""A sync must produce the same edges and qualified names as a full index (#3828)."""

from pathlib import Path

import pytest

from codebase_rag.capture import resolve_capture
from codebase_rag.tests import test_incremental_interface_skip as sync
from evals.cgr_graph import _StatefulIngestor

_ADDED = "\n\ndef added():\n    return 1\n"


@pytest.mark.parametrize("mode", ["sync", "watch", "reingest"])
def test_flows_from_reparsed_dependent_to_unchanged_callers(
    tmp_path: Path, mode: str
) -> None:
    root = tmp_path / sync.PROJECT
    files = {
        "pkg/__init__.py": "",
        "pkg/defaults.py": 'DEFAULT_DIR = "/tmp/app"\n',
        "pkg/config.py": (
            "import os\nfrom pkg.defaults import DEFAULT_DIR\n"
            "def cache_dir():\n"
            '    return os.getenv("APP_CACHE_DIR", DEFAULT_DIR)\n'
        ),
        "pkg/store.py": (
            "from pkg.config import cache_dir\n"
            "def save(data):\n"
            "    path = cache_dir()\n"
            '    with open(path, "w") as fh:\n'
            "        fh.write(data)\n"
            "def load():\n"
            "    with open(cache_dir()) as fh:\n"
            "        return fh.read()\n"
        ),
        "pkg/app.py": (
            "from pkg.store import load, save\n"
            "def main():\n"
            '    save("x")\n'
            "    return load()\n"
        ),
    }
    capture = resolve_capture(["+FLOWS_TO", "+READS_FROM", "+WRITES_TO"])
    sync._materialise(root, files)
    store = _StatefulIngestor()
    updater = sync._updater(store, root, capture)
    updater.run(force=True)
    sync._edit_after_cache(root, {"pkg/defaults.py": files["pkg/defaults.py"] + _ADDED})
    match mode:
        case "sync":
            sync._updater(store, root, capture).run()
        case "watch":
            updater.run()
        case "reingest":
            sync._updater(store, root, capture).reingest(["pkg/defaults.py"])
    actual = sync._snapshot(store)
    expected = sync._clean(root, capture)
    assert {
        edge[4]
        for edge in expected[1]
        if edge[2] == "FLOWS_TO" and edge[1].endswith(".cache_dir")
    } == {
        f"{sync.PROJECT}.pkg.store.load",
        f"{sync.PROJECT}.pkg.store.save",
    }
    assert actual == expected, sync._diff(actual, expected)


def test_reparsed_variant_keeps_its_own_outgoing_calls(tmp_path: Path) -> None:
    root = tmp_path / sync.PROJECT
    files = {
        "pkg/__init__.py": "",
        "pkg/core.py": "def helper(x):\n    return x\n",
        "pkg/emb.py": (
            "import os\nfrom pkg.core import helper\n"
            'if os.getenv("FAST"):\n'
            "    def embed(x):\n        return helper(x)\n"
            "else:\n"
            "    def embed(x):\n        return helper(x) + 1\n"
            "def embed_batch(xs):\n    return [embed(x) for x in xs]\n"
        ),
    }
    _, actual = sync._sync(root, files, {"pkg/core.py": files["pkg/core.py"] + _ADDED})
    expected = sync._clean(root)
    assert actual == expected, sync._diff(actual, expected)


def test_declaration_reclaims_module_when_implementation_is_deleted(
    tmp_path: Path,
) -> None:
    root = tmp_path / sync.PROJECT
    files = {
        "lib/actions.js": (
            "export function act(a) { return a; }\n"
            "export function run() { return act(1); }\n"
        ),
        "lib/actions.d.ts": (
            "export declare function act(a: number): number;\n"
            "export declare function run(): number;\n"
        ),
        "lib/main.js": (
            'import { run } from "./actions.js";\n'
            "export function start() { return run(); }\n"
        ),
    }
    sync._materialise(root, files)
    store = _StatefulIngestor()
    sync._updater(store, root).run(force=True)
    (root / "lib/actions.js").unlink()
    sync._updater(store, root).run()
    actual = sync._snapshot(store)
    expected = sync._clean(root)
    assert actual == expected, sync._diff(actual, expected)


def test_a_flow_removed_by_an_edit_is_not_restored(tmp_path: Path) -> None:
    root = tmp_path / sync.PROJECT
    capture = resolve_capture(["+FLOWS_TO", "+READS_FROM", "+WRITES_TO"])
    sync._materialise(
        root,
        {
            "config.py": 'import os\ndef path():\n    return os.getenv("PATH")\n',
            "use.py": (
                "from config import path\n"
                "def load():\n"
                "    with open(path()) as fh:\n"
                "        return fh.read()\n"
            ),
        },
    )
    store = _StatefulIngestor()
    sync._updater(store, root, capture).run(force=True)
    assert any(edge[2] == "FLOWS_TO" for edge in store.keyed_edges)
    # The shared resource still exists. Only the value handed to the caller changes.
    sync._edit_after_cache(
        root,
        {
            "config.py": 'import os\ndef path():\n    os.getenv("PATH")\n    return "fixed"\n'
        },
    )
    sync._updater(store, root, capture).run()
    actual = sync._snapshot(store)
    expected = sync._clean(root, capture)
    assert not any(edge[2] == "FLOWS_TO" for edge in store.keyed_edges)
    assert actual == expected, sync._diff(actual, expected)
