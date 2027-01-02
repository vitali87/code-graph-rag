"""A sync must produce the same edges and qualified names as a full index (#3828)."""

from pathlib import Path

import pytest

from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import ReingestAborted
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


def test_sync_aborts_before_delete_when_flow_peer_is_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
            "def load():\n"
            "    with open(cache_dir()) as fh:\n"
            "        return fh.read()\n"
        ),
    }
    capture = resolve_capture(["+FLOWS_TO", "+READS_FROM", "+WRITES_TO"])
    sync._materialise(root, files)
    store = _StatefulIngestor()
    sync._updater(store, root, capture).run(force=True)
    before = sync._snapshot(store)
    sync._edit_after_cache(root, {"pkg/defaults.py": files["pkg/defaults.py"] + _ADDED})

    from codebase_rag import graph_updater as gu

    blocked = (root / "pkg/store.py").resolve()
    real_read_bytes = gu.read_checkout_bytes

    def fail_peer(
        read_root: Path, path: Path | str, *args: object, **kwargs: object
    ) -> bytes:
        candidate = Path(path)
        full = candidate if candidate.is_absolute() else read_root / candidate
        if full.resolve() == blocked:
            raise OSError("transient read failure")
        return real_read_bytes(read_root, path, *args, **kwargs)  # type: ignore[arg-type]

    with monkeypatch.context() as ctx:
        ctx.setattr(gu, "read_checkout_bytes", fail_peer)
        updater = sync._updater(store, root, capture)
        with pytest.raises(OSError, match="flow peer"):
            updater.run()
    assert sync._snapshot(store) == before

    sync._updater(store, root, capture).run()
    actual = sync._snapshot(store)
    expected = sync._clean(root, capture)
    assert actual == expected, sync._diff(actual, expected)


def test_reingest_aborts_before_delete_when_intermediate_flow_peer_is_missing(
    tmp_path: Path,
) -> None:
    root = tmp_path / sync.PROJECT
    files = {
        "pkg/__init__.py": "",
        "pkg/a.py": 'import os\ndef path_a():\n    return os.getenv("A_PATH")\n',
        "pkg/c.py": 'import os\ndef path_c():\n    return os.getenv("C_PATH")\n',
        "pkg/b.py": (
            "from pkg.a import path_a\n"
            "from pkg.c import path_c\n"
            "def read_both():\n"
            "    with open(path_a()) as fa, open(path_c()) as fc:\n"
            "        return fa.read() + fc.read()\n"
        ),
    }
    capture = resolve_capture(["+FLOWS_TO", "+READS_FROM", "+WRITES_TO"])
    sync._materialise(root, files)
    store = _StatefulIngestor()
    sync._updater(store, root, capture).run(force=True)
    before = sync._snapshot(store)
    assert any(
        edge[2] == "FLOWS_TO" and edge[1].endswith(".path_c") for edge in before[1]
    )

    sync._edit_after_cache(root, {"pkg/a.py": files["pkg/a.py"] + _ADDED})
    peer_b = root / "pkg/b.py"
    peer_b.unlink()
    updater = sync._updater(store, root, capture)
    with pytest.raises(ReingestAborted, match="flow peer"):
        updater.reingest(["pkg/a.py"])
    assert not updater.reingest_mutated
    assert sync._snapshot(store) == before

    peer_b.write_text(files["pkg/b.py"], encoding="utf-8")
    sync._updater(store, root, capture).reingest(["pkg/a.py"])
    actual = sync._snapshot(store)
    expected = sync._clean(root, capture)
    assert actual == expected, sync._diff(actual, expected)


def test_sync_ignores_flow_peers_from_longer_registered_project_name(
    tmp_path: Path,
) -> None:
    from codebase_rag.graph_updater import GraphUpdater
    from codebase_rag.parser_loader import load_parsers

    svc_root = tmp_path / "svc"
    v2_root = tmp_path / "svc_v2"
    capture = resolve_capture(["+FLOWS_TO", "+READS_FROM", "+WRITES_TO"])
    sync._materialise(
        svc_root,
        {
            "a.py": 'import os\ndef read_env():\n    return os.getenv("A")\n',
        },
    )
    sync._materialise(
        v2_root,
        {
            "a.py": 'import os\ndef read_v2():\n    return os.getenv("V2")\n',
            "b.py": "from a import read_v2\ndef load():\n    return open(read_v2()).read()\n",
        },
    )
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        store,
        svc_root,
        parsers,
        queries,
        project_name="svc",
        capture=capture,
        skip_embeddings=True,
    ).run(force=True)
    GraphUpdater(
        store,
        v2_root,
        parsers,
        queries,
        project_name="svc.v2",
        capture=capture,
        skip_embeddings=True,
    ).run(force=True)

    sync._edit_after_cache(
        svc_root,
        {"a.py": 'import os\ndef read_env():\n    return os.getenv("A_NEW")\n'},
    )
    # b.py exists only in svc.v2, never in svc: editing svc/a.py must not
    # treat svc.v2's a.py -> b.py flow as a missing local peer of svc.
    GraphUpdater(
        store,
        svc_root,
        parsers,
        queries,
        project_name="svc",
        capture=capture,
        skip_embeddings=True,
    ).run()
    assert not (svc_root / "b.py").exists()
