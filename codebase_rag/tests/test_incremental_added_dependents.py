# An incremental run re-parses the dependents of a CHANGED file through the
# edges that point into it, so a file ADDED by the run has no dependents at
# all: the unchanged files that referenced its definitions while it was
# missing keep the resolution they had then (a phantom external parent, a
# dropped import, no CALLS edge), and the graph differs from a clean index of
# the same tree until those files happen to change (issue #1568, the
# addition half of #1567).
from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Collection
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.engine_modes import not_compared
from codebase_rag.tests.test_incremental_deleted_dependents import (
    CPP,
    JAVA,
    PYTHON,
    Snapshot,
    _index,
    _materialise,
    _snapshot,
)
from codebase_rag.types_defs import PropertyParams
from evals.cgr_graph import _StatefulIngestor

GO: dict[str, str] = {
    "go.mod": "module example.com/app\n\ngo 1.22\n",
    "base.go": "package app\n\ntype Base struct{}\n\nfunc (b Base) Run() int { return 1 }\n",
    "derived.go": "package app\n\nfunc Make() int {\n\tb := Base{}\n\treturn b.Run()\n}\n",
}
# No import: Lean needs one, but the only declaration of a name in a file
# nothing imports is still the edge a clean index records, as a heuristic.
LEAN: dict[str, str] = {
    "Main.lean": "def run := Util.helper 1\n",
    "Lib.lean": "def Util.helper (n : Nat) := n\n",
}
TYPESCRIPT: dict[str, str] = {
    "base.ts": "export class Base {\n  run(): number { return 1 }\n}\n",
    "derived.ts": (
        "import { Base } from './base'\n\nexport class Derived extends Base {\n"
        "  run(): number { return 2 }\n}\n"
    ),
}


def _add_after_cache(root: Path, rel: str, text: str) -> None:
    # The incremental pass trusts directory mtimes that are not newer than
    # the hash cache's; place the addition past the cache.
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    for touched in (path, path.parent):
        os.utime(touched, (cache_mtime + 1, cache_mtime + 1))


@pytest.mark.parametrize(
    ("language", "fixture", "added", "dependent_qn"),
    [
        (cs.SupportedLanguage.JAVA, JAVA, "src/Base.java", "proj.src.Derived.Derived"),
        (cs.SupportedLanguage.PYTHON, PYTHON, "pkg/base.py", "proj.pkg.derived"),
        (cs.SupportedLanguage.CPP, CPP, "shape.h", "proj.shape"),
        (cs.SupportedLanguage.GO, GO, "base.go", "proj.derived.Make"),
        (cs.SupportedLanguage.TS, TYPESCRIPT, "base.ts", "proj.derived.Derived"),
        (cs.SupportedLanguage.LEAN, LEAN, "Lib.lean", "proj.Main.run"),
    ],
    ids=[
        "java-base-class",
        "python-imported-module",
        "cpp-header",
        "go-call",
        "ts-base",
        "lean-use",
    ],
)
def test_adding_a_file_reparses_the_files_that_waited_for_it(
    temp_repo: Path,
    language: cs.SupportedLanguage,
    fixture: dict[str, str],
    added: str,
    dependent_qn: str,
) -> None:
    root = temp_repo / "proj"
    _materialise(root, {rel: text for rel, text in fixture.items() if rel != added})
    store = _StatefulIngestor()
    _index(store, root, language, force=True)
    _add_after_cache(root, added, fixture[added])
    _index(store, root, language, force=False)
    after = _snapshot(store)

    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(clean_root, fixture)
    clean_store = _StatefulIngestor()
    _index(clean_store, clean_root, language, force=True)
    clean = _snapshot(clean_store)

    # The dependent's outgoing edges are the ones the missing file left
    # unresolved; a clean index of the full tree resolves them.
    def outgoing(snapshot: Snapshot) -> set[tuple[str, ...]]:
        return {e for e in snapshot[1] if e[1] == dependent_qn}

    assert outgoing(clean), "fixture must give the dependent an edge to compare"
    assert outgoing(after) == outgoing(clean)
    assert after == clean


def test_a_module_records_what_it_could_not_resolve_and_clears_it(
    temp_repo: Path,
) -> None:
    """The fact an added file is matched against: a module's unresolved
    references (a dropped import, a base that resolved nowhere, a call with
    no callee) live on its node, and a re-parse that resolves them writes
    the list without them, since a merged property is never removed
    otherwise."""
    root = temp_repo / "proj"
    _materialise(
        root, {rel: text for rel, text in PYTHON.items() if rel != "pkg/base.py"}
    )
    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.PYTHON, force=True)
    module = store.nodes[(cs.NodeLabel.MODULE.value, "proj.pkg.derived")]
    recorded = module[cs.KEY_UNRESOLVED_REFERENCES]
    # The base class resolved nowhere; the import itself became a phantom
    # ExternalModule, which the existing importer lookup finds from the
    # graph, so it is not recorded twice. The unresolved calls (`super()`,
    # `.run()`) are not recorded either: in Python a callee from another
    # file needs an import, so recording them would only re-parse every
    # module calling a method of that name when such a file is added.
    assert recorded == ["Base"]

    _add_after_cache(root, "pkg/base.py", PYTHON["pkg/base.py"])
    _index(store, root, cs.SupportedLanguage.PYTHON, force=False)
    module = store.nodes[(cs.NodeLabel.MODULE.value, "proj.pkg.derived")]
    assert module[cs.KEY_UNRESOLVED_REFERENCES] == []


def test_an_unresolved_include_is_recorded_as_a_repository_path_suffix(
    temp_repo: Path,
) -> None:
    """`#include "./inc/../inc/shape.h"` waits on `inc/shape.h`, the suffix an
    added header offers (bot review on PR #1979)."""
    root = temp_repo / "proj"
    _materialise(
        root, {"use.cpp": '#include "./inc/../inc/shape.h"\nint use() { return 0; }\n'}
    )
    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.CPP, force=True)
    module = store.nodes[(cs.NodeLabel.MODULE.value, "proj.use")]
    assert module[cs.KEY_UNRESOLVED_REFERENCES] == ["inc/shape.h"]


def test_the_root_module_is_a_waiter_too(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A root `__init__.py` is named by the project itself, not under its
    prefix; it still waits on the file it could not resolve (bot review
    on PR #1979)."""
    root = temp_repo / "proj"
    _materialise(
        root, {"__init__.py": "from .base import Base\n\nclass D(Base):\n    pass\n"}
    )
    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.PYTHON, force=True)
    assert (
        "Base"
        in store.nodes[(cs.NodeLabel.MODULE.value, "proj")][
            cs.KEY_UNRESOLVED_REFERENCES
        ]
    )
    _add_after_cache(root, "base.py", "class Base:\n    pass\n")
    updater_keys: list[set[str]] = []
    original = GraphUpdater._process_files

    def spy(self: GraphUpdater, force: bool = False) -> None:
        original(self, force)
        updater_keys.append(set(self._reparsed_file_keys))

    monkeypatch.setattr(GraphUpdater, "_process_files", spy)
    _index(store, root, cs.SupportedLanguage.PYTHON, force=False)
    assert "__init__.py" in updater_keys[-1]


def test_a_modified_file_that_gains_a_definition_reparses_its_waiters(
    temp_repo: Path,
) -> None:
    """A Go caller of a same-package function has no edge into the file
    that later defines it, so the caller-edge dependents cannot find it:
    the modified file's GAINED definitions are offered to the waiters
    (bot review on PR #1979). Compared against a clean index."""
    before = {
        "go.mod": GO["go.mod"],
        "base.go": "package app\n\ntype Base struct{}\n",
        "user.go": "package app\n\nfunc Use() int {\n\treturn Helper()\n}\n",
    }
    gained = "package app\n\ntype Base struct{}\n\nfunc Helper() int { return 1 }\n"
    after = dict(before, **{"base.go": gained})
    root = temp_repo / "proj"
    _materialise(root, before)
    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.GO, force=True)
    _add_after_cache(root, "base.go", gained)
    _index(store, root, cs.SupportedLanguage.GO, force=False)

    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(clean_root, after)
    clean_store = _StatefulIngestor()
    _index(clean_store, clean_root, cs.SupportedLanguage.GO, force=True)

    def outgoing(snapshot: Snapshot) -> set[tuple[str, ...]]:
        return {e for e in snapshot[1] if e[1] == "proj.user.Use"}

    assert outgoing(_snapshot(clean_store)), "fixture must give the caller an edge"
    assert outgoing(_snapshot(store)) == outgoing(_snapshot(clean_store))


def test_a_go_module_records_its_unresolved_calls(temp_repo: Path) -> None:
    """Go sees a same-package definition with no import, so the callee's
    name is the only link to the file that will define it."""
    root = temp_repo / "proj"
    _materialise(root, {rel: text for rel, text in GO.items() if rel != "base.go"})
    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.GO, force=True)
    module = store.nodes[(cs.NodeLabel.MODULE.value, "proj.derived")]
    assert "Run" in module[cs.KEY_UNRESOLVED_REFERENCES]


def test_a_lean_module_records_the_names_it_could_not_resolve(
    temp_repo: Path,
) -> None:
    """A Lean use may name a declaration of a file that is not there yet, so
    its last part is what the file that will declare it is matched by: the
    `helper` of `Util.helper`, as `def Util.helper` offers it."""
    root = temp_repo / "proj"
    _materialise(
        root,
        {
            "Main.lean": (
                "def run (local : Nat) := Util.helper local\ndef known := run 1\n"
            )
        },
    )
    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.LEAN, force=True)
    module = store.nodes[(cs.NodeLabel.MODULE.value, "proj.Main")]
    recorded = module[cs.KEY_UNRESOLVED_REFERENCES]
    assert "helper" in recorded
    # A local and a use that resolved are not waited on.
    assert "local" not in recorded
    assert "run" not in recorded


def test_a_lean_module_does_not_wait_on_what_it_already_has(
    temp_repo: Path,
) -> None:
    # Negative: a project type is declared already, and a keyword the
    # grammar reads as a name in a command it cannot parse names nothing.
    root = temp_repo / "proj"
    _materialise(
        root,
        {
            "Main.lean": (
                "structure Point where\n  x : Nat\n\n"
                "def run (p : Point) : Nat := if true then p.x else 0\n"
                "def odd : IO Unit := do\n  for x in xs do\n    pure ()\n"
            )
        },
    )
    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.LEAN, force=True)
    recorded = store.nodes[(cs.NodeLabel.MODULE.value, "proj.Main")][
        cs.KEY_UNRESOLVED_REFERENCES
    ]
    assert "Point" not in recorded
    assert not {"if", "then", "else", "for", "in", "do"} & set(recorded)


LEAN_PACKAGE: dict[str, str] = {
    "Main.lean": "import Lib.Base\n\ndef run := base\n",
    "pkg/Lib/Base.lean": "def base := 1\n",
}


@pytest.mark.parametrize("lakefile", ["pkg/lakefile.toml", "pkg/lakefile.lean"])
def test_a_lakefile_added_moves_the_imports_it_makes_resolve(
    temp_repo: Path, lakefile: str
) -> None:
    # `pkg/` becomes a source root: `import Lib.Base` in the unchanged
    # Main.lean is then `pkg/Lib/Base.lean`, as a clean index has it.
    root = temp_repo / "proj"
    _materialise(root, LEAN_PACKAGE)
    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.LEAN, force=True)
    _add_after_cache(root, lakefile, "")
    _index(store, root, cs.SupportedLanguage.LEAN, force=False)

    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(clean_root, {**LEAN_PACKAGE, lakefile: ""})
    clean_store = _StatefulIngestor()
    _index(clean_store, clean_root, cs.SupportedLanguage.LEAN, force=True)

    def imports(store: _StatefulIngestor) -> set[tuple[str, ...]]:
        return {
            edge
            for edge in _snapshot(store)[1]
            if edge[1] == "proj.Main" and edge[2] == cs.RelationshipType.IMPORTS
        }

    assert ("Module", "proj.Main", "IMPORTS", "Module", "proj.pkg.Lib.Base") in imports(
        clean_store
    )
    assert imports(store) == imports(clean_store)


def test_a_lakefile_removed_moves_the_imports_it_made_resolve(
    temp_repo: Path,
) -> None:
    root = temp_repo / "proj"
    _materialise(root, {**LEAN_PACKAGE, "pkg/lakefile.toml": ""})
    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.LEAN, force=True)
    (root / "pkg" / "lakefile.toml").unlink()
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    os.utime(root / "pkg", (cache_mtime + 1, cache_mtime + 1))
    _index(store, root, cs.SupportedLanguage.LEAN, force=False)

    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(clean_root, LEAN_PACKAGE)
    clean_store = _StatefulIngestor()
    _index(clean_store, clean_root, cs.SupportedLanguage.LEAN, force=True)
    after, clean = _snapshot(store), _snapshot(clean_store)
    main_edges = {edge for edge in after[1] if edge[1] == "proj.Main"}
    assert main_edges == {edge for edge in clean[1] if edge[1] == "proj.Main"}
    assert not [edge for edge in main_edges if edge[4] == "proj.pkg.Lib.Base"]


def test_an_unchanged_lean_declaration_keeps_its_owner(temp_repo: Path) -> None:
    # `Geo.lean`'s `Geo.Point` is `proj.Geo.Geo.Point`, which also starts with
    # the module of `Geo/Geo.lean`. Editing only the file that extends it must
    # still find it, as a clean index does.
    files = {
        "Geo.lean": "namespace Geo\nstructure Point where\n  x : Nat\nend Geo\n",
        "Geo/Geo.lean": "def other := 1\n",
        "Main.lean": "import Geo\n\nstructure P3 extends Geo.Point where\n  z : Nat\n",
    }
    root = temp_repo / "proj"
    _materialise(root, files)
    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.LEAN, force=True)
    edited = files["Main.lean"] + "-- edited\n"
    _add_after_cache(root, "Main.lean", edited)
    _index(store, root, cs.SupportedLanguage.LEAN, force=False)

    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(clean_root, {**files, "Main.lean": edited})
    clean_store = _StatefulIngestor()
    _index(clean_store, clean_root, cs.SupportedLanguage.LEAN, force=True)

    def inherits(store: _StatefulIngestor) -> set[tuple[str, ...]]:
        return {
            edge
            for edge in _snapshot(store)[1]
            if edge[2] == cs.RelationshipType.INHERITS
        }

    assert ("Class", "proj.Main.P3", "INHERITS", "Class", "proj.Geo.Geo.Point") in (
        inherits(clean_store)
    )
    assert inherits(store) == inherits(clean_store)


def test_a_lakefile_removed_settles_an_import_that_was_ambiguous(
    temp_repo: Path,
) -> None:
    # Two packages hold `Lib/Base.lean`: `import Lib.Base` names neither and
    # writes no edge. Without the second lakefile it names the first.
    files = {
        "Main.lean": "import Lib.Base\n\ndef run := 1\n",
        "pkgA/lakefile.toml": "",
        "pkgA/Lib/Base.lean": "def base := 1\n",
        "pkgB/lakefile.toml": "",
        "pkgB/Lib/Base.lean": "def base := 2\n",
    }
    root = temp_repo / "proj"
    _materialise(root, files)
    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.LEAN, force=True)
    (root / "pkgB" / "lakefile.toml").unlink()
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    os.utime(root / "pkgB", (cache_mtime + 1, cache_mtime + 1))
    _index(store, root, cs.SupportedLanguage.LEAN, force=False)

    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(
        clean_root, {k: v for k, v in files.items() if k != "pkgB/lakefile.toml"}
    )
    clean_store = _StatefulIngestor()
    _index(clean_store, clean_root, cs.SupportedLanguage.LEAN, force=True)

    def imports(store: _StatefulIngestor) -> set[tuple[str, ...]]:
        return {
            edge
            for edge in _snapshot(store)[1]
            if edge[1] == "proj.Main" and edge[2] == cs.RelationshipType.IMPORTS
        }

    assert ("Module", "proj.Main", "IMPORTS", "Module", "proj.pkgA.Lib.Base") in (
        imports(clean_store)
    )
    assert imports(store) == imports(clean_store)


def test_the_batch_path_asks_both_added_file_lookups(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The importer lookup existed for the scoped path only (issue #1682);
    the batch path never called it, which is half of this issue. Both
    lookups are asked with the added keys, and only with them."""
    root = temp_repo / "proj"
    _materialise(
        root, {rel: text for rel, text in PYTHON.items() if rel != "pkg/base.py"}
    )
    store = _StatefulIngestor()
    asked: dict[str, list[str]] = {}
    importers = GraphUpdater._unresolved_importer_keys
    waiters = GraphUpdater._unresolved_reference_waiters

    def spy_importers(self: GraphUpdater, keys: list[str]) -> list[str]:
        asked["importers"] = list(keys)
        return importers(self, keys)

    def spy_waiters(
        self: GraphUpdater,
        added: list[tuple[str, bytes]],
        modified: list[tuple[str, bytes]] | None = None,
        deleted: Collection[str] = (),
    ) -> list[str]:
        asked["waiters"] = [key for key, _b in added]
        return waiters(self, added, modified, deleted)

    monkeypatch.setattr(GraphUpdater, "_unresolved_importer_keys", spy_importers)
    monkeypatch.setattr(GraphUpdater, "_unresolved_reference_waiters", spy_waiters)
    # A fresh index is a full build in which every file is new and no
    # waiter exists yet: nothing is offered, so the files are not parsed a
    # second time for their names.
    _index(store, root, cs.SupportedLanguage.PYTHON, force=True)
    assert asked == {"importers": [], "waiters": []}
    asked.clear()
    _add_after_cache(root, "pkg/base.py", PYTHON["pkg/base.py"])
    _index(store, root, cs.SupportedLanguage.PYTHON, force=False)
    assert asked == {"importers": ["pkg/base.py"], "waiters": ["pkg/base.py"]}


@not_compared()
def test_the_scoped_path_offers_created_files_only(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A modified file's definitions were already there to resolve against;
    only a file the call created can satisfy a recorded name, so an edit
    that defines a common method name does not re-parse every module
    calling one (local review)."""
    from codebase_rag.parser_loader import load_parsers

    root = temp_repo / "proj"
    _materialise(
        root, {rel: text for rel, text in PYTHON.items() if rel != "pkg/base.py"}
    )
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    )
    updater.run(force=True)
    asked: list[list[str]] = []
    waiters = GraphUpdater._unresolved_reference_waiters

    def spy(
        self: GraphUpdater,
        added: list[tuple[str, bytes]],
        modified: list[tuple[str, bytes]] | None = None,
        deleted: Collection[str] = (),
    ) -> list[str]:
        asked.append([key for key, _b in added])
        return waiters(self, added, modified, deleted)

    monkeypatch.setattr(GraphUpdater, "_unresolved_reference_waiters", spy)
    (root / "pkg/derived.py").write_text(
        PYTHON["pkg/derived.py"] + "\n\ndef get():\n    return 1\n"
    )
    updater.reingest(["pkg/derived.py"])
    (root / "pkg/base.py").write_text(PYTHON["pkg/base.py"])
    updater.reingest(["pkg/base.py"])
    assert asked == [[], ["pkg/base.py"]]


def test_a_duplicate_marker_is_not_part_of_a_known_simple_name(
    tmp_path: Path,
) -> None:
    """A same-named sibling is stored as `Foo@<line>`. Read raw, `had` would
    hold `Foo@3` while the parse yields `Foo`, so an unchanged file would
    look like it GAINED `Foo` and re-parse every waiter on that name (bot
    review on PR #1979)."""
    updater = GraphUpdater(
        ingestor=_StatefulIngestor(),
        repo_path=tmp_path,
        parsers={},
        queries={},
        project_name="proj",
    )
    rows = [
        {cs.KEY_QUALIFIED_NAME: "proj.m.Foo", cs.KEY_PATH: "m.py"},
        {cs.KEY_QUALIFIED_NAME: "proj.m.Foo@3", cs.KEY_PATH: "m.py"},
        {cs.KEY_QUALIFIED_NAME: "proj.m.Bar@9", cs.KEY_PATH: "m.py"},
    ]
    updater.ingestor.fetch_all = lambda *_a, **_k: rows  # type: ignore[method-assign]

    assert updater._known_simple_names_by_path(["m.py"]) == {"m.py": {"Foo", "Bar"}}


def _embedded_unresolved(path: Path) -> dict[str, list[str]]:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return {
            key: json.loads(props).get(cs.KEY_UNRESOLVED_REFERENCES)
            for key, props in connection.execute(
                "SELECT key, props FROM cgr_nodes WHERE label = ?",
                (cs.NodeLabel.MODULE.value,),
            )
        }
    finally:
        connection.close()


def _reference_unresolved(root: Path, state: Path) -> dict[str, list[str]]:
    """Each module's list as a fresh index on the eval store writes it, its
    hashes kept in `state`, apart from the checkout's own."""
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
        skip_embeddings=True,
        state_dir=state,
    ).run(force=True)
    return {
        str(uid): props[cs.KEY_UNRESOLVED_REFERENCES]
        for (label, uid), props in store.nodes.items()
        if label == cs.NodeLabel.MODULE.value
    }


def test_the_embedded_store_holds_each_modules_list_and_clears_it(
    temp_repo: Path,
) -> None:
    # Every module's list goes in one statement, its names joined by a
    # character none of them holds and split again, on the store a user's
    # sync writes: a fresh index, then a sync that empties one module's list
    # and changes another's. The reference index keeps its hashes apart, so
    # the sync still finds both files changed.
    root = temp_repo / "proj"
    _materialise(
        root,
        {
            "a.py": "class A(Missing):\n    pass\n",
            "b.py": "class B(Unknown, Other):\n    pass\n",
            "c.py": "def ok():\n    return 1\n",
        },
    )
    graph = temp_repo / "graph.sqlite"
    parsers, queries = load_parsers()
    edits = {"a.py": "class A:\n    pass\n", "b.py": "class B(Gone):\n    pass\n"}
    for force in (True, False):
        if not force:
            for rel, text in edits.items():
                _add_after_cache(root, rel, text)
        with MemgraphIngestor(
            host="unused",
            port=0,
            dialect=get_dialect(DIALECT_SQLITE),
            sqlite_path=str(graph),
        ) as embedded:
            embedded.ensure_constraints()
            updater = GraphUpdater(
                embedded,
                root,
                parsers,
                queries,
                project_name="proj",
                skip_embeddings=True,
            )
            updater.run(force=force)

        assert set(edits) <= updater._reparsed_file_keys
        expected = _reference_unresolved(root, temp_repo / f"reference-{force}")
        assert _embedded_unresolved(graph) == expected
    assert expected["proj.a"] == []
    assert expected["proj.b"] == ["Gone"]


@pytest.mark.parametrize(
    ("texts", "absent"),
    [
        (["run", "pkg.Call"], "\x1f"),
        (["a\x1fb", "c\x1e"], "\x1d"),
        (["".join(map(chr, range(1, 0x20)))], ""),
        ([], "\x1f"),
    ],
)
def test_the_names_are_joined_by_a_character_none_of_them_holds(
    texts: list[str], absent: str
) -> None:
    assert graph_updater._absent_character(texts) == absent


@pytest.mark.parametrize(
    "refused",
    [cs.CYPHER_CLEAR_UNRESOLVED_REFERENCES, cs.CYPHER_SET_UNRESOLVED_REFERENCES],
    ids=["clear", "set"],
)
def test_a_refused_write_of_the_lists_reads_their_files_again(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, refused: str
) -> None:
    # A sync re-parses b.py, which waits on names, and c.py, which waits on
    # none, and the store refuses one of the two statements that write every
    # re-parsed module's list. The re-parse took the lists the graph held, so
    # a waiter would never be offered the name it waits on: the run marks
    # both files in the hash cache, and the next sync writes the lists a
    # fresh index does (#3988 review).
    root = temp_repo / "proj"
    files = {
        "b.py": "from nowhere import x\n\n\nclass B(Unknown):\n    pass\n",
        "c.py": "def ok():\n    return 1\n",
    }
    _materialise(root, files)
    graph = temp_repo / "graph.sqlite"
    parsers, queries = load_parsers()
    real = MemgraphIngestor.execute_write
    refusals: list[str] = []

    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(graph),
    ) as embedded:
        embedded.ensure_constraints()

        def refusing(
            store: MemgraphIngestor,
            query: str,
            params: PropertyParams | None = None,
        ) -> None:
            if store is embedded and query == refused and not refusals:
                refusals.append(query)
                raise RuntimeError("store refused")
            real(store, query, params)

        def sync(force: bool = False) -> None:
            GraphUpdater(
                embedded,
                root,
                parsers,
                queries,
                project_name="proj",
                skip_embeddings=True,
            ).run(force=force)

        sync(force=True)
        for rel, text in files.items():
            _add_after_cache(root, rel, f"# edited\n{text}")
        monkeypatch.setattr(MemgraphIngestor, "execute_write", refusing)
        sync()

        assert refusals == [refused]
        hashes = json.loads(
            state_file(root, cs.HASH_CACHE_FILENAME).read_text(encoding="utf-8")
        )
        assert {rel: hashes[rel] for rel in files} == dict.fromkeys(
            files, cs.HASH_CACHE_UNREADABLE
        )

        sync()

    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.PYTHON, force=True)
    expected = {
        str(uid): props[cs.KEY_UNRESOLVED_REFERENCES]
        for (label, uid), props in store.nodes.items()
        if label == cs.NodeLabel.MODULE.value
    }
    assert expected["proj.b"]
    assert expected["proj.c"] == []
    assert _embedded_unresolved(graph) == expected
