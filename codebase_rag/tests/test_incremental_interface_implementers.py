"""An incremental sync keeps the sole-implementer edges a clean index emits (#2403).

A call typed to an interface (a Java/C#/PHP interface, a Dart abstract class,
a Rust trait) resolves to the interface's own method, and when the interface
has exactly one implementer the call ALSO reaches that implementer's method.
The implementer set came from parsing alone, and an incremental run parses
only the changed files, so re-parsing just the caller lost the edge: gson's
`getFieldNames` kept its `FieldNamingStrategy.translateName` edge and dropped
the seven into `FieldNamingPolicy`'s enum-constant bodies, and serde_json's
`u64::error_halfscale()` dropped its edge into `impl FloatErrors for u64`.

The override walk reads the same set. Without it an unchanged class that both
extends a class and implements an interface fell through to the superclass,
so the incremental graph gained an OVERRIDES edge a clean index never has.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.test_incremental_duplicate_variants import (
    CallEdge,
    Snapshot,
    _calls,
    _calls_from,
    _index,
    _snapshot,
    _touch_after_cache,
    _write,
)
from evals.cgr_graph import _StatefulIngestor

PROJECT = "proj"

JAVA_STRATEGY = "package demo;\n\npublic interface Strategy {\n  String translate(String name);\n}\n"
JAVA_CALLER = (
    "package demo;\n"
    "\n"
    "public class Caller {\n"
    "  private final Strategy strategy;\n"
    "\n"
    "  public Caller(Strategy strategy) {\n"
    "    this.strategy = strategy;\n"
    "  }\n"
    "\n"
    "  public String run(String name) {\n"
    "    return strategy.translate(name);\n"
    "  }\n"
    "}\n"
)
JAVA_UPPER = (
    "package demo;\n"
    "\n"
    "public class Upper implements Strategy {\n"
    "  @Override\n"
    "  public String translate(String name) {\n"
    "    return name.toUpperCase();\n"
    "  }\n"
    "}\n"
)
JAVA_LOWER_CLASS = (
    "class Lower implements Strategy {\n"
    "  @Override\n"
    "  public String translate(String name) {\n"
    "    return name.toLowerCase();\n"
    "  }\n"
    "}\n"
)
JAVA: dict[str, str] = {
    "src/demo/Strategy.java": JAVA_STRATEGY,
    "src/demo/Upper.java": JAVA_UPPER,
    "src/demo/Caller.java": JAVA_CALLER,
}
JAVA_CALLER_QN = f"{PROJECT}.src.demo.Caller.Caller.run(String)"
JAVA_UPPER_QN = f"{PROJECT}.src.demo.Upper.Upper.translate(String)"

# The gson shape: the enum implements the interface and every constant body
# overrides its method, so the sole implementer's method is itself a natural
# qn plus `@line` variants.
JAVA_ENUM: dict[str, str] = {
    "src/demo/Strategy.java": JAVA_STRATEGY,
    "src/demo/Policy.java": (
        "package demo;\n"
        "\n"
        "public enum Policy implements Strategy {\n"
        "  IDENTITY {\n"
        "    @Override\n"
        "    public String translate(String name) {\n"
        "      return name;\n"
        "    }\n"
        "  },\n"
        "  UPPER {\n"
        "    @Override\n"
        "    public String translate(String name) {\n"
        "      return name.toUpperCase();\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "src/demo/Caller.java": JAVA_CALLER,
}
JAVA_POLICY_QN = f"{PROJECT}.src.demo.Policy.Policy.translate(String)"

CSHARP: dict[str, str] = {
    "IStrategy.cs": (
        "namespace Demo\n{\n    public interface IStrategy\n    {\n"
        "        string Translate(string name);\n    }\n}\n"
    ),
    "Upper.cs": (
        "namespace Demo\n{\n    public class Upper : IStrategy\n    {\n"
        "        public string Translate(string name)\n        {\n"
        "            return name.ToUpper();\n        }\n    }\n}\n"
    ),
    "Caller.cs": (
        "namespace Demo\n{\n    public class Caller\n    {\n"
        "        private readonly IStrategy strategy;\n\n"
        "        public Caller(IStrategy strategy)\n        {\n"
        "            this.strategy = strategy;\n        }\n\n"
        "        public string Run(string name)\n        {\n"
        "            return strategy.Translate(name);\n        }\n    }\n}\n"
    ),
}

PHP: dict[str, str] = {
    "src/Strategy.php": (
        "<?php\nnamespace Demo;\n\ninterface Strategy\n{\n"
        "    public function translate(string $name): string;\n}\n"
    ),
    "src/Upper.php": (
        "<?php\nnamespace Demo;\n\nclass Upper implements Strategy\n{\n"
        "    public function translate(string $name): string\n    {\n"
        "        return strtoupper($name);\n    }\n}\n"
    ),
    "src/Caller.php": (
        "<?php\nnamespace Demo;\n\nclass Caller\n{\n"
        "    public function run(Strategy $strategy): string\n    {\n"
        "        return $strategy->translate('x');\n    }\n}\n"
    ),
}

DART: dict[str, str] = {
    "pubspec.yaml": "name: demo\n",
    "lib/strategy.dart": "abstract class Strategy {\n  String translate(String name);\n}\n",
    "lib/upper.dart": (
        "import 'strategy.dart';\n\nclass Upper implements Strategy {\n"
        "  @override\n  String translate(String name) => name.toUpperCase();\n}\n"
    ),
    "lib/caller.dart": (
        "import 'strategy.dart';\n\nclass Caller {\n  final Strategy strategy;\n"
        "  Caller(this.strategy);\n\n  String run(String name) {\n"
        "    return strategy.translate(name);\n  }\n}\n"
    ),
}

RUST_CARGO = '[package]\nname = "demo"\nversion = "0.1.0"\n'
RUST_STRATEGY = (
    "pub trait Strategy {\n    fn translate(&self, name: &str) -> String;\n}\n"
)
RUST: dict[str, str] = {
    "Cargo.toml": RUST_CARGO,
    "src/lib.rs": "pub mod strategy;\npub mod upper;\npub mod caller;\n",
    "src/strategy.rs": RUST_STRATEGY,
    "src/upper.rs": (
        "use crate::strategy::Strategy;\n\npub struct Upper;\n\n"
        "impl Strategy for Upper {\n"
        "    fn translate(&self, name: &str) -> String {\n"
        "        name.to_uppercase()\n    }\n}\n"
    ),
    "src/caller.rs": (
        "use crate::strategy::Strategy;\n\n"
        "pub fn run(strategy: &dyn Strategy) -> String {\n"
        '    strategy.translate("x")\n}\n'
    ),
}

# The serde_json shape: the implementer is a primitive, so no node stands for
# it and no IMPLEMENTS edge records the pair; only its methods' OVERRIDES do.
RUST_PRIMITIVE: dict[str, str] = {
    "Cargo.toml": RUST_CARGO,
    "src/lib.rs": "mod lexical;\n",
    "src/lexical/mod.rs": "mod algorithm;\nmod errors;\n",
    "src/lexical/errors.rs": (
        "pub(crate) trait FloatErrors {\n"
        "    fn error_scale() -> u32;\n"
        "    fn error_halfscale() -> u32;\n"
        "}\n"
        "\n"
        "impl FloatErrors for u64 {\n"
        "    fn error_scale() -> u32 {\n"
        "        8\n"
        "    }\n"
        "\n"
        "    fn error_halfscale() -> u32 {\n"
        "        u64::error_scale() / 2\n"
        "    }\n"
        "}\n"
    ),
    "src/lexical/algorithm.rs": (
        "use super::errors::*;\n\n"
        "pub(crate) fn multiply() -> u32 {\n    u64::error_halfscale()\n}\n"
    ),
}

# An inherent method sharing the trait method's name: parsing knows it
# implements nothing, and an unchanged file must not gain an OVERRIDES edge
# for it. The trait-typed call fans out to both, as a clean index does.
RUST_INHERENT: dict[str, str] = {
    **RUST,
    "src/upper.rs": (
        "use crate::strategy::Strategy;\n\npub struct Upper;\n\n"
        "impl Upper {\n"
        "    pub fn translate(&self, name: &str) -> String {\n"
        "        name.to_lowercase()\n    }\n}\n\n"
        "impl Strategy for Upper {\n"
        "    fn translate(&self, name: &str) -> String {\n"
        "        name.to_uppercase()\n    }\n}\n"
    ),
}

RUST_INHERENT_UNCALLED: dict[str, str] = {
    **RUST_INHERENT,
    "src/caller.rs": "pub fn run() {}\n",
}

# Every trait method has a default body, and `u64` takes them all: no node,
# no method, so nothing in the graph records that impl. A clean index counts
# two implementers and emits no sole-implementer edge.
RUST_EMPTY_PRIMITIVE_IMPL: dict[str, str] = {
    **RUST,
    "src/strategy.rs": (
        "pub trait Strategy {\n"
        "    fn translate(&self, name: &str) -> String {\n"
        "        name.to_string()\n"
        "    }\n"
        "}\n"
    ),
    "src/upper.rs": RUST["src/upper.rs"] + "\nimpl Strategy for u64 {}\n",
}

# `C extends B implements I`, B extends A: both A and I declare `m`, and the
# walk reaches I first (one hop) where A is two hops up.
JAVA_OVERRIDE_ORDER: dict[str, str] = {
    "src/demo/A.java": "package demo;\n\npublic class A {\n  public void m() {}\n}\n",
    "src/demo/B.java": "package demo;\n\npublic class B extends A {\n}\n",
    "src/demo/I.java": "package demo;\n\npublic interface I {\n  void m();\n}\n",
    "src/demo/C.java": (
        "package demo;\n\npublic class C extends B implements I {\n"
        "  @Override\n  public void m() {}\n}\n"
    ),
    "src/demo/Caller.java": "package demo;\n\npublic class Caller {\n  public void run() {}\n}\n",
}

TYPESCRIPT: dict[str, str] = {
    "src/strategy.ts": "export interface Strategy {\n  translate(name: string): string;\n}\n",
    "src/upper.ts": (
        "import { Strategy } from './strategy';\n\n"
        "export class Upper implements Strategy {\n"
        "  translate(name: string): string {\n    return name.toUpperCase();\n  }\n}\n"
    ),
    "src/caller.ts": (
        "import { Strategy } from './strategy';\n\n"
        "export function run(strategy: Strategy): string {\n"
        "  return strategy.translate('x');\n}\n"
    ),
}


def _clean_then_incremental(
    root: Path, files: dict[str, str], edited: str
) -> tuple[_StatefulIngestor, set[CallEdge], Snapshot]:
    _write(root, files)
    store = _StatefulIngestor()
    _index(store, root, force=True)
    clean_calls, clean = _calls(store), _snapshot(store)
    _touch_after_cache(root / edited, root, _comment(edited))
    _index(store, root, force=False)
    return store, clean_calls, clean


def _comment(path: str) -> str:
    return "#" if path.endswith(".py") else "//"


@pytest.mark.parametrize(
    ("files", "edited", "caller", "target"),
    [
        (JAVA, "src/demo/Caller.java", JAVA_CALLER_QN, JAVA_UPPER_QN),
        (JAVA_ENUM, "src/demo/Caller.java", JAVA_CALLER_QN, JAVA_POLICY_QN),
        (
            CSHARP,
            "Caller.cs",
            f"{PROJECT}.Caller.Demo.Caller.Run(string)",
            f"{PROJECT}.Upper.Demo.Upper.Translate(string)",
        ),
        (
            PHP,
            "src/Caller.php",
            f"{PROJECT}.src.Caller.Caller.run",
            f"{PROJECT}.src.Upper.Upper.translate",
        ),
        (
            DART,
            "lib/caller.dart",
            f"{PROJECT}.lib.caller.Caller.run",
            f"{PROJECT}.lib.upper.Upper.translate",
        ),
        (
            RUST,
            "src/caller.rs",
            f"{PROJECT}.src.caller.run",
            f"{PROJECT}.src.upper.Upper.translate",
        ),
        (
            RUST_PRIMITIVE,
            "src/lexical/algorithm.rs",
            f"{PROJECT}.src.lexical.algorithm.multiply",
            f"{PROJECT}.src.lexical.errors.u64.error_halfscale",
        ),
        (
            RUST_INHERENT,
            "src/caller.rs",
            f"{PROJECT}.src.caller.run",
            f"{PROJECT}.src.upper.Upper.translate",
        ),
    ],
    ids=[
        "java",
        "java-enum-constant-bodies",
        "csharp",
        "php",
        "dart",
        "rust",
        "rust-trait-impl-for-a-primitive",
        "rust-inherent-method-named-like-the-trait-method",
    ],
)
def test_reparsing_only_the_caller_keeps_the_sole_implementer_edge(
    temp_repo: Path, files: dict[str, str], edited: str, caller: str, target: str
) -> None:
    root = temp_repo / PROJECT
    store, clean_calls, clean = _clean_then_incremental(root, files, edited)
    into_implementer = {
        edge for edge in _calls_from(clean_calls, caller) if edge[1].startswith(target)
    }
    assert into_implementer, "fixture must reach the sole implementer's method"

    assert _calls_from(_calls(store), caller) == _calls_from(clean_calls, caller)
    assert _calls(store) == clean_calls
    assert _snapshot(store) == clean


def test_an_unchanged_class_keeps_the_override_its_parse_chose(
    temp_repo: Path,
) -> None:
    root = temp_repo / PROJECT
    store, _clean_calls, clean = _clean_then_incremental(
        root, JAVA_OVERRIDE_ORDER, "src/demo/Caller.java"
    )
    overrides = {
        (edge[1], edge[4])
        for edge in clean[1]
        if edge[2] == cs.RelationshipType.OVERRIDES.value
    }
    assert overrides == {
        (f"{PROJECT}.src.demo.C.C.m()", f"{PROJECT}.src.demo.I.I.m()")
    }, "fixture must pin the interface, not the superclass two hops up"

    assert _snapshot(store) == clean


def test_a_second_implementer_in_the_reparsed_file_retires_the_edge(
    temp_repo: Path,
) -> None:
    # The re-parsed file adds `Lower`; the unchanged `Upper` is read back. A
    # clean index of the edited tree sees two implementers and emits no
    # companion edge, where parsing alone saw `Lower` as the only one.
    root = temp_repo / PROJECT
    _write(root, JAVA)
    store = _StatefulIngestor()
    _index(store, root, force=True)
    caller = root / "src/demo/Caller.java"
    caller.write_text(JAVA_CALLER + "\n" + JAVA_LOWER_CLASS, encoding="utf-8")
    _touch_after_cache(caller, root, "//")
    _index(store, root, force=False)

    clean_store = _StatefulIngestor()
    _index(clean_store, root, force=True)
    clean_calls = _calls(clean_store)
    assert {edge[1] for edge in _calls_from(clean_calls, JAVA_CALLER_QN)} == {
        f"{PROJECT}.src.demo.Strategy.Strategy.translate(String)"
    }

    assert _calls(store) == clean_calls
    assert _snapshot(store) == _snapshot(clean_store)


def test_two_implementers_get_no_sole_implementer_edge(temp_repo: Path) -> None:
    root = temp_repo / PROJECT
    files = {
        **JAVA,
        "src/demo/Lower.java": "package demo;\n\n" + "public " + JAVA_LOWER_CLASS,
    }
    store, clean_calls, clean = _clean_then_incremental(
        root, files, "src/demo/Caller.java"
    )
    assert {edge[1] for edge in _calls_from(clean_calls, JAVA_CALLER_QN)} == {
        f"{PROJECT}.src.demo.Strategy.Strategy.translate(String)"
    }

    assert _calls(store) == clean_calls
    assert _snapshot(store) == clean


@pytest.mark.parametrize(
    ("files", "edited"),
    [
        (JAVA, "src/demo/Upper.java"),
        (JAVA_ENUM, "src/demo/Policy.java"),
        (RUST, "src/upper.rs"),
        (TYPESCRIPT, "src/caller.ts"),
    ],
    ids=[
        "java-implementer-edited",
        "java-enum-implementer-edited",
        "rust-impl-edited",
        "typescript-interface-call-stays-unresolved",
    ],
)
def test_edges_the_sync_already_matched_are_unchanged(
    temp_repo: Path, files: dict[str, str], edited: str
) -> None:
    root = temp_repo / PROJECT
    store, clean_calls, clean = _clean_then_incremental(root, files, edited)

    assert _calls(store) == clean_calls
    assert _snapshot(store) == clean


def _updater(store: _StatefulIngestor, root: Path) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )


def test_a_forced_build_on_a_reused_updater_matches_a_fresh_one(
    tmp_path: Path,
) -> None:
    for label, full_build_on_same in (
        ("read-back", False),
        ("parsed", True),
    ):
        root = tmp_path / label / PROJECT
        lower = root / "src/demo/Lower.java"
        _write(root, JAVA)
        _write(
            root, {"src/demo/Lower.java": "package demo;\n\npublic " + JAVA_LOWER_CLASS}
        )
        store = _StatefulIngestor()
        updater = _updater(store, root)
        if full_build_on_same:
            updater.run(force=True)
        else:
            _index(store, root, force=True)
        _touch_after_cache(root / "src/demo/Caller.java", root, "//")
        updater.run(force=False)
        lower.unlink()
        updater.run(force=True)

        fresh = _StatefulIngestor()
        _index(fresh, root, force=True)
        fresh_calls = _calls(fresh)
        assert JAVA_UPPER_QN in {
            edge[1] for edge in _calls_from(fresh_calls, JAVA_CALLER_QN)
        }, label
        assert _calls(store) == fresh_calls, label
        assert _snapshot(store) == _snapshot(fresh), label


JAVA_UPPER_UNBOUND = JAVA_UPPER.replace(" implements Strategy", "")

FRESH_REINGEST = "fresh-reingest"
REUSED_REINGEST = "reused-reingest"
REUSED_RUN = "reused-run"
FRESH_RUN = "fresh-run"
MODES = [FRESH_REINGEST, REUSED_REINGEST, REUSED_RUN, FRESH_RUN]

RUST_QUALIFIED_PRIMITIVE: dict[str, str] = {
    "Cargo.toml": RUST_CARGO,
    "src/lib.rs": "pub mod strategy;\npub mod other;\npub mod prim;\npub mod caller;\n",
    "src/strategy.rs": RUST_STRATEGY,
    "src/other.rs": (
        "pub trait Other {\n    fn translate(&self, name: &str) -> String;\n}\n"
    ),
    "src/prim.rs": (
        "impl crate::strategy::Strategy for u64 {\n"
        "    fn translate(&self, name: &str) -> String {\n"
        "        name.to_string()\n    }\n}\n"
    ),
    "src/caller.rs": RUST["src/caller.rs"],
}
RUST_CALLER_QN = f"{PROJECT}.src.caller.run"
RUST_PRIMITIVE_QN = f"{PROJECT}.src.prim.u64.translate"


def _resync(
    store: _StatefulIngestor,
    root: Path,
    updater: GraphUpdater,
    edits: dict[str, str],
    mode: str,
) -> None:
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    _write(root, edits)
    for rel in edits:
        os.utime(root / rel, (cache_mtime + 1, cache_mtime + 1))
    if mode == REUSED_RUN:
        updater.run(force=False)
    elif mode == REUSED_REINGEST:
        updater.reingest(sorted(edits))
    elif mode == FRESH_RUN:
        _updater(store, root).run(force=False)
    else:
        _updater(store, root).reingest(sorted(edits))


def test_a_sync_retires_an_implementer_the_edit_removed(tmp_path: Path) -> None:
    for mode in MODES:
        root = tmp_path / mode / PROJECT
        _write(root, JAVA)
        store = _StatefulIngestor()
        updater = _index(store, root, force=True)
        assert JAVA_UPPER_QN in {
            edge[1] for edge in _calls_from(_calls(store), JAVA_CALLER_QN)
        }, mode
        _resync(store, root, updater, {"src/demo/Upper.java": JAVA_UPPER_UNBOUND}, mode)
        clean_store = _StatefulIngestor()
        _index(clean_store, root, force=True)
        assert _calls(store) == _calls(clean_store), mode
        assert _snapshot(store) == _snapshot(clean_store), mode


def test_a_sync_keeps_the_pairs_a_clean_index_holds(tmp_path: Path) -> None:
    for idx, (files, edited, mode) in enumerate(
        (
            (JAVA, "src/demo/Caller.java", FRESH_REINGEST),
            (JAVA, "src/demo/Strategy.java", REUSED_REINGEST),
            (JAVA_OVERRIDE_ORDER, "src/demo/Caller.java", REUSED_RUN),
            (RUST, "src/strategy.rs", FRESH_RUN),
            (RUST_PRIMITIVE, "src/lexical/algorithm.rs", FRESH_REINGEST),
            (RUST_EMPTY_PRIMITIVE_IMPL, "src/caller.rs", REUSED_REINGEST),
            (RUST_QUALIFIED_PRIMITIVE, "src/prim.rs", FRESH_REINGEST),
            (RUST_QUALIFIED_PRIMITIVE, "src/caller.rs", REUSED_RUN),
        )
    ):
        root = tmp_path / f"pair_{idx}" / PROJECT
        _write(root, files)
        store = _StatefulIngestor()
        updater = _index(store, root, force=True)
        clean_calls, clean = _calls(store), _snapshot(store)
        edit = (root / edited).read_text(encoding="utf-8") + f"{_comment(edited)} x\n"
        _resync(store, root, updater, {edited: edit}, mode)
        assert _calls(store) == clean_calls, (idx, edited, mode)
        assert _snapshot(store) == clean, (idx, edited, mode)


def test_unimported_and_untraceable_rust_primitive_impls_sync(tmp_path: Path) -> None:
    # Unimported primitive impl is sole implementer, then moves to another trait.
    root1 = tmp_path / "move" / PROJECT
    _write(root1, RUST_QUALIFIED_PRIMITIVE)
    store1 = _StatefulIngestor()
    updater1 = _index(store1, root1, force=True)
    assert {edge[1] for edge in _calls_from(_calls(store1), RUST_CALLER_QN)} == {
        f"{PROJECT}.src.strategy.Strategy.translate",
        RUST_PRIMITIVE_QN,
    }
    moved = RUST_QUALIFIED_PRIMITIVE["src/prim.rs"].replace(
        "crate::strategy::Strategy", "crate::other::Other"
    )
    _resync(store1, root1, updater1, {"src/prim.rs": moved}, REUSED_REINGEST)
    clean1 = _StatefulIngestor()
    _index(clean1, root1, force=True)
    assert _snapshot(store1) == _snapshot(clean1)

    # Untraceable empty impl removed -> remaining implementer becomes sole.
    root2 = tmp_path / "untrace" / PROJECT
    _write(root2, RUST_EMPTY_PRIMITIVE_IMPL)
    store2 = _StatefulIngestor()
    updater2 = _index(store2, root2, force=True)
    edits = {
        "src/upper.rs": RUST["src/upper.rs"],
        "src/caller.rs": RUST["src/caller.rs"] + "// touched\n",
    }
    _resync(store2, root2, updater2, edits, FRESH_REINGEST)
    clean2 = _StatefulIngestor()
    _index(clean2, root2, force=True)
    assert _snapshot(store2) == _snapshot(clean2)


JAVA_ENUM_UNBOUND = JAVA_ENUM["src/demo/Policy.java"].replace(
    " implements Strategy", ""
)
JAVA_LOWER_FILE = "package demo;\n\npublic " + JAVA_LOWER_CLASS


def test_a_sync_retires_the_enum_constant_fan_out(tmp_path: Path) -> None:
    for label, edits, mode in (
        ("enum-drops", {"src/demo/Policy.java": JAVA_ENUM_UNBOUND}, FRESH_REINGEST),
        ("second-impl", {"src/demo/Lower.java": JAVA_LOWER_FILE}, REUSED_RUN),
    ):
        root = tmp_path / label / PROJECT
        _write(root, JAVA_ENUM)
        store = _StatefulIngestor()
        updater = _index(store, root, force=True)
        caller = "src/demo/Caller.java"
        _resync(
            store,
            root,
            updater,
            {**edits, caller: JAVA_ENUM[caller] + "// x\n"},
            mode,
        )
        clean_store = _StatefulIngestor()
        _index(clean_store, root, force=True)
        assert _calls(store) == _calls(clean_store), label
        assert _snapshot(store) == _snapshot(clean_store), label
