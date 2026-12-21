# Postcondition contract for edit operations (issue #1531): verify(expectation,
# delta) passes or fails with reasons and lists the affected tests. Each
# expectation is exercised against synthetic deltas; the rename operation is
# then run for real on a fixture repo and held to its contract through the
# in-memory graph.

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing import (
    Expectation,
    change_signature_expectation,
    move_expectation,
    rename_expectation,
    verify,
)
from codebase_rag.editing.rename import rename
from codebase_rag.editing.transaction import load_history
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.structural_delta import StructuralDelta
from evals.cgr_graph import _StatefulIngestor

# --- synthetic deltas --------------------------------------------------------------


def _delta(**overrides: object) -> StructuralDelta:
    base: dict[str, object] = {
        "paths": ["pkg/util.py"],
        "reparsed": ["pkg/util.py"],
        "affected": [],
        "removed_files": [],
        "symbols": {"added": [], "removed": [], "renamed": [], "changed": []},
        "dangling_callers": [],
        "signature_changes": [],
        "arity_findings": [],
        "new_duplicates": [],
        "new_import_cycles": [],
        "stale_importers": [],
        "parse_errors": [],
        "tests_reaching": [
            {
                "qualified_name": "p.tests.test_util.test_helper",
                "path": "tests/test_util.py",
                "depth": 1,
                "through": "p.pkg.util.helper",
            }
        ],
        "call_sites": {"before": 3, "after": 3},
        "reingest_ms": 1.0,
        "delta_ms": 1.0,
    }
    base.update(overrides)
    return base  # type: ignore[return-value]


def _dangling(path: str = "pkg/app.py", line: int = 5) -> dict[str, object]:
    return {
        "caller": "p.pkg.app.run",
        "path": path,
        "line": line,
        "col": 11,
        "target": "p.pkg.util.helper",
        "renamed_to": "p.pkg.util.assist",
    }


def _site(path: str, line: int, verdict: str, col: int = 11) -> dict[str, object]:
    return {
        "caller": "p.pkg.app.run",
        "path": path,
        "line": line,
        "col": col,
        "arg_count": 2,
        "kwarg_names": [],
        "declared_count": 1,
        "verdict": verdict,
    }


RENAMED = [
    {"old": "p.pkg.util.helper", "new": "p.pkg.util.assist", "path": "pkg/util.py"}
]


def test_rename_passes_when_only_the_hierarchy_was_renamed() -> None:
    expectation = rename_expectation(
        [("p.pkg.util.helper", "p.pkg.util.assist")], False
    )
    verdict = verify(
        expectation,
        _delta(symbols={"added": [], "removed": [], "renamed": RENAMED, "changed": []}),
    )
    assert verdict.ok
    assert verdict.failures == ()
    assert [t["qualified_name"] for t in verdict.affected_tests] == [
        "p.tests.test_util.test_helper"
    ]


def test_rename_fails_when_an_UNRELATED_symbol_was_also_renamed() -> None:
    """Membership is not equality: extra renames must fail the contract.

    `_check_symbols` asks whether each EXPECTED pair is present, which catches
    a rename that did not happen and is blind to one that happened as well.
    `added` and `removed` are already checked in both directions against the
    expectation; `renamed` was checked in one. An edit that renames the
    requested hierarchy AND collaterally renames something else therefore
    passes, and `rename.py` keeps the unrelated change instead of rolling the
    whole edit back -- the contract exists precisely to prevent that.
    """
    expectation = rename_expectation(
        [("p.pkg.util.helper", "p.pkg.util.assist")], False
    )
    collateral = {
        "old": "p.pkg.other.thing",
        "new": "p.pkg.other.renamed",
        "path": "pkg/other.py",
    }
    verdict = verify(
        expectation,
        _delta(
            symbols={
                "added": [],
                "removed": [],
                "renamed": [*RENAMED, collateral],
                "changed": [],
            }
        ),
    )
    assert not verdict.ok, "an unexpected rename must not pass the contract"
    assert any("p.pkg.other.thing" in f for f in verdict.failures), (
        f"the failure must name the unexpected symbol, got {verdict.failures}"
    )


def test_rename_allows_a_descendant_carried_by_its_renamed_ancestor() -> None:
    """A nested definition's qn moves WITH its parent; that is not collateral.

    A qualified name is a path, so renaming `helper` necessarily renames
    `helper.inner` -- the child did not change, its parent's segment did.
    `_hierarchy` (rename.py) walks only `overrides` edges, so a descendant is
    never among the enumerated pairs and set equality reports it as an
    unexpected rename, failing the contract and rolling back a correct edit.
    Renames are not independent the way `added`/`removed` are.
    """
    expectation = rename_expectation(
        [("p.pkg.util.helper", "p.pkg.util.assist")], False
    )
    carried = {
        "old": "p.pkg.util.helper.inner",
        "new": "p.pkg.util.assist.inner",
        "path": "pkg/util.py",
    }
    verdict = verify(
        expectation,
        _delta(
            symbols={
                "added": [],
                "removed": [],
                "renamed": [*RENAMED, carried],
                "changed": [],
            }
        ),
    )
    assert verdict.ok, (
        f"a descendant carried by its renamed ancestor must pass, got {verdict.failures}"
    )


def test_rename_allows_signature_type_carry_and_rejects_unrelated_sig_changes() -> None:
    """Renaming a class mechanically rewrites overloaded parameter-type QNs (#2651)."""
    expectation = rename_expectation([("p.Shop.Order", "p.Shop.Purchase")], False)
    class_pair = {"old": "p.Shop.Order", "new": "p.Shop.Purchase", "path": "Order.cs"}
    carried_method = {
        "old": "p.Ext.OrderExt.Doubled(Order)",
        "new": "p.Ext.OrderExt.Doubled(Purchase)",
        "path": "Ext.cs",
    }
    carried_nested_anon = {
        "old": "p.Shop.Order.Merge(List<Order>).anonymous_4_12",
        "new": "p.Shop.Purchase.Merge(List<Purchase>).anonymous_4_15",
        "path": "Order.cs",
    }
    verdict = verify(
        expectation,
        _delta(
            symbols={
                "added": [],
                "removed": [],
                "renamed": [class_pair, carried_method, carried_nested_anon],
                "changed": [],
            }
        ),
    )
    assert verdict.ok, verdict.failures

    wrong_type = {
        "old": "p.Ext.OrderExt.Doubled(Order)",
        "new": "p.Ext.OrderExt.Doubled(Other)",
        "path": "Ext.cs",
    }
    wrong_head = {
        "old": "p.Ext.OrderExt.Doubled(Order)",
        "new": "p.Ext.OrderExt.Tripled(Purchase)",
        "path": "Ext.cs",
    }
    unbalanced = {
        "old": "p.Ext.OrderExt.Doubled(Order",
        "new": "p.Ext.OrderExt.Doubled(Purchase",
        "path": "Ext.cs",
    }
    unrelated_qualifier = {
        "old": "p.Ext.Use(other.Order)",
        "new": "p.Ext.Use(other.Purchase)",
        "path": "Ext.cs",
    }
    for bad in (wrong_type, wrong_head, unbalanced, unrelated_qualifier):
        bad_verdict = verify(
            expectation,
            _delta(
                symbols={
                    "added": [],
                    "removed": [],
                    "renamed": [class_pair, bad],
                    "changed": [],
                }
            ),
        )
        assert not bad_verdict.ok, f"should reject {bad}"

    # Matching qualifier passes; unauthorized owner fails when owners are scoped.
    matching_qual = {
        "old": "p.Ext.Use(Shop.Order)",
        "new": "p.Ext.Use(Shop.Purchase)",
        "path": "Ext.cs",
    }
    assert verify(
        expectation,
        _delta(
            symbols={
                "added": [],
                "removed": [],
                "renamed": [class_pair, matching_qual],
                "changed": [],
            }
        ),
    ).ok
    scoped = rename_expectation(
        [("p.Shop.Order", "p.Shop.Purchase")],
        False,
        authorized_sig_owners=["p.Ext.OrderExt.Doubled(Order)"],
    )
    assert not verify(
        scoped,
        _delta(
            symbols={
                "added": [],
                "removed": [],
                "renamed": [class_pair, matching_qual],
                "changed": [],
            }
        ),
    ).ok


def test_move_allows_methods_carried_by_their_moved_class() -> None:
    """Moving a class relocates every method's qualified name with it.

    `move_expectation` enumerates exactly one pair, so without the ancestor
    rule the new check makes a class move unsatisfiable by construction.
    """
    expectation = move_expectation("p.pkg.util.Helper", "p.pkg.core.Helper")
    verdict = verify(
        expectation,
        _delta(
            symbols={
                "added": [],
                "removed": [],
                "renamed": [
                    {
                        "old": "p.pkg.util.Helper",
                        "new": "p.pkg.core.Helper",
                        "path": "pkg/core.py",
                    },
                    {
                        "old": "p.pkg.util.Helper.work",
                        "new": "p.pkg.core.Helper.work",
                        "path": "pkg/core.py",
                    },
                ],
                "changed": [],
            }
        ),
    )
    assert verdict.ok, (
        f"a method carried by its moved class must pass, got {verdict.failures}"
    )


def test_rename_fails_on_dangling_callers_and_caller_count() -> None:
    expectation = rename_expectation(
        [("p.pkg.util.helper", "p.pkg.util.assist")], False
    )
    verdict = verify(
        expectation,
        _delta(
            symbols={"added": [], "removed": [], "renamed": RENAMED, "changed": []},
            dangling_callers=[_dangling()],
            call_sites={"before": 3, "after": 2},
        ),
    )
    assert verdict.failures == (
        cs.CONTRACT_CALLERS_MOVED.format(before=3, after=2),
        cs.CONTRACT_DANGLING.format(sites="pkg/app.py:5"),
    )


def test_rename_refuses_silently_rewritten_heuristic_sites() -> None:
    expectation = rename_expectation(
        [("p.pkg.util.helper", "p.pkg.util.assist")], False
    )
    delta = _delta(
        symbols={"added": [], "removed": [], "renamed": RENAMED, "changed": []}
    )
    rewritten = [("pkg/app.py:5", "exact"), ("pkg/other.py:9", "heuristic")]
    assert verify(expectation, delta, rewritten=rewritten).failures == (
        cs.CONTRACT_HEURISTIC_REWRITTEN.format(sites="pkg/other.py:9"),
    )
    allowed = rename_expectation([("p.pkg.util.helper", "p.pkg.util.assist")], True)
    assert verify(allowed, delta, rewritten=rewritten).ok


def test_change_signature_requires_every_site_mapped_or_listed() -> None:
    change = {
        "qualified_name": "p.pkg.util.helper",
        "path": "pkg/util.py",
        "before": ["a"],
        "after": ["a", "b"],
        "sites": [
            _site("pkg/app.py", 5, cs.DELTA_ARITY_OK),
            _site("pkg/app.py", 9, cs.DELTA_ARITY_POSSIBLY_MISSING),
            _site("pkg/cli.py", 3, cs.DELTA_ARITY_TOO_MANY),
        ],
    }
    delta = _delta(
        symbols={
            "added": [],
            "removed": [],
            "renamed": [],
            "changed": ["p.pkg.util.helper"],
        },
        signature_changes=[change],
        arity_findings=[_site("pkg/cli.py", 3, cs.DELTA_ARITY_TOO_MANY)],
    )
    strict = verify(change_signature_expectation([]), delta)
    assert strict.failures == (
        cs.CONTRACT_SITES_UNMAPPED.format(
            sites="pkg/app.py:9:11 (possibly_missing), pkg/cli.py:3:11 (too_many)"
        ),
    )
    listed = verify(
        change_signature_expectation(["pkg/app.py:9:11", "pkg/cli.py:3:11"]), delta
    )
    assert listed.ok
    # A site the operation rewrote is mapped by construction: a
    # `possibly_missing` there relies on a default the mapping supplied.
    rewritten = verify(
        change_signature_expectation(["pkg/cli.py:3:11"]),
        delta,
        rewritten=[("pkg/app.py:9:11", "exact")],
    )
    assert rewritten.ok


def test_move_requires_no_new_cycle_and_updated_importers() -> None:
    expectation = move_expectation("p.pkg.util.helper", "p.pkg.core.helper")
    moved = [
        {"old": "p.pkg.util.helper", "new": "p.pkg.core.helper", "path": "pkg/util.py"}
    ]
    clean = _delta(
        symbols={"added": [], "removed": [], "renamed": moved, "changed": []}
    )
    assert verify(expectation, clean).ok
    cyclic = _delta(
        symbols={"added": [], "removed": [], "renamed": moved, "changed": []},
        new_import_cycles=[["p.pkg.core", "p.pkg.util"]],
        dangling_callers=[_dangling("main.py", 4)],
    )
    assert verify(expectation, cyclic).failures == (
        cs.CONTRACT_DANGLING.format(sites="main.py:4"),
        cs.CONTRACT_NEW_CYCLE.format(cycles="p.pkg.core -> p.pkg.util"),
    )


def test_every_operation_refuses_new_duplicates_and_parse_failures() -> None:
    expectation = Expectation(operation="extract", added=("p.pkg.util.piece",))
    delta = _delta(
        symbols={
            "added": ["p.pkg.util.piece"],
            "removed": [],
            "renamed": [],
            "changed": [],
        },
        new_duplicates=[
            {
                "qualified_name": "p.pkg.util.piece",
                "path": "pkg/util.py",
                "start_line": 20,
                "kind": cs.KIND_EXACT,
                "similarity": 1.0,
                "original": {
                    "qualified_name": "p.pkg.core.piece",
                    "path": "pkg/core.py",
                    "start_line": 3,
                },
            }
        ],
    )
    verdict = verify(expectation, delta, parse_failures=["pkg/util.py"])
    assert verdict.failures == (
        cs.CONTRACT_NEW_DUPLICATE.format(pairs="p.pkg.util.piece = p.pkg.core.piece"),
        cs.CONTRACT_PARSE_FAILED.format(files="pkg/util.py"),
    )


def test_expectation_flags_can_waive_each_check() -> None:
    lax = Expectation(
        operation="inline",
        removed=("p.pkg.util.helper",),
        caller_count_unchanged=False,
        no_dangling=False,
        no_new_cycle=False,
        no_new_duplicate=False,
    )
    delta = _delta(
        symbols={
            "added": [],
            "removed": ["p.pkg.util.helper"],
            "renamed": [],
            "changed": [],
        },
        dangling_callers=[_dangling()],
        call_sites={"before": 3, "after": 0},
        new_import_cycles=[["a", "b"]],
    )
    assert verify(lax, delta).ok


# --- through a real rename -------------------------------------------------------


PROJECT = "contract_fixture"
FIXTURE: dict[str, str] = {
    "pkg/__init__.py": "",
    "pkg/util.py": "def helper(a):\n    return a + 1\n",
    "pkg/app.py": "from pkg.util import helper\n\n\ndef run():\n    return helper(1)\n",
    "tests/__init__.py": "",
    "tests/test_app.py": "from pkg.app import run\n\n\ndef test_run():\n    assert run() == 2\n",
}


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def indexed(temp_repo: Path) -> tuple[Path, _StatefulIngestor, GraphUpdater]:
    root = temp_repo / PROJECT
    root.mkdir()
    for rel, text in FIXTURE.items():
        _write(root, rel, text)
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    return root, store, updater


def test_real_rename_passes_its_contract_and_lists_affected_tests(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.util.helper",
        "assist",
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    assert report.verdict is not None
    assert report.verdict.ok
    assert [t["qualified_name"] for t in report.verdict.affected_tests] == [
        f"{PROJECT}.tests.test_app.test_run"
    ]
    assert "def assist(a):" in (root / "pkg/util.py").read_text()
    assert "return assist(1)" in (root / "pkg/app.py").read_text()
    # The graph followed the rename: the new name is what the graph knows.
    assert (cs.NodeLabel.FUNCTION.value, f"{PROJECT}.pkg.util.assist") in store.nodes
    assert (
        cs.NodeLabel.FUNCTION.value,
        f"{PROJECT}.pkg.util.helper",
    ) not in store.nodes


def test_real_rename_is_undone_when_the_contract_fails(
    temp_repo: Path,
) -> None:
    # The new name already exists in the module: the planner does not check
    # for collisions, so the rename lands two `assist` definitions and the
    # graph reports the old symbol gone without a rename. The contract is
    # what catches it, after the fact, and undoes the transaction.
    root = temp_repo / PROJECT
    root.mkdir()
    fixture = dict(FIXTURE)
    fixture["pkg/util.py"] = (
        "def assist(a):\n    return a\n\n\n" + FIXTURE["pkg/util.py"]
    )
    for rel, text in fixture.items():
        _write(root, rel, text)
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    before = {rel: (root / rel).read_text() for rel in fixture}

    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.util.helper",
        "assist",
        reingest=updater.reingest,
    )

    assert not report.applied
    assert report.verdict is not None
    assert not report.verdict.ok
    assert (
        cs.CONTRACT_RENAME_MISSING.format(
            old=f"{PROJECT}.pkg.util.helper", new=f"{PROJECT}.pkg.util.assist"
        )
        in report.message
    )
    for rel, text in before.items():
        assert (root / rel).read_text() == text
    assert load_history(root) == []
    assert (cs.NodeLabel.FUNCTION.value, f"{PROJECT}.pkg.util.helper") in store.nodes


def _real_project(
    root: Path, files: dict[str, str]
) -> tuple[_StatefulIngestor, GraphUpdater]:
    for rel, text in files.items():
        _write(root, rel, text)
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    return store, updater


def test_a_failed_contract_refuses_to_roll_back_over_a_later_edit(
    temp_repo: Path,
) -> None:
    from codebase_rag.editing.transaction import EditTransaction

    root = temp_repo / PROJECT
    root.mkdir()
    # The new name already exists, so the contract fails (see the test above).
    store, updater = _real_project(
        root,
        {
            "pkg/__init__.py": "",
            "pkg/util.py": "def assist(a):\n    return a\n\n\ndef helper(a):\n    return a\n",
            "pkg/app.py": "from pkg.util import helper\n\n\ndef run():\n    return helper(1)\n",
        },
    )

    def reingest_then_edit(paths: list[str]) -> None:
        # Another edit lands between the rename's commit and its rollback.
        updater.reingest(paths)
        tx = EditTransaction(root)
        tx.stage("pkg/note.py", "# later edit\n")
        tx.commit()

    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.util.helper",
        "assist",
        reingest=reingest_then_edit,
    )
    # Not rolled back: the later edit would have been undone instead.
    assert not report.applied
    assert report.undone is False
    assert report.verdict is not None
    assert not report.verdict.ok
    assert "not rolled back" in report.message
    assert (root / "pkg" / "note.py").read_text() == "# later edit\n"
    assert (
        "def assist(a):\n    return a\n\n\ndef assist(a):"
        in (root / "pkg" / "util.py").read_text()
    )


def _rename_with_failing_initial_reingest(temp_repo, error: Exception):
    """Drive the INITIAL postcondition re-ingest to `error` and return the report.

    Not the rollback path: this is the one the caller reaches while `applied`
    is still True, so what the report says about the graph is the only signal
    there is.
    """
    root = temp_repo / PROJECT
    root.mkdir()
    store, _ = _real_project(
        root,
        {
            "pkg/__init__.py": "",
            "pkg/util.py": "def assist(a):\n    return a\n\n\ndef helper(a):\n    return a\n",
            "pkg/app.py": "from pkg.util import helper\n\n\ndef run():\n    return helper(1)\n",
        },
    )

    def failing_reingest(paths: list[str]) -> None:
        raise error

    return rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.util.helper",
        "assist",
        reingest=failing_reingest,
    )


def test_an_initial_reingest_that_WROTE_flags_the_graph(temp_repo) -> None:
    """A mutating failure on the initial path must say the graph may be partial.

    `measure()` catches and returns `verdict=None`, which says "could not
    measure" -- a different claim from "the graph may be damaged". Without
    the flag the caller saw a clean report, re-marked nothing, and returned
    `applied` over a possibly-partial graph.
    """
    report = _rename_with_failing_initial_reingest(
        temp_repo, RuntimeError("memgraph went away")
    )

    assert report.graph_incomplete, (
        "a re-ingest that may have written left no record that the graph "
        "might be partial"
    )
    assert report.verdict is None


# A move must leave importers updated, which the module docstring has always
# promised and nothing checked: the contract asked "is the definition at its
# new home?" and never "does an importer still target the old one?" (#1825).
def test_a_move_fails_while_an_importer_targets_the_old_module() -> None:
    """The whole point of the operation is that nobody points at the old path.

    Passing here tells the caller the move is complete. The symptom then
    surfaces later as a resolution failure far from the move that caused it,
    which is the shape this repo keeps hitting.
    """
    expectation = move_expectation("p.pkg.util.helper", "p.pkg.core.helper")
    moved = [
        {"old": "p.pkg.util.helper", "new": "p.pkg.core.helper", "path": "pkg/util.py"}
    ]
    stale = _delta(
        symbols={"added": [], "removed": [], "renamed": moved, "changed": []},
        stale_importers=[{"importer": "p.pkg.app", "path": "pkg/app.py", "line": 1}],
    )

    verdict = verify(expectation, stale)

    assert not verdict.ok
    assert cs.CONTRACT_STALE_IMPORTER.format(sites="pkg/app.py:1") in verdict.failures


# The producer behind `stale_importers`. The contract tests above feed it a
# synthetic delta, so without these the detection logic itself is untested
# and the contract check would pass over a field nothing ever populates.
def _snapshot(
    definitions: dict[str, str],
    imports: dict[str, set[str]],
    fingerprint: str = "",
):
    """A Snapshot carrying only what `_stale_importers` reads.

    `definitions` maps qualified name -> path; `imports` maps importing
    module -> the modules it imports.

    `fingerprint` matters only to the end-to-end wiring test: the delta pairs
    a removal with an addition by SHAPE, and `_pair_by_shape` skips a
    definition whose fingerprint is empty. A fixture without one produces
    add + remove rather than a rename, so a move never reads as one.
    """
    from codebase_rag.structural_delta import Definition, Snapshot

    return Snapshot(
        paths=frozenset(definitions.values()),
        definitions={
            qn: Definition(
                label="Function",
                qualified_name=qn,
                name=qn.rpartition(".")[2],
                path=path,
                start_line=1,
                end_line=2,
                positional_params=None,
                fingerprint=fingerprint,
                fingerprint_nodes=1 if fingerprint else 0,
                branches=frozenset(),
            )
            for qn, path in definitions.items()
        },
        callees={},
        sites=(),
        imports={qn: frozenset(t) for qn, t in imports.items()},
        module_paths={qn: f"{qn.replace('.', '/')}.py" for qn in imports},
        eager_imports={qn: frozenset(t) for qn, t in imports.items()},
    )


def _renamed(old: str, new: str) -> dict:
    return {
        "added": [],
        "removed": [],
        "changed": [],
        "renamed": [{"old": old, "new": new}],
    }


def test_the_assembled_delta_actually_carries_stale_importers() -> None:
    """The WIRING, not the unit: does anything consult the producer?

    The tests above drive `_stale_importers` directly and hand-build the
    delta the contract reads, so between them nothing asserts the two are
    connected. Replacing the call with a literal `[]` left all of them
    green (measured) -- a correct producer nothing invokes, which is the
    same shape as a correct check nothing wires in.

    Drives the real assembler and asserts the field arrives populated.
    """
    from codebase_rag.structural_delta import structural_delta

    # Same name, same body, different file: `_pair_by_move` reads that as a
    # move, which is what makes `renamed` carry the pair the producer needs.
    before = _snapshot(
        definitions={"p.pkg.util.helper": "pkg/util.py"},
        imports={"p.pkg.app": {"p.pkg.util"}},
        fingerprint="shape-1",
    )
    # The symbol moved to `core`, leaving `util` with no residents, while
    # `app` still imports `util`.
    after = _snapshot(
        definitions={"p.pkg.core.helper": "pkg/core.py"},
        imports={"p.pkg.app": {"p.pkg.util"}},
        fingerprint="shape-1",
    )

    delta = structural_delta(lambda *_args, **_kwargs: [], "p", before, after)

    assert [entry["importer"] for entry in delta["stale_importers"]] == ["p.pkg.app"]


def test_signature_contract_checks_target_and_body_not_unrelated_calls() -> None:
    targeted = {
        **_site("pkg/app.py", 9, cs.DELTA_ARITY_TOO_MANY),
        "caller": "p.pkg.app.run",
        "callee": "p.pkg.util.helper",
    }
    inside = {
        **_site("pkg/util.py", 8, cs.DELTA_ARITY_TOO_FEW),
        "caller": "p.pkg.util.helper.inner",
        "callee": "p.pkg.other.function",
    }
    nested = {
        **_site("pkg/app.py", 9, cs.DELTA_ARITY_TOO_FEW),
        "col": 18,
        "caller": "p.pkg.app.run",
        "callee": "p.pkg.other.needs_arg",
    }
    unrelated = {
        **_site("pkg/app.py", 14, cs.DELTA_ARITY_TOO_MANY),
        "caller": "p.pkg.app.run",
        "callee": "p.pkg.other.function",
    }
    expectation = change_signature_expectation(
        [],
        affected_callers=("p.pkg.util.helper",),
        edited_spans=(("pkg/app.py", 9, 10, 9, 32),),
    )
    assert verify(expectation, _delta(arity_findings=[unrelated])).ok
    verdict = verify(
        expectation, _delta(arity_findings=[targeted, inside, nested, unrelated])
    )
    assert not verdict.ok
    assert "pkg/app.py:9" in verdict.failures[0]
    assert "pkg/util.py:8" in verdict.failures[0]
    assert "pkg/app.py:9:18" in verdict.failures[0]
    assert "pkg/app.py:14" not in verdict.failures[0]
