"""Postcondition contract for edit operations (issue #1531).

The structural delta (issue #1525) tells an agent what an edit did; an
edit-algebra operation must prove it did the right thing. `verify` takes
the operation's expectation and the delta measured after its transaction
landed and answers pass or fail with reasons, plus the tests to run.

Expectations are per operation. A rename must leave the symbol and caller
counts alone, rename exactly the hierarchy it was asked to, leave no caller
dangling and rewrite no site it resolved by guesswork unless told to. A
signature change must map every call site or list it as unmapped. A move
must leave importers updated and introduce no import cycle. Every operation
must introduce no duplicate group and leave every file parsing.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import NamedTuple

from .. import constants as cs
from ..graph_query import QueryFn
from ..structural_delta import StructuralDelta, TestReach, observe
from ..types_defs import ReingestReport

Reingest = Callable[[list[str]], ReingestReport]


class Expectation(NamedTuple):
    """What an operation promises about the delta it produces."""

    operation: str
    # (old, new) qualified-name pairs the delta must report as renamed.
    renames: tuple[tuple[str, str], ...] = ()
    # Qualified names allowed to appear (a move's new home, an extract).
    added: tuple[str, ...] = ()
    # Qualified names allowed to disappear (an inline, a move's old home).
    removed: tuple[str, ...] = ()
    symbol_count_unchanged: bool = True
    # Whether renames the delta reports but this expectation never asked for
    # fail the contract. Deliberately NOT folded into
    # `symbol_count_unchanged`: an inline waives symbol COUNTS, and waiving a
    # count is not consent to rename an unrelated symbol. Descendants carried
    # by a requested rename are not "unexpected" -- see `_carried_by_ancestor`.
    no_unexpected_rename: bool = True
    caller_count_unchanged: bool = True
    no_dangling: bool = True
    no_new_cycle: bool = True
    # Whether an importer still targeting a module the moved symbol left
    # fails the contract. Off by default: only a MOVE vacates a module, and
    # a non-move's delta reports none, so switching it on for every operation
    # would add a check that can never fire and read as coverage (#1825).
    no_stale_importer: bool = False
    no_new_duplicate: bool = True
    # `path:line` of the call sites the operation deliberately left alone;
    # every other site of a changed signature must read as mapped.
    unmapped: tuple[str, ...] = ()
    # Whether sites resolved by guesswork may have been rewritten.
    heuristic_allowed: bool = False
    # For `replace_symbol`: callers whose own `arity_findings` are checked
    # (the replaced definition and its nested functions), ignoring unrelated
    # pre-existing findings elsewhere in the file.
    affected_callers: tuple[str, ...] = ()
    # For `replace_symbol`: `(path, start_line, end_line)` of the replaced
    # definition (including decorators) so module-level decorator call-site
    # findings inside the span are enforced under `strict=True`.
    affected_span: tuple[str, int, int] | None = None
    # When True, every qualified name in `added` must appear in `delta["symbols"]["added"]`.
    require_added: bool = False
    # When True, any entry in `delta["dangling_importers"]` fails the contract.
    no_dangling_importers: bool = False


class Verdict(NamedTuple):
    ok: bool
    failures: tuple[str, ...]
    affected_tests: tuple[TestReach, ...]
    delta: StructuralDelta | None


_AMBIGUOUS = frozenset(
    {
        cs.EdgeResolution.HEURISTIC.value,
        cs.EdgeResolution.OVERLOAD.value,
        cs.EdgeResolution.DYNAMIC.value,
    }
)


def rename_expectation(
    pairs: Iterable[tuple[str, str]], heuristic_allowed: bool
) -> Expectation:
    return Expectation(
        operation=cs.CONTRACT_OP_RENAME,
        renames=tuple(sorted(set(pairs))),
        heuristic_allowed=heuristic_allowed,
    )


def change_signature_expectation(
    unmapped: Iterable[str], heuristic_allowed: bool = False
) -> Expectation:
    return Expectation(
        operation=cs.CONTRACT_OP_CHANGE_SIGNATURE,
        unmapped=tuple(sorted(set(unmapped))),
        # A parameter added with a default changes no caller count.
        caller_count_unchanged=True,
        heuristic_allowed=heuristic_allowed,
    )


def move_expectation(old_qn: str, new_qn: str) -> Expectation:
    return Expectation(
        operation=cs.CONTRACT_OP_MOVE,
        renames=((old_qn, new_qn),),
        # The promise the module docstring has always made for a move, and
        # that nothing checked: the contract asked whether the definition
        # reached its new home and never whether anyone still points at the
        # old one (#1825).
        no_stale_importer=True,
    )


def _site_key(site: Mapping[str, object]) -> str:
    return f"{site.get(cs.KEY_PATH)}:{site.get(cs.KEY_LINE)}"


def _dangling_key(site: Mapping[str, object]) -> str:
    """`path:line`, saying so when the line is the base ref's (issue #3171)."""
    line_from = site.get(cs.KEY_LINE_FROM)
    return f"{_site_key(site)} ({line_from})" if line_from else _site_key(site)


def _call_key(site: Mapping[str, object]) -> str:
    """A call's identity for the signature checks.

    Two calls can share a line (`helper(1) + helper(2)`), and rewriting or
    listing one must not cover the other, so the column is part of the key.
    """
    return f"{_site_key(site)}:{site.get(cs.KEY_COL)}"


def _carried_by_ancestor(
    pair: tuple[str, str], expected: Iterable[tuple[str, str]]
) -> bool:
    """Is this rename the mechanical consequence of an expected one?

    True only when `old` is a strict descendant of an expected `old` AND `new`
    is that expected rename applied to it. Both halves are load-bearing: the
    separator anchor stops `helper` from swallowing the sibling `helperX`, and
    requiring the substituted new name stops `helper.inner -> assist.other`,
    where the child's own segment was renamed too and nobody asked for it.
    """
    old, new = pair
    for expected_old, expected_new in expected:
        prefix = expected_old + cs.SEPARATOR_DOT
        if old.startswith(prefix) and new == expected_new + old[len(expected_old) :]:
            return True
    return False


def _anonymous_row(segment: str) -> str | None:
    """The row of an `anonymous_<row>_<col>` segment, else None."""
    if not segment.startswith(cs.PREFIX_ANONYMOUS):
        return None
    row, sep, col = segment.removeprefix(cs.PREFIX_ANONYMOUS).partition(
        cs.CHAR_UNDERSCORE
    )
    return row if sep and row.isdigit() and col.isdigit() else None


def _renumbered(pair: tuple[str, str], expected: tuple[tuple[str, str], ...]) -> bool:
    """Is this rename only an inline function's position renumbering?

    An inline arrow or closure is named `anonymous_<row>_<col>` from where it
    starts, so renaming a token earlier on its line shifts its column and
    the delta pairs the two names as a rename (issue #2924). It is the same
    definition when every segment that differs is such a name on the same
    row, under a parent that is itself unchanged, renumbered, or renamed as
    expected.
    """
    old, new = pair
    if old == new or pair in expected or _carried_by_ancestor(pair, expected):
        return True
    old_parent, _, old_leaf = old.rpartition(cs.SEPARATOR_DOT)
    new_parent, _, new_leaf = new.rpartition(cs.SEPARATOR_DOT)
    if not (old_parent and new_parent):
        return False
    if old_leaf != new_leaf:
        row = _anonymous_row(old_leaf)
        if row is None or row != _anonymous_row(new_leaf):
            return False
    return _renumbered((old_parent, new_parent), expected)


def _missing_expected_added(
    expectation: Expectation,
    delta_added: Iterable[str],
    verified_added: Iterable[str],
) -> list[str]:
    if not expectation.require_added or not expectation.added:
        return []
    measured_added = set(delta_added) | set(verified_added)
    measured_stripped = {qn.split("(", maxsplit=1)[0] for qn in measured_added}
    return sorted(
        qn
        for qn in expectation.added
        if qn not in measured_added and qn not in measured_stripped
    )


def _check_symbols(
    expectation: Expectation,
    delta: StructuralDelta,
    verified_added: Iterable[str] = (),
) -> list[str]:
    failures: list[str] = []
    symbols = delta["symbols"]
    renamed = {(r["old"], r["new"]) for r in symbols["renamed"]}
    for pair in expectation.renames:
        if pair not in renamed:
            failures.append(cs.CONTRACT_RENAME_MISSING.format(old=pair[0], new=pair[1]))
    # Membership in one direction only catches a rename that did NOT happen.
    # A rename that happened as WELL leaves the operation retaining a change
    # nobody asked for, so the set must match rather than merely contain --
    # the same both-directions check `added` and `removed` already get below.
    #
    # Set equality alone is too strong, though: unlike `added`/`removed`, whose
    # elements are independent, a qualified name is a PATH. Renaming `helper`
    # necessarily moves `helper.inner` to `assist.inner` -- the child's own
    # segment did not change, its ancestor's did -- and `_hierarchy` (rename.py)
    # walks only `overrides` edges, so no descendant is ever enumerated. Demanding
    # verbatim equality would roll back every correct rename of a symbol that
    # contains a nested definition, and would make a class move (whose methods
    # all carry the class qn) unsatisfiable by construction.
    unexpected_renames = sorted(
        pair
        for pair in renamed - set(expectation.renames)
        if not _carried_by_ancestor(pair, expectation.renames)
        and not _renumbered(pair, expectation.renames)
    )
    if expectation.no_unexpected_rename and unexpected_renames:
        failures.append(
            cs.CONTRACT_RENAME_UNEXPECTED.format(
                pairs=", ".join(f"{old} -> {new}" for old, new in unexpected_renames)
            )
        )
    unexpected_added = sorted(set(symbols["added"]) - set(expectation.added))
    unexpected_removed = sorted(set(symbols["removed"]) - set(expectation.removed))
    if missing_added := _missing_expected_added(
        expectation, symbols["added"], verified_added
    ):
        failures.append(
            cs.CONTRACT_ADDED_MISSING.format(names=", ".join(missing_added))
        )
    if expectation.symbol_count_unchanged and (unexpected_added or unexpected_removed):
        failures.append(
            cs.CONTRACT_SYMBOLS_MOVED.format(
                added=", ".join(unexpected_added) or "-",
                removed=", ".join(unexpected_removed) or "-",
            )
        )
    return failures


def _check_callers(expectation: Expectation, delta: StructuralDelta) -> list[str]:
    failures: list[str] = []
    counts = delta["call_sites"]
    if expectation.caller_count_unchanged and counts["before"] != counts["after"]:
        failures.append(
            cs.CONTRACT_CALLERS_MOVED.format(
                before=counts["before"], after=counts["after"]
            )
        )
    if expectation.no_dangling and delta["dangling_callers"]:
        failures.append(
            cs.CONTRACT_DANGLING.format(
                sites=", ".join(_dangling_key(d) for d in delta["dangling_callers"])
            )
        )
    if expectation.no_dangling_importers and delta["dangling_importers"]:
        failures.append(
            cs.CONTRACT_DANGLING_IMPORTERS.format(
                sites=", ".join(_dangling_key(d) for d in delta["dangling_importers"])
            )
        )
    return failures


def _changed_site_fault(
    site: Mapping[str, object], unmapped: set[str], rewritten: set[str]
) -> str | None:
    """The fault to report for one call site of a changed signature, if any.

    Split out of `_check_sites_mapped` for S3776: the nesting of the two
    loops plus these three verdicts put that function one point over the
    threshold. The decision is per site and reads better named anyway.
    """
    key = _call_key(site)
    verdict = site["verdict"]
    if verdict == cs.DELTA_ARITY_OK or key in unmapped:
        return None
    # A site the operation itself rewrote supplied every value, so the
    # mapping covers it even where the delta cannot see the argument.
    if verdict == cs.DELTA_ARITY_POSSIBLY_MISSING and key in rewritten:
        return None
    return f"{key} ({verdict})"


def _in_affected_callers(caller: str, targets: tuple[str, ...]) -> bool:
    return any(
        caller == target or caller.startswith(f"{target}{cs.SEPARATOR_DOT}")
        for target in targets
    )


def _replace_affected_callers(
    expectation: Expectation, delta: StructuralDelta
) -> tuple[str, ...]:
    """Callers whose arity findings belong to a `replace_symbol` edit.

    Covers the original target, any renamed symbol derived from it, and any
    newly added symbol created when the replacement changed both name and
    body, while ignoring pre-existing findings in unrelated functions.
    """
    renamed_targets = tuple(
        r["new"]
        for r in delta["symbols"]["renamed"]
        if _in_affected_callers(r["old"], expectation.affected_callers)
    )
    return (
        *expectation.affected_callers,
        *renamed_targets,
        *delta["symbols"]["added"],
    )


def _in_affected_span(
    site: Mapping[str, object], span: tuple[str, int, int] | None
) -> bool:
    if span is None:
        return False
    path, start_line, end_line = span
    line = site.get(cs.KEY_LINE)
    return (
        site.get(cs.KEY_PATH) == path
        and isinstance(line, int)
        and not isinstance(line, bool)
        and start_line <= line <= end_line
    )


def _check_sites_mapped(
    expectation: Expectation, delta: StructuralDelta, rewritten: set[str]
) -> list[str]:
    """Every call site of a changed signature is mapped or explicitly unmapped.

    A site the operation rewrote is mapped by construction (the mapping
    supplied every value); a site it left alone must read `ok` or be
    listed as unmapped. `too_many` is definitive either way.
    """
    if expectation.operation not in (
        cs.CONTRACT_OP_CHANGE_SIGNATURE,
        cs.CONTRACT_OP_REPLACE_SYMBOL,
    ):
        # Only a signature change or symbol replacement can change a callee's
        # parameter list; a rename or move leaves every call's arguments as
        # they were, and the delta's arity findings list pre-existing faults.
        return []
    unmapped = set(expectation.unmapped)
    bad: list[str] = []
    for change in delta["signature_changes"]:
        for site in change["sites"]:
            if fault := _changed_site_fault(site, unmapped, rewritten):
                bad.append(fault)
    affected_callers = (
        _replace_affected_callers(expectation, delta)
        if expectation.operation == cs.CONTRACT_OP_REPLACE_SYMBOL
        else ()
    )
    for site in delta["arity_findings"]:
        if (
            expectation.operation == cs.CONTRACT_OP_REPLACE_SYMBOL
            and not _in_affected_callers(site["caller"], affected_callers)
            and not _in_affected_span(site, expectation.affected_span)
        ):
            continue
        key = _call_key(site)
        if key not in unmapped:
            bad.append(f"{key} ({site['verdict']})")
    if bad:
        return [cs.CONTRACT_SITES_UNMAPPED.format(sites=", ".join(sorted(set(bad))))]
    return []


def _check_rewrites(
    expectation: Expectation, rewritten: Iterable[tuple[str, str | None]]
) -> list[str]:
    """No site resolved by guesswork was rewritten without leave."""
    if expectation.heuristic_allowed:
        return []
    guessed = sorted({key for key, resolution in rewritten if resolution in _AMBIGUOUS})
    if guessed:
        return [cs.CONTRACT_HEURISTIC_REWRITTEN.format(sites=", ".join(guessed))]
    return []


def _check_structure(expectation: Expectation, delta: StructuralDelta) -> list[str]:
    failures: list[str] = []
    if expectation.no_new_cycle and delta["new_import_cycles"]:
        failures.append(
            cs.CONTRACT_NEW_CYCLE.format(
                cycles="; ".join(" -> ".join(c) for c in delta["new_import_cycles"])
            )
        )
    if expectation.no_stale_importer and delta["stale_importers"]:
        failures.append(
            cs.CONTRACT_STALE_IMPORTER.format(
                sites=", ".join(
                    f"{entry['path']}:{entry['line']}"
                    for entry in delta["stale_importers"]
                )
            )
        )
    # The renamed symbol is "fresh" to the delta, so a twin that already
    # existed before the edit is reported beside it; the edit introduced no
    # duplicate, only a new name for one half of an old pair.
    expected_new = {new for _old, new in expectation.renames}
    introduced = [
        d
        for d in delta["new_duplicates"]
        if d["qualified_name"] not in expected_new
        and not any(
            d["qualified_name"].startswith(new + cs.SEPARATOR_DOT)
            for new in expected_new
        )
    ]
    if expectation.no_new_duplicate and introduced:
        failures.append(
            cs.CONTRACT_NEW_DUPLICATE.format(
                pairs=", ".join(
                    f"{d['qualified_name']} = {d['original']['qualified_name']}"
                    for d in introduced
                )
            )
        )
    return failures


def verify(
    expectation: Expectation,
    delta: StructuralDelta,
    rewritten: Iterable[tuple[str, str | None]] = (),
    parse_failures: Iterable[str] = (),
    *,
    verified_added: Iterable[str] = (),
) -> Verdict:
    """Pass or fail the delta against the expectation, with reasons.

    `rewritten` lists the sites the operation rewrote as `(path:line,
    resolution)`, or `(path:line:col, resolution)` for a signature change,
    whose per-site checks key on the column; `parse_failures` the files the
    transaction found not to
    parse (the transaction refuses those itself, so a caller normally
    passes none, but the contract states the rule in one place).
    """
    rewritten = list(rewritten)
    failures = [
        *_check_symbols(expectation, delta, verified_added),
        *_check_callers(expectation, delta),
        *_check_sites_mapped(expectation, delta, {key for key, _r in rewritten}),
        *_check_rewrites(expectation, rewritten),
        *_check_structure(expectation, delta),
    ]
    broken = sorted(set(parse_failures))
    if broken:
        failures.append(cs.CONTRACT_PARSE_FAILED.format(files=", ".join(broken)))
    return Verdict(
        ok=not failures,
        failures=tuple(failures),
        affected_tests=tuple(delta["tests_reaching"]),
        delta=delta,
    )


def measure(
    fetch_all: QueryFn,
    project_name: str,
    repo_root: Path,
    files: Iterable[str],
    reingest: Reingest,
    declared_renames: Iterable[tuple[str, str]] = (),
    reshaped_renames: Iterable[tuple[str, str]] = (),
) -> StructuralDelta:
    """The delta of files an operation just wrote, through the re-ingest.

    `declared_renames` are the pairs the operation APPLIED. The delta infers
    renames from the snapshots, which cannot be done for an empty container
    (no fingerprint, no members, and the name is what changed), so an
    operation that knows says so rather than leaving it to a guess.
    `reshaped_renames` are those whose body the operation also rewrote, so
    the snapshots cannot pair them by shape either.
    """
    paths = sorted(set(files))
    return observe(
        fetch_all,
        project_name,
        paths,
        lambda: reingest(paths),
        repo_root=repo_root,
        declared_renames=frozenset(declared_renames),
        reshaped_renames=frozenset(reshaped_renames),
    )
