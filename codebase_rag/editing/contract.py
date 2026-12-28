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

import re
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from typing import NamedTuple, Protocol

from loguru import logger

from .. import constants as cs
from ..edge_resolution import unique_name
from ..graph_query import QueryFn
from ..structural_delta import Snapshot, StructuralDelta, TestReach, observe
from ..types_defs import ReingestReport
from .transaction import (
    TransactionConflict,
    TransactionOutcome,
    entry_files,
    load_history,
    undo_transaction,
)

Reingest = Callable[[list[str]], ReingestReport]


class RewrittenSite(NamedTuple):
    key: str
    resolution: str | None
    candidates: int | None = None
    heuristic_kind: str | None = None


type _Rewrite = tuple[str, str | None] | RewrittenSite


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
    unique_heuristic_allowed: bool = False
    # For `replace_symbol`: callers whose own `arity_findings` are checked
    # (the replaced definition and its nested functions), ignoring unrelated
    # pre-existing findings elsewhere in the file.
    affected_callers: tuple[str, ...] = ()
    # For `replace_symbol`: `(path, start_line, end_line)` of the replaced
    # definition (including decorators) so module-level decorator call-site
    # findings inside the span are enforced under `strict=True`.
    affected_span: tuple[str, int, int] | None = None
    # For `replace_symbol`: `path:line:col` keys of calls to the replaced
    # target that were ALREADY broken before the edit, so newly broken calls
    # (e.g. removing a parameter default) are rejected without flagging
    # pre-existing faults.
    preexisting_target_arity: frozenset[str] = frozenset()
    # When True, every qualified name in `added` must appear in `delta["symbols"]["added"]`.
    require_added: bool = False
    # When True, any entry in `delta["dangling_importers"]` fails the contract.
    no_dangling_importers: bool = False
    # Overloaded method/function owners whose parameter-type sites this rename
    # actually rewrote (`None` when unconstrained by the caller).
    authorized_sig_owners: frozenset[str] | None = None
    # `(old_qn, global_parent_dotted)` pairs for verifying C# `global::`
    # qualifiers against the renamed type's actual namespace path.
    expected_namespaces: tuple[tuple[str, str], ...] = ()
    # For `change_signature`: post-edit `(path, start_line, start_col, end_line,
    # end_col)` spans of rewritten edits, so nested calls inserted inside a
    # rewritten call's argument list remain in arity scope.
    edited_spans: tuple[tuple[str, int, int, int, int], ...] = ()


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
    pairs: Iterable[tuple[str, str]],
    heuristic_allowed: bool,
    *,
    unique_heuristic_allowed: bool = False,
    authorized_sig_owners: Iterable[str] | None = None,
    expected_namespaces: Mapping[str, str] | None = None,
) -> Expectation:
    return Expectation(
        operation="rename",
        renames=tuple(sorted(set(pairs))),
        heuristic_allowed=heuristic_allowed,
        unique_heuristic_allowed=unique_heuristic_allowed,
        authorized_sig_owners=(
            None if authorized_sig_owners is None else frozenset(authorized_sig_owners)
        ),
        expected_namespaces=(
            tuple(sorted(expected_namespaces.items())) if expected_namespaces else ()
        ),
    )


def change_signature_expectation(
    unmapped: Iterable[str],
    heuristic_allowed: bool = False,
    renames: Iterable[tuple[str, str]] = (),
    *,
    affected_callers: Iterable[str] = (),
    edited_spans: Iterable[tuple[str, int, int, int, int]] = (),
) -> Expectation:
    return Expectation(
        operation=cs.CONTRACT_OP_CHANGE_SIGNATURE,
        renames=tuple(sorted(set(renames))),
        unmapped=tuple(sorted(set(unmapped))),
        # A parameter added with a default changes no caller count.
        caller_count_unchanged=True,
        heuristic_allowed=heuristic_allowed,
        affected_callers=tuple(sorted(set(affected_callers))),
        edited_spans=tuple(edited_spans),
    )


def move_expectation(old_qn: str, new_qn: str) -> Expectation:
    return Expectation(
        operation="move",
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


_SIG_TOKEN = re.compile(r"\w+|\W+")
_QUAL_SEPARATORS = frozenset({".", "::"})


def _matching_close_paren(qn: str, start: int) -> int:
    depth = 0
    for idx in range(start, len(qn)):
        ch = qn[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _split_signature_qn(qn: str) -> tuple[str, str, str] | None:
    """Split `<head>(<param_types>)<tail>` around the method signature paren group.

    Skips parenthesized path segments such as Next.js route groups (`app.(auth).page`)
    where `(` starts a dotted segment rather than attaching to a method name.
    """
    pos = 0
    while (start := qn.find("(", pos)) != -1:
        end = _matching_close_paren(qn, start)
        if end == -1:
            return None
        if start > 0 and qn[start - 1] != cs.SEPARATOR_DOT:
            return qn[:start], qn[start : end + 1], qn[end + 1 :]
        pos = end + 1
    return None


def has_signature_qn(qn: str) -> bool:
    """True when `qn` carries a method signature paren group (not a route segment)."""
    return _split_signature_qn(qn) is not None


def _qualifier_before(tokens: list[str], idx: int) -> tuple[bool, tuple[str, ...]]:
    """`(is_global, qualifier_segments)` directly preceding `tokens[idx]`."""
    parts: list[str] = []
    seps: list[str] = []
    pos = idx - 1
    while pos >= 1 and (sep := tokens[pos].strip()) in _QUAL_SEPARATORS:
        prev = tokens[pos - 1]
        if not prev.isidentifier():
            break
        parts.append(prev)
        seps.append(sep)
        pos -= 2
    parts.reverse()
    seps.reverse()
    is_global = bool(
        parts and parts[0] == "global" and seps[0] == cs.SEPARATOR_DOUBLE_COLON
    )
    if is_global:
        parts.pop(0)
    return is_global, tuple(parts)


_QualifierParent = tuple[tuple[str, ...], tuple[str, ...] | None]


def _expected_type_qualifiers(
    expected: Iterable[tuple[str, str]],
    expected_namespaces: Mapping[str, str] | None = None,
) -> dict[tuple[str, str], list[_QualifierParent]]:
    quals: dict[tuple[str, str], list[_QualifierParent]] = {}
    for eo, en in expected:
        old_parts = eo.split(cs.SEPARATOR_DOT)
        new_parts = en.split(cs.SEPARATOR_DOT)
        old_leaf, new_leaf = old_parts[-1], new_parts[-1]
        if old_leaf and new_leaf and old_leaf != new_leaf:
            ns_parts: tuple[str, ...] | None = None
            if expected_namespaces is not None and eo in expected_namespaces:
                ns = expected_namespaces[eo]
                ns_parts = tuple(ns.split(cs.SEPARATOR_DOT)) if ns else ()
            quals.setdefault((old_leaf, new_leaf), []).append(
                (tuple(old_parts[:-1]), ns_parts)
            )
    return quals


def _global_parent_matches(
    qual: tuple[str, ...], parent: tuple[str, ...], ns_parts: tuple[str, ...] | None
) -> bool:
    if ns_parts is not None:
        return ns_parts == qual
    if not qual:
        return len(parent) <= 2
    width = len(qual)
    return (
        parent == qual
        or parent[1:] == qual
        or (len(parent) == width + 2 and parent[-width:] == qual)
    )


def _qualifier_matches(
    qual_info: tuple[bool, tuple[str, ...]],
    allowed_parents: list[_QualifierParent],
) -> bool:
    is_global, qual = qual_info
    if is_global:
        return any(
            _global_parent_matches(qual, parent, ns_parts)
            for parent, ns_parts in allowed_parents
        )
    if not qual:
        return True
    width = len(qual)
    return any(
        len(parent) >= width and parent[-width:] == qual
        for parent, _ns in allowed_parents
    )


def _rewrite_sig_head(head: str, expected_list: tuple[tuple[str, str], ...]) -> str:
    for eo, en in expected_list:
        if head == eo:
            return en
        prefix = eo + cs.SEPARATOR_DOT
        if head.startswith(prefix):
            return en + head[len(eo) :]
    return head


def rewrite_signature_qn_from_params(
    qn: str,
    expected: Iterable[tuple[str, str]],
    after_params: Iterable[str],
    *,
    expected_namespaces: Mapping[str, str] | None = None,
) -> str | None:
    """Rewrite an overloaded signature QN from its patched declared parameter types.

    When a method mixes distinct types sharing a leaf name (e.g.
    `void M(Shop.Order a, Order b)`), the patched parameter list tells which
    slots actually changed so unpatched `Order` stays `Order`. Returns `None`
    when `after_params` does not carry an authorized rename of `qn`.
    """
    parts = _split_signature_qn(qn)
    if parts is None:
        return None
    head, old_sig, tail = parts
    expected_list = tuple(expected)
    new_head = _rewrite_sig_head(head, expected_list)
    new_sig = (
        f"{cs.CHAR_PAREN_OPEN}"
        f"{cs.SEPARATOR_COMMA_SPACE.join(after_params)}"
        f"{cs.CHAR_PAREN_CLOSE}"
    )
    if new_sig != old_sig:
        quals = _expected_type_qualifiers(expected_list, expected_namespaces)
        if not quals or not _signature_carries_rename(old_sig, new_sig, quals):
            return None
    return new_head + new_sig + tail


def rewrite_signature_qn(
    qn: str,
    expected: Iterable[tuple[str, str]],
    *,
    expected_namespaces: Mapping[str, str] | None = None,
) -> str:
    """Apply `expected` type renames to an overloaded signature QN's head and params."""
    parts = _split_signature_qn(qn)
    if parts is None:
        return qn
    head, sig, tail = parts
    expected_list = tuple(expected)
    head = _rewrite_sig_head(head, expected_list)
    quals = _expected_type_qualifiers(expected_list, expected_namespaces)
    by_old: dict[str, tuple[str, list[_QualifierParent]]] = {}
    for (old_leaf, new_leaf), parents in quals.items():
        if old_leaf not in by_old:
            by_old[old_leaf] = (new_leaf, parents)
    tokens = _SIG_TOKEN.findall(sig)
    out = list(tokens)
    for idx, tok in enumerate(tokens):
        if (entry := by_old.get(tok)) is None:
            continue
        new_leaf, parents = entry
        if _qualifier_matches(_qualifier_before(tokens, idx), parents):
            out[idx] = new_leaf
    return head + "".join(out) + tail


def _signature_carries_rename(
    old_sig: str,
    new_sig: str,
    expected_quals: dict[tuple[str, str], list[_QualifierParent]],
) -> bool:
    old_tokens = _SIG_TOKEN.findall(old_sig)
    new_tokens = _SIG_TOKEN.findall(new_sig)
    if len(old_tokens) != len(new_tokens):
        return False
    changed = False
    for idx, (old_tok, new_tok) in enumerate(zip(old_tokens, new_tokens, strict=True)):
        if old_tok == new_tok:
            continue
        parents = expected_quals.get((old_tok, new_tok))
        if parents is None or not _qualifier_matches(
            _qualifier_before(old_tokens, idx), parents
        ):
            return False
        changed = True
    return changed


def _carried_by_signature_type(pair: tuple[str, str], expectation: Expectation) -> bool:
    """Is this rename only an overloaded method's parameter-type QN updating
    because one of its parameter types was renamed (issue #2651)?"""
    old_parts = _split_signature_qn(pair[0])
    new_parts = _split_signature_qn(pair[1])
    if old_parts is None or new_parts is None:
        return False
    old_head, old_sig, old_tail = old_parts
    new_head, new_sig, new_tail = new_parts
    if expectation.authorized_sig_owners is not None:
        owner_qn = old_head + old_sig
        if (
            pair[0] not in expectation.authorized_sig_owners
            and owner_qn not in expectation.authorized_sig_owners
        ):
            return False
    if not _renumbered((old_head, new_head), expectation.renames):
        return False
    if old_tail != new_tail and not (
        old_tail.startswith(cs.SEPARATOR_DOT)
        and new_tail.startswith(cs.SEPARATOR_DOT)
        and _renumbered(("_" + old_tail, "_" + new_tail), ())
    ):
        return False
    ns_map = (
        dict(expectation.expected_namespaces)
        if expectation.expected_namespaces
        else None
    )
    expected_quals = _expected_type_qualifiers(expectation.renames, ns_map)
    return bool(expected_quals) and _signature_carries_rename(
        old_sig, new_sig, expected_quals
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
        and not _carried_by_signature_type(pair, expectation)
    )
    if expectation.no_unexpected_rename and unexpected_renames:
        failures.append(
            "unexpected rename: {pairs}".format(
                pairs=", ".join(f"{old} -> {new}" for old, new in unexpected_renames)
            )
        )
    unexpected_added = sorted(set(symbols["added"]) - set(expectation.added))
    unexpected_removed = sorted(set(symbols["removed"]) - set(expectation.removed))
    if missing_added := _missing_expected_added(
        expectation, symbols["added"], verified_added
    ):
        failures.append(
            "expected added symbol(s) missing from graph: {names}".format(
                names=", ".join(missing_added)
            )
        )
    if expectation.symbol_count_unchanged and (unexpected_added or unexpected_removed):
        failures.append(
            "symbol set changed: added {added}; removed {removed}".format(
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
            "dangling importers: {sites}".format(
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


def _in_edited_spans(
    site: Mapping[str, object],
    spans: tuple[tuple[str, int, int, int, int], ...],
) -> bool:
    if not spans:
        return False
    path = site.get(cs.KEY_PATH)
    line = site.get(cs.KEY_LINE)
    if not isinstance(path, str) or not isinstance(line, int) or isinstance(line, bool):
        return False
    col = site.get(cs.KEY_COL)
    has_col = isinstance(col, int) and not isinstance(col, bool)
    for span_path, start_line, start_col, end_line, end_col in spans:
        if span_path != path:
            continue
        if has_col:
            if (start_line, start_col) <= (line, col) < (end_line, end_col):
                return True
        elif start_line <= line <= end_line:
            return True
    return False


def _arity_site_in_scope(
    expectation: Expectation,
    site: Mapping[str, object],
    affected_callers: tuple[str, ...],
) -> bool:
    if expectation.operation == cs.CONTRACT_OP_CHANGE_SIGNATURE:
        # A changed declaration affects its callers; explicit body
        # replacements also affect calls inside the changed definition,
        # and mapped arguments can introduce calls inside a rewritten call.
        # A separate call elsewhere in a caller file is not any of those.
        if not affected_callers or _in_edited_spans(site, expectation.edited_spans):
            return True
        return any(
            isinstance(owner, str) and _in_affected_callers(owner, affected_callers)
            for owner in (site.get("caller"), site.get("callee"))
        )
    if expectation.operation != cs.CONTRACT_OP_REPLACE_SYMBOL:
        return True
    caller = site.get("caller")
    if isinstance(caller, str) and _in_affected_callers(caller, affected_callers):
        return True
    if _in_affected_span(site, expectation.affected_span):
        return True
    callee = site.get("callee")
    return (
        isinstance(callee, str)
        and _in_affected_callers(callee, affected_callers)
        and _call_key(site) not in expectation.preexisting_target_arity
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
    bad = [
        fault
        for change in delta["signature_changes"]
        for site in change["sites"]
        if (fault := _changed_site_fault(site, unmapped, rewritten))
    ]
    affected_callers = (
        _replace_affected_callers(expectation, delta)
        if expectation.operation == cs.CONTRACT_OP_REPLACE_SYMBOL
        else expectation.affected_callers
    )
    for site in delta["arity_findings"]:
        if not _arity_site_in_scope(expectation, site, affected_callers):
            continue
        key = _call_key(site)
        if key not in unmapped:
            bad.append(f"{key} ({site['verdict']})")
    if bad:
        return [cs.CONTRACT_SITES_UNMAPPED.format(sites=", ".join(sorted(set(bad))))]
    return []


def _check_rewrites(
    expectation: Expectation, rewritten: Iterable[RewrittenSite]
) -> list[str]:
    """No site resolved by guesswork was rewritten without leave."""
    if expectation.heuristic_allowed:
        return []
    guessed = sorted(
        {
            site.key
            for site in rewritten
            if site.resolution in _AMBIGUOUS
            and not (
                expectation.unique_heuristic_allowed
                and unique_name(site.resolution, site.candidates, site.heuristic_kind)
            )
        }
    )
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
    rewritten: Iterable[_Rewrite] = (),
    parse_failures: Iterable[str] = (),
    *,
    verified_added: Iterable[str] = (),
) -> Verdict:
    """Pass or fail the delta against the expectation, with reasons.

    `rewritten` lists the sites the operation rewrote as `RewrittenSite` (when
    the resolver's candidate count matters), or `(path:line,
    resolution)`, or `(path:line:col, resolution)` for a signature change,
    whose per-site checks key on the column; `parse_failures` the files the
    transaction found not to
    parse (the transaction refuses those itself, so a caller normally
    passes none, but the contract states the rule in one place).
    """
    sites = [
        s if isinstance(s, RewrittenSite) else RewrittenSite(*s) for s in rewritten
    ]
    failures = [
        *_check_symbols(expectation, delta, verified_added),
        *_check_callers(expectation, delta),
        *_check_sites_mapped(expectation, delta, {s.key for s in sites}),
        *_check_rewrites(expectation, sites),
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


class RenameHints(NamedTuple):
    """Explicit rename pairs supplied to `measure_transaction`."""

    declared: Iterable[tuple[str, str]] = ()
    reshaped: Iterable[tuple[str, str]] = ()


def _transaction_base_source(
    repo_root: Path, transaction_id: str
) -> Callable[[str], bytes | None] | None:
    """Read pre-edit file bytes recorded for `transaction_id`, falling back to
    current disk bytes for untouched paths."""
    if not transaction_id:
        return None
    for entry in reversed(load_history(repo_root)):
        if str(entry.get(cs.EDIT_KEY_ID, "")) != transaction_id:
            continue
        bases = {staged.path: staged.before for staged in entry_files(entry)}

        def _read_before(rel_path: str) -> bytes | None:
            if rel_path in bases:
                return bases[rel_path]
            target = repo_root / rel_path
            try:
                return target.read_bytes() if target.is_file() else None
            except OSError:
                return None

        return _read_before
    return None


_ACTIVE_TRANSACTION_ID: ContextVar[str] = ContextVar(
    "_active_transaction_id", default=""
)


@contextmanager
def measuring_transaction(transaction_id: str) -> Generator[None]:
    """Bind `transaction_id` so `measure` reads its recorded pre-edit baseline."""
    token = _ACTIVE_TRANSACTION_ID.set(transaction_id)
    try:
        yield
    finally:
        _ACTIVE_TRANSACTION_ID.reset(token)


def measure(
    fetch_all: QueryFn,
    project_name: str,
    repo_root: Path,
    files: Iterable[str],
    reingest: Reingest,
    declared_renames: Iterable[tuple[str, str]] = (),
    reshaped_renames: Iterable[tuple[str, str]] = (),
    *,
    snapshot_observer: Callable[[Snapshot, Snapshot], None] | None = None,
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
    tx_id = _ACTIVE_TRANSACTION_ID.get()
    return observe(
        fetch_all,
        project_name,
        paths,
        lambda: reingest(paths),
        repo_root=repo_root,
        declared_renames=frozenset(declared_renames),
        reshaped_renames=frozenset(reshaped_renames),
        base_source=_transaction_base_source(repo_root, tx_id) if tx_id else None,
        include_generated=True,
        snapshot_observer=snapshot_observer,
    )


def measure_transaction(
    fetch_all: QueryFn,
    project_name: str,
    repo_root: Path,
    files: Iterable[str],
    reingest: Reingest,
    transaction_id: str,
    renames: RenameHints | None = None,
) -> StructuralDelta:
    """`measure` with pre-edit baseline bytes loaded from `transaction_id`."""
    declared = renames.declared if renames is not None else ()
    reshaped = renames.reshaped if renames is not None else ()
    with measuring_transaction(transaction_id):
        return measure(
            fetch_all,
            project_name,
            repo_root,
            files,
            reingest,
            declared_renames=declared,
            reshaped_renames=reshaped,
        )


class MeasureFn(Protocol):
    def __call__(
        self,
        fetch_all: QueryFn,
        project_name: str,
        repo_root: Path,
        files: Iterable[str],
        reingest: Reingest,
        declared_renames: Iterable[tuple[str, str]] = (),
        reshaped_renames: Iterable[tuple[str, str]] = (),
    ) -> StructuralDelta: ...


class VerifyFn(Protocol):
    def __call__(
        self,
        expectation: Expectation,
        delta: StructuralDelta,
        rewritten: Iterable[_Rewrite] = (),
        parse_failures: Iterable[str] = (),
        *,
        verified_added: Iterable[str] = (),
    ) -> Verdict: ...


class PostconditionOutcome(NamedTuple):
    """Decision from measuring, verifying, and optionally rolling back an edit."""

    applied: bool
    message: str
    verdict: Verdict | None
    graph_incomplete: bool = False
    undone: bool | None = None
    rollback_failed: bool = False
    verified_added: tuple[str, ...] = ()


class PostconditionMessages(NamedTuple):
    """Message templates for the outcomes of `enforce_postcondition`."""

    contract_failed: str
    contract_unmeasured: str
    rollback_unmeasured: str
    rollback_refused: str = cs.EDIT_ROLLBACK_REFUSED
    rollback_failed: str | None = None


class PreparedMeasurement(NamedTuple):
    """Expectation and rename hints computed inside the measurement guard."""

    expectation: Expectation
    declared_renames: Iterable[tuple[str, str]] = ()
    reshaped_renames: Iterable[tuple[str, str]] = ()


class PostconditionHooks(NamedTuple):
    """Optional operation-specific callbacks and test seams for enforcement."""

    prepare: Callable[[], PreparedMeasurement] | None = None
    after_measure: Callable[[], tuple[str, ...]] | None = None
    on_unmeasured: Callable[[Exception, bool], PostconditionOutcome] | None = None
    on_rollback_refused: (
        Callable[[str, str, bool, Verdict], PostconditionOutcome] | None
    ) = None
    measure_fn: MeasureFn | None = None
    verify_fn: VerifyFn | None = None
    undo_fn: Callable[[Path, str], TransactionOutcome | None] | None = None


class PostconditionContext(NamedTuple):
    """Inputs for measuring, verifying, and rolling back a committed edit."""

    files: tuple[str, ...]
    transaction_id: str
    message: str
    fetch_all: QueryFn
    project: str
    repo_root: Path
    reingest: Reingest
    messages: PostconditionMessages
    expectation: Expectation | None = None
    rewritten: Iterable[_Rewrite] = ()
    declared_renames: Iterable[tuple[str, str]] = ()
    reshaped_renames: Iterable[tuple[str, str]] = ()
    strict: bool = True
    use_transaction_baseline: bool = True
    rollback_refused_applied: bool = False
    rollback_refused_marks_failed: bool = False
    rollback_reingest: Reingest | None = None


def reingest_after_rollback(
    reingest: Reingest,
    files: tuple[str, ...],
    reasons: str,
    verdict: Verdict | None,
    *,
    success_message: str,
    unmeasured_template: str,
) -> PostconditionOutcome:
    """Re-ingest restored files after undo, reporting partial-graph errors."""
    try:
        reingest(list(files))
    # The files are restored; the graph may have lost the subtree the
    # re-ingest deleted before failing. Say so, never raise.
    except Exception as error:  # noqa: BLE001
        message = unmeasured_template.format(reasons=reasons, error=error)
        logger.warning(message)
        return PostconditionOutcome(
            applied=False,
            message=message,
            verdict=verdict,
            graph_incomplete=True,
            undone=True,
        )
    return PostconditionOutcome(
        applied=False,
        message=success_message,
        verdict=verdict,
        undone=True,
    )


def _run_measure(
    ctx: PostconditionContext,
    declared: Iterable[tuple[str, str]],
    reshaped: Iterable[tuple[str, str]],
    measure_fn: MeasureFn,
) -> StructuralDelta:
    declared_tuple = tuple(declared)
    reshaped_tuple = tuple(reshaped)
    baseline = (
        measuring_transaction(ctx.transaction_id)
        if ctx.use_transaction_baseline
        else nullcontext()
    )
    with baseline:
        if reshaped_tuple:
            return measure_fn(
                ctx.fetch_all,
                ctx.project,
                ctx.repo_root,
                ctx.files,
                ctx.reingest,
                declared_renames=declared_tuple,
                reshaped_renames=reshaped_tuple,
            )
        if declared_tuple:
            return measure_fn(
                ctx.fetch_all,
                ctx.project,
                ctx.repo_root,
                ctx.files,
                ctx.reingest,
                declared_renames=declared_tuple,
            )
        return measure_fn(
            ctx.fetch_all, ctx.project, ctx.repo_root, ctx.files, ctx.reingest
        )


def _run_verify(
    verify_fn: VerifyFn,
    expectation: Expectation,
    delta: StructuralDelta,
    rewritten: Iterable[_Rewrite],
    verified_added: tuple[str, ...],
) -> Verdict:
    if verified_added:
        return verify_fn(
            expectation, delta, rewritten=rewritten, verified_added=verified_added
        )
    rewritten_list = list(rewritten)
    if rewritten_list:
        return verify_fn(expectation, delta, rewritten=rewritten_list)
    return verify_fn(expectation, delta)


def _unmeasured_outcome(
    ctx: PostconditionContext,
    hooks: PostconditionHooks,
    error: Exception,
    *,
    post_write: bool = False,
) -> PostconditionOutcome:
    if hooks.on_unmeasured is not None:
        return hooks.on_unmeasured(error, post_write)
    # Lazy import keeps `codebase_rag.graph_updater` (and `parsers`) out of CLI startup.
    from ..graph_updater import ReingestAborted

    message = ctx.messages.contract_unmeasured.format(error=error)
    logger.warning(message)
    # `reingest` rejects bad paths with `ValueError` and converts every
    # prologue failure to `ReingestAborted` before writing, so those two
    # mean the graph was never touched.
    return PostconditionOutcome(
        applied=True,
        message=message,
        verdict=None,
        graph_incomplete=not isinstance(error, ValueError | ReingestAborted),
    )


def _rollback_refused_outcome(
    ctx: PostconditionContext,
    hooks: PostconditionHooks,
    reasons: str,
    error_text: str,
    *,
    is_conflict: bool,
    verdict: Verdict,
) -> PostconditionOutcome:
    if hooks.on_rollback_refused is not None:
        return hooks.on_rollback_refused(reasons, error_text, is_conflict, verdict)
    return PostconditionOutcome(
        applied=ctx.rollback_refused_applied,
        message=ctx.messages.rollback_refused.format(reasons=reasons, error=error_text),
        verdict=verdict,
        undone=False,
        rollback_failed=ctx.rollback_refused_marks_failed,
    )


def _rollback_after_failure(
    ctx: PostconditionContext,
    hooks: PostconditionHooks,
    verdict: Verdict,
) -> PostconditionOutcome:
    reasons = "; ".join(verdict.failures)
    undo_fn = hooks.undo_fn or undo_transaction
    try:
        # This operation's own transaction, never whatever is newest: a later
        # edit stacked on it refuses the rollback instead.
        outcome = undo_fn(ctx.repo_root, ctx.transaction_id)
    except TransactionConflict as conflict:
        logger.warning(str(conflict))
        return _rollback_refused_outcome(
            ctx, hooks, reasons, str(conflict), is_conflict=True, verdict=verdict
        )
    except Exception as error:  # noqa: BLE001
        if ctx.messages.rollback_failed is None:
            raise
        message = ctx.messages.rollback_failed.format(reasons=reasons, error=error)
        logger.warning(message)
        return PostconditionOutcome(
            applied=True,
            message=message,
            verdict=verdict,
            graph_incomplete=True,
            undone=False,
        )
    if outcome is not None and not outcome.applied:
        return _rollback_refused_outcome(
            ctx,
            hooks,
            reasons,
            outcome.message,
            is_conflict=False,
            verdict=verdict,
        )
    return reingest_after_rollback(
        ctx.rollback_reingest or ctx.reingest,
        ctx.files,
        reasons,
        verdict,
        success_message=ctx.messages.contract_failed.format(reasons=reasons),
        unmeasured_template=ctx.messages.rollback_unmeasured,
    )


def _prepare_measurement(
    ctx: PostconditionContext, hooks: PostconditionHooks
) -> PreparedMeasurement:
    if hooks.prepare is not None:
        return hooks.prepare()
    if ctx.expectation is None:
        raise ValueError("expectation is required when hooks.prepare is omitted")
    return PreparedMeasurement(
        ctx.expectation, ctx.declared_renames, ctx.reshaped_renames
    )


def enforce_postcondition(
    ctx: PostconditionContext,
    hooks: PostconditionHooks | None = None,
) -> PostconditionOutcome:
    """Measure a committed edit, verify its contract, and undo on failure."""
    active_hooks = hooks or PostconditionHooks()
    measure_fn = active_hooks.measure_fn or measure
    verify_fn = active_hooks.verify_fn or verify
    try:
        prepared = _prepare_measurement(ctx, active_hooks)
        delta = _run_measure(
            ctx, prepared.declared_renames, prepared.reshaped_renames, measure_fn
        )
    # The edit has landed; a graph that cannot be measured is reported, never
    # raised past the committed edit.
    except Exception as error:  # noqa: BLE001
        return _unmeasured_outcome(ctx, active_hooks, error, post_write=False)
    verified_added: tuple[str, ...] = ()
    if active_hooks.after_measure is not None:
        try:
            verified_added = active_hooks.after_measure()
        except Exception as error:  # noqa: BLE001
            return _unmeasured_outcome(ctx, active_hooks, error, post_write=True)
    verdict = _run_verify(
        verify_fn, prepared.expectation, delta, ctx.rewritten, verified_added
    )
    if verdict.ok or not ctx.strict:
        return PostconditionOutcome(
            applied=True,
            message=ctx.message,
            verdict=verdict,
            verified_added=verified_added,
        )
    return _rollback_after_failure(ctx, active_hooks, verdict)
