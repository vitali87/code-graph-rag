"""Which dependents of a re-parsed file a sync may leave alone (issue #2531).

A sync re-parses every file that depends on a changed one, because a change
can move what a dependent binds to. When the changed file's interface
fingerprint (`parsers/interface_fingerprint.py`) is what the graph stored for
it, nothing a dependent resolves against moved: the dependent would bind
exactly as it does now, so its edges into the file are captured and restored
by qualified name instead, the way the edges of every other unchanged file
already are.

That restore is only as good as what it can bring back, so a dependent still
re-parses when one of its edges with the changed file is anything but a
restorable one -- an edge kind the capture leaves behind, an edge from the
changed file into the dependent (its own parse may have written it), or a
target whose qualified name a position may have minted (`f@12`,
`anonymous_3_4`), which an edit above it renames. A caller of a function
invoking a callback must also run again because its walk writes the edge
out of that function. The updater handles failed reads.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

from . import constants as cs
from .types_defs import ResultRow, ResultValue


def stable_interface_modules(
    rows: list[ResultRow],
    fresh: Mapping[str, str],
    longer_projects: Collection[str],
) -> dict[str, str]:
    """{path: module qn} of each file whose stored fingerprint is `fresh[path]`.

    A path with no Module, or with more than one under this project, is not
    stable: there is nothing unambiguous to compare against. A module of a
    longer project (`proj.sub` under `proj`) can share a relative path with
    one of ours, so its rows are dropped first.
    """
    stored: dict[str, list[tuple[str, ResultValue]]] = {}
    for row in rows:
        path = row.get(cs.KEY_PATH)
        qn = row.get(cs.KEY_QUALIFIED_NAME)
        if (
            isinstance(path, str)
            and isinstance(qn, str)
            and not any(_within(qn, project) for project in longer_projects)
        ):
            stored.setdefault(path, []).append(
                (qn, row.get(cs.KEY_INTERFACE_FINGERPRINT))
            )
    return {
        path: modules[0][0]
        for path, modules in stored.items()
        if path in fresh and len(modules) == 1 and modules[0][1] == fresh[path]
    }


def _within(qualified_name: str, project: str) -> bool:
    return qualified_name == project or qualified_name.startswith(
        project + cs.SEPARATOR_DOT
    )


def callers_to_reparse(
    rows: list[ResultRow],
    candidates: set[str],
    modules: Mapping[str, str],
    sources: list[ResultRow],
) -> set[str]:
    """Only a call into the invoking symbol can supply its callback.
    Forwarders and factories are followed by the callable-flow closure.
    An unnamed or position-dependent source cannot be identified safely."""
    invoking: set[str] = set()
    for source in sources:
        path = source.get(cs.KEY_PATH)
        name = source.get(cs.KEY_QUALIFIED_NAME)
        if (
            not isinstance(path, str)
            or not isinstance(name, str)
            or not _position_free(name, modules.get(path))
        ):
            return candidates
        invoking.add(name)
    return {
        caller
        for row in rows
        if isinstance(caller := row.get(cs.KEY_CALLER_PATH), str)
        and caller in candidates
        and not _restorable(row, modules, invoking)
    }


def _restorable(row: ResultRow, modules: Mapping[str, str], invoking: set[str]) -> bool:
    caller_label = row.get(cs.KEY_CALLER_LABEL)
    target_label = row.get(cs.KEY_TARGET_LABEL)
    target_path = row.get(cs.KEY_TARGET_PATH)
    target = row.get(cs.KEY_TARGET_QN)
    return (
        row.get(cs.KEY_INBOUND) is True
        and row.get(cs.KEY_REL) in cs.INTERFACE_RESTORED_RELS
        and isinstance(caller_label, str)
        and cs.NODE_UNIQUE_CONSTRAINTS.get(caller_label) == cs.KEY_QUALIFIED_NAME
        and target_label in cs.INTERFACE_RESTORED_TARGET_LABELS
        and isinstance(target_path, str)
        and isinstance(target, str)
        and target not in invoking
        and _position_free(target, modules.get(target_path))
    )


def _position_free(target_qn: ResultValue, module_qn: str | None) -> bool:
    """Whether a target's name cannot have been minted from its position.

    Every position-derived name cgr mints carries the position as digits
    (`@12`, `@12_5`, `anonymous_3_4`, `lambda_3_4`, `iife_func_3_4`), so a
    name below its module with no digit in it is safe. A digit for any other
    reason (`sha256`) only costs that caller a re-parse.
    """
    if not isinstance(target_qn, str) or module_qn is None:
        return False
    if target_qn == module_qn:
        return True
    head, separator, tail = target_qn.partition(module_qn + cs.SEPARATOR_DOT)
    return (
        not head
        and bool(separator)
        and not any(character.isdigit() for character in tail)
    )
