"""What the callable-flow closure reads from the graph, each read once.

The closure (issue #3781) asks the graph, round after round, which files
call into the flow functions it has found, what the edited files' edges
reach, and where a name is defined as a function, method or class. Asked
one lookup at a time, each read the whole of what it filters: its paths and
names select nothing through an index on the embedded store, so a lookup
read every reference edge or every definition of the project, and one sync
of golang/tools after an edit made 7 caller lookups of half a second each
and 53 definition lookups. Nothing writes the graph while the closure
plans, so each table is read whole the first time it is wanted and every
lookup after is answered from it, with what the lookup would have returned.

A read that fails raises and keeps nothing, so the next lookup reads again,
as a failed lookup did before.
"""

from __future__ import annotations

from collections.abc import Callable, Collection

from . import constants as cs
from .types_defs import PropertyDict, ResultRow

Fetch = Callable[[str, PropertyDict], list[ResultRow]]
# A reference edge between two of the project's nodes with a path: the
# caller's path, the target's path and the target's name.
_Edge = tuple[str, str, str | None]


class FlowReads:
    """The closure's graph reads for one plan."""

    __slots__ = ("_fetch", "_params", "_into", "_out_of", "_definitions", "_callables")

    def __init__(self, fetch: Fetch, project_prefix: str) -> None:
        self._fetch = fetch
        self._params: PropertyDict = {cs.KEY_PROJECT_PREFIX: project_prefix}
        # The edges by the target's path, and by the caller's.
        self._into: dict[str, list[_Edge]] | None = None
        self._out_of: dict[str, list[_Edge]] | None = None
        # Each function or method name with the paths defining one.
        self._definitions: dict[str, set[str]] | None = None
        self._callables: frozenset[str] | None = None

    def caller_rows(self, holders: Collection[str]) -> list[ResultRow]:
        """The edges into the files at `holders` from a file outside them,
        each with its caller's path and its target's path and name."""
        into, _out_of = self._edges()
        return [
            {
                cs.KEY_CALLER_PATH: caller,
                cs.KEY_TARGET_PATH: target,
                cs.KEY_TARGET_NAME: name,
            }
            for holder in sorted(set(holders))
            for caller, target, name in into.get(holder, ())
            if caller not in holders
        ]

    def callee_names(self, keys: Collection[str]) -> list[str]:
        """The names of the nodes outside `keys` the files at `keys` hold an
        edge into."""
        _into, out_of = self._edges()
        return sorted(
            {
                name
                for key in set(keys)
                for _caller, target, name in out_of.get(key, ())
                if target not in keys and name
            }
        )

    def callable_names(self, names: Collection[str]) -> set[str]:
        """Each of `names` the project defines a function, method or class
        by."""
        if self._callables is None:
            self._callables = frozenset(
                name
                for row in self._fetch(cs.CYPHER_FLOW_CALLABLES, self._params)
                if isinstance(name := row.get(cs.KEY_NAME), str) and name
            )
        return set(self._callables.intersection(names))

    def definitions(self, names: Collection[str]) -> list[tuple[str, str]]:
        """(path, name) of each function or method named one of `names`."""
        if self._definitions is None:
            found: dict[str, set[str]] = {}
            for row in self._fetch(cs.CYPHER_FLOW_DEFINITIONS, self._params):
                if (
                    isinstance(path := row.get(cs.KEY_PATH), str)
                    and path
                    and isinstance(name := row.get(cs.KEY_NAME), str)
                ):
                    found.setdefault(name, set()).add(path)
            self._definitions = found
        return sorted(
            (path, name)
            for name in set(names)
            for path in self._definitions.get(name, ())
        )

    def _edges(self) -> tuple[dict[str, list[_Edge]], dict[str, list[_Edge]]]:
        if self._into is None or self._out_of is None:
            into: dict[str, list[_Edge]] = {}
            out_of: dict[str, list[_Edge]] = {}
            for row in self._fetch(cs.CYPHER_FLOW_REFERENCE_EDGES, self._params):
                caller = row.get(cs.KEY_CALLER_PATH)
                target = row.get(cs.KEY_TARGET_PATH)
                name = row.get(cs.KEY_TARGET_NAME)
                if not isinstance(caller, str) or not isinstance(target, str):
                    continue
                edge = (caller, target, name if isinstance(name, str) else None)
                into.setdefault(target, []).append(edge)
                out_of.setdefault(caller, []).append(edge)
            self._into, self._out_of = into, out_of
        return self._into, self._out_of
