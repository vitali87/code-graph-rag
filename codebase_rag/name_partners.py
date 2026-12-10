"""Which unchanged files a sync re-parses because their names move with the
files it edits, adds or deletes.

A definition registers under its natural qualified name unless another
already holds it, and then under its `@line` variant, so two files whose
definitions share a natural name are named against each other. `Core.cs`'s
`namespace Util { class Helper }` is `proj.Core.Util.Helper`, the name
`func Helper` of `Core/Util.go` derives too; `(T).M` of `Core/methods.go`
is `proj.Core.Util.T.M`, under the file declaring `T`, as is `func M` of
`Core/Util/T.go`. A fresh index registers in walk order, receiver methods
after every function and type, and whichever comes first keeps the plain
name.

A sync holds the names the files it leaves alone keep
(`NamePartners.held`), so a definition it re-parses meets them
as a fresh index does. A held name cannot move, though, so a file whose
name the run's edits can move re-parses with them, in walk order:

- one with a stored definition sharing its natural name with a stored
  definition of a file the run edits, deletes or renames the module of:
  the name it lost or took may come back (`partners`);
- one holding a name a definition of an edited or added file now takes
  (`GraphUpdater._probe_held_names`): its holder may be walked after that
  file, and then has to give the name up. Which names a file declares now is
  known only once its definitions are registered, so those files register
  first in a throwaway registry holding the same names, before the run
  writes anything, and only the files with another file's stored name under
  their module, the only place one of theirs can land.

Neither can move another file's name in turn: the holder re-parses
unchanged, and its other names sit beside the stored ones they always did.
"""

from bisect import bisect_left
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from . import constants as cs
from .types_defs import PropertyDict, PropertyValue, ResultRow
from .utils.path_utils import base_module_qn
from .utils.qn_markers import natural_qn


def _under(ordered: Sequence[str], prefix: str) -> Iterator[str]:
    # The entries of the sorted `ordered` that start with `prefix`.
    index = bisect_left(ordered, prefix)
    while index < len(ordered) and ordered[index].startswith(prefix):
        yield ordered[index]
        index += 1


class DiscardingIngestor:
    """A sink that keeps nothing, for a definition pass whose only output
    is the registry it fills."""

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        return None

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        return None

    def flush_all(self) -> None:
        return None


@dataclass
class NamePartners:
    """One sync's walked files, the files it edits, adds, deletes or renames
    the module of (`touched`), and the definitions the graph stores for them
    by qualified name and path, read before any of them is deleted.

    `entangled` collects both sides of every pair found.
    """

    project_name: str
    keys: Collection[str]
    rows: Sequence[ResultRow]
    touched: frozenset[str]
    entangled: set[str] = field(default_factory=set)
    _by_natural: dict[str, set[str]] | None = field(
        default=None, init=False, repr=False
    )
    _touched_by_natural: dict[str, set[str]] = field(
        default_factory=dict, init=False, repr=False
    )
    _naturals: list[str] = field(default_factory=list, init=False, repr=False)

    def _index(self) -> dict[str, set[str]]:
        # The unchanged walked files' stored names, by natural name.
        if self._by_natural is None:
            walked = set(self.keys) - self.touched
            self._by_natural = {}
            for row in self.rows:
                qn = row.get(cs.KEY_QUALIFIED_NAME)
                path = row.get(cs.KEY_PATH)
                if not isinstance(qn, str) or not isinstance(path, str):
                    continue
                if path in self.touched:
                    self._touched_by_natural.setdefault(natural_qn(qn), set()).add(path)
                elif path in walked:
                    self._by_natural.setdefault(natural_qn(qn), set()).add(path)
            self._naturals = sorted(self._by_natural)
        return self._by_natural

    def partners(self) -> set[str]:
        """The unchanged files with a stored definition sharing its natural
        name with a stored definition of a touched file."""
        by_natural = self._index()
        found: set[str] = set()
        for natural, sources in self._touched_by_natural.items():
            self._pair(sources, by_natural.get(natural, set()), found)
        return found

    def to_probe(self, keys: Iterable[str]) -> list[str]:
        """The touched files at `keys` with another file's stored name under
        their module: only there can a name one of theirs takes be held."""
        self._index()
        return [
            key
            for key in keys
            if key in self.touched
            and next(
                _under(
                    self._naturals,
                    f"{base_module_qn(Path(key), self.project_name)}{cs.SEPARATOR_DOT}",
                ),
                None,
            )
            is not None
        ]

    def held(self, reparsed: Collection[str]) -> frozenset[str]:
        """The stored names of the walked files outside `reparsed`."""
        walked = set(self.keys)
        return frozenset(
            qn
            for row in self.rows
            if isinstance(qn := row.get(cs.KEY_QUALIFIED_NAME), str)
            and isinstance(path := row.get(cs.KEY_PATH), str)
            and path in walked
            and path not in reparsed
        )

    def holders(self, taken: Iterable[str], probed: Collection[str]) -> set[str]:
        """The unchanged files holding a name in `taken`, the held names the
        `probed` files' definitions met."""
        by_natural = self._index()
        found: set[str] = set()
        for natural in taken:
            self._pair(set(probed), by_natural.get(natural, set()), found)
        return found

    def _pair(self, sources: set[str], partners: set[str], found: set[str]) -> None:
        if partners:
            found |= partners
            self.entangled |= sources | partners
