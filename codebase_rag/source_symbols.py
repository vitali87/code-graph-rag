"""Associate source locations with the exact node identities the index emitted."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import NamedTuple

from . import constants as cs
from .services import QueryProtocol
from .types_defs import PropertyValue, ResultValue

_SYMBOLS = """
MATCH (n)
WHERE (n:Module OR n:Function OR n:Method OR n:Class OR n:Type OR n:Interface)
  AND (n.qualified_name = $project_name OR n.qualified_name STARTS WITH $project_prefix)
RETURN labels(n)[0] AS label, n.qualified_name AS qualified_name, n.name AS name,
       n.path AS path, n.start_line AS start_line, n.end_line AS end_line
"""
_CALLABLE = (cs.NodeLabel.FUNCTION, cs.NodeLabel.METHOD)
_MODEL = (cs.NodeLabel.CLASS, cs.NodeLabel.TYPE, cs.NodeLabel.INTERFACE)
_LABELS = frozenset((*_CALLABLE, *_MODEL, cs.NodeLabel.MODULE))


class Symbol(NamedTuple):
    label: str
    qn: str
    name: str
    start: int
    end: int

    def ref(self) -> tuple[str, str, PropertyValue]:
        return self.label, cs.KEY_QUALIFIED_NAME, self.qn


class _Spans:
    """Definitions of one kind, ordered once for all the sites in a file."""

    def __init__(self, symbols: Iterable[Symbol]) -> None:
        self.named: dict[str, list[Symbol]] = defaultdict(list)
        spans: dict[tuple[int, int], Symbol] = {}
        for symbol in symbols:
            self.named[symbol.name].append(symbol)
            spans.setdefault((symbol.start, -symbol.end), symbol)
        self.ordered = [spans[key] for key in sorted(spans)]
        self.starts = [symbol.start for symbol in self.ordered]
        # For each definition the last earlier one that ends after it does.
        self.around: list[int] = []
        for i, symbol in enumerate(self.ordered):
            outer = i - 1
            while outer >= 0 and self.ordered[outer].end <= symbol.end:
                outer = self.around[outer]
            self.around.append(outer)

    def enclosing(self, line: int) -> Iterator[Symbol]:
        """The definitions a line is in, innermost first."""
        i = bisect_right(self.starts, line) - 1
        while i >= 0:
            if self.ordered[i].end >= line:
                yield self.ordered[i]
            i = self.around[i]

    def find(self, name: str, line: int) -> Symbol | None:
        """The one definition of a name, by its line if there are several."""
        matches = self.named.get(name, [])
        if len(matches) > 1:
            matches = [s for s in self.enclosing(line) if s.name == name]
        return matches[0] if len(matches) == 1 else None


class _File:
    def __init__(self, symbols: Iterable[Symbol]) -> None:
        ordered = sorted(symbols, key=lambda s: s.qn)
        self.functions = _Spans(s for s in ordered if s.label in _CALLABLE)
        self.models = _Spans(s for s in ordered if s.label in _MODEL)
        self.modules = [s for s in ordered if s.label == cs.NodeLabel.MODULE]


_NOTHING = _File(())


class SourceSymbols:
    def __init__(self) -> None:
        self._paths: dict[str, set[Symbol]] = defaultdict(set)
        self._files: dict[str, _File] = {}

    def record(
        self, label: str, props: Mapping[str, ResultValue | PropertyValue]
    ) -> None:
        if label not in _LABELS:
            return
        path, qn = props.get(cs.KEY_PATH), props.get(cs.KEY_QUALIFIED_NAME)
        if not isinstance(path, str) or not isinstance(qn, str):
            return
        start, end = props.get(cs.KEY_START_LINE), props.get(cs.KEY_END_LINE)
        self._files.pop(path, None)
        self._paths[path].add(
            Symbol(
                label,
                qn,
                str(props.get(cs.KEY_NAME) or qn.rsplit(".", 1)[-1]),
                start if isinstance(start, int) else 0,
                end if isinstance(end, int) else 0,
            )
        )

    def load(
        self, db: QueryProtocol, project: str, owns: Callable[[str], bool]
    ) -> None:
        """Incremental builds only emit changed definitions. Include survivors."""
        rows = db.fetch_all(
            _SYMBOLS,
            {cs.KEY_PROJECT_NAME: project, cs.KEY_PROJECT_PREFIX: project + "."},
        )
        self._paths.clear()
        self._files.clear()
        for row in rows:
            label = row.get("label")
            qn = row.get(cs.KEY_QUALIFIED_NAME)
            if isinstance(label, str) and isinstance(qn, str) and owns(qn):
                self.record(label, row)

    def _file(self, path: str) -> _File:
        if path not in self._paths:
            return _NOTHING
        if (known := self._files.get(path)) is None:
            known = self._files[path] = _File(self._paths[path])
        return known

    def caller(self, path: str, line: int) -> Symbol | None:
        """The innermost function a line is in, or the module."""
        file = self._file(path)
        if inside := next(file.functions.enclosing(line), None):
            return inside
        return file.modules[0] if len(file.modules) == 1 else None

    def function(self, path: str, name: str, line: int) -> Symbol | None:
        return self._file(path).functions.find(name, line)

    def model(self, path: str, name: str, line: int) -> Symbol | None:
        return self._file(path).models.find(name, line)
