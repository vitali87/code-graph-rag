"""Associate source locations with the exact node identities the index emitted."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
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


class SourceSymbols:
    def __init__(self) -> None:
        self._paths: dict[str, set[Symbol]] = defaultdict(set)

    def record(
        self, label: str, props: Mapping[str, ResultValue | PropertyValue]
    ) -> None:
        if label not in _LABELS:
            return
        path, qn = props.get(cs.KEY_PATH), props.get(cs.KEY_QUALIFIED_NAME)
        if not isinstance(path, str) or not isinstance(qn, str):
            return
        start, end = props.get(cs.KEY_START_LINE), props.get(cs.KEY_END_LINE)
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
        for row in rows:
            label = row.get("label")
            qn = row.get(cs.KEY_QUALIFIED_NAME)
            if isinstance(label, str) and isinstance(qn, str) and owns(qn):
                self.record(label, row)

    def caller(self, path: str, line: int) -> Symbol | None:
        symbols = self._paths.get(path, set())
        inside = [
            s for s in symbols if s.label in _CALLABLE and s.start <= line <= s.end
        ]
        if inside:
            return min(inside, key=lambda s: (s.end - s.start, s.qn))
        modules = [s for s in symbols if s.label == cs.NodeLabel.MODULE]
        return modules[0] if len(modules) == 1 else None

    def function(self, path: str, name: str, line: int) -> Symbol | None:
        matches = [
            s
            for s in self._paths.get(path, ())
            if s.label in _CALLABLE and s.name == name
        ]
        if len(matches) > 1 and line:
            matches = [s for s in matches if s.start <= line <= s.end]
        return matches[0] if len(matches) == 1 else None

    def model(self, path: str, name: str, line: int) -> Symbol | None:
        matches = [
            s for s in self._paths.get(path, ()) if s.label in _MODEL and s.name == name
        ]
        if len(matches) > 1:
            matches = [s for s in matches if s.start <= line <= s.end]
        return matches[0] if len(matches) == 1 else None
