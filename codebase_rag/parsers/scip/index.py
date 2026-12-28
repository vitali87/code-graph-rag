"""Normalize SCIP document-local symbols and offsets into graph coordinates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from codec import scip_pb2 as pb

from .schema import Point

_LOCAL = "local "
_SEPARATOR = "\0"


def _key(symbol: str, path: str) -> str:
    return path + _SEPARATOR + symbol if symbol.startswith(_LOCAL) else symbol


def is_local(symbol: str) -> bool:
    return _SEPARATOR in symbol


def package(symbol: str) -> str:
    # Spaces in the first four parts of a global moniker are escaped by
    # doubling. A descriptor, including any disambiguators, follows them.
    if is_local(symbol):
        return ""
    parts = symbol.replace("  ", _SEPARATOR).split(" ", 4)
    if len(parts) != 5:
        return ""
    return " ".join(parts[:4]).replace(_SEPARATOR, "  ") + " "


@dataclass
class Symbols:
    files: set[str] = field(default_factory=set)
    definitions: dict[str, set[Point]] = field(default_factory=dict)
    at: dict[Point, set[str]] = field(default_factory=dict)
    owners: dict[str, set[str]] = field(default_factory=dict)
    information: dict[str, pb.SymbolInformation] = field(default_factory=dict)
    enclosing: dict[str, set[Point]] = field(default_factory=dict)
    generated: set[str] = field(default_factory=set)
    external: set[str] = field(default_factory=set)
    packages: set[str] = field(default_factory=set)
    implementations: set[tuple[str, str]] = field(default_factory=set)
    references: set[tuple[str, str]] = field(default_factory=set)

    def outside(self, symbol: str) -> bool:
        if symbol in self.owners or symbol in self.definitions or is_local(symbol):
            return False
        if symbol in self.external:
            return True
        namespace = package(symbol)
        return bool(namespace and self.packages and namespace not in self.packages)

    def unique(self, point: Point) -> str | None:
        symbols = self.at.get(point)
        return next(iter(symbols)) if symbols and len(symbols) == 1 else None


class Positions:
    """Translate source columns into byte offsets for compiler fact readers."""

    def __init__(self, file: str, text: bytes, encoding: int) -> None:
        self.file = file
        self.lines = text.split(b"\n")
        self.encoding = encoding
        self.columns: dict[int, dict[int, int]] = {}

    @classmethod
    def utf16(cls, file: str, text: bytes) -> Positions:
        return cls(file, text, pb.UTF16)

    def _column(self, line: int, col: int) -> int | None:
        raw = self.lines[line]
        if self.encoding in (pb.UTF8, pb.Unspecified) or raw.isascii():
            return col if col <= len(raw) else None
        if line not in self.columns:
            byte = units = 0
            offsets = {0: 0}
            for char in raw.decode():
                units += 2 if self.encoding == pb.UTF16 and ord(char) > 0xFFFF else 1
                byte += len(char.encode())
                offsets[units] = byte
            self.columns[line] = offsets
        return self.columns[line].get(col)

    def start(self, occ: pb.Occurrence, *, enclosing: bool = False) -> Point | None:
        single = occ.single_line_enclosing_range if enclosing else occ.single_line_range
        multi = occ.multi_line_enclosing_range if enclosing else occ.multi_line_range
        numbers: Sequence[int] = occ.enclosing_range if enclosing else occ.range
        if occ.HasField(
            "single_line_enclosing_range" if enclosing else "single_line_range"
        ):
            line, col = single.line, single.start_character
        elif occ.HasField(
            "multi_line_enclosing_range" if enclosing else "multi_line_range"
        ):
            line, col = multi.start_line, multi.start_character
        elif len(numbers) in (3, 4):
            line, col = numbers[0], numbers[1]
        else:
            return None
        return self.point(line, col)

    def point(self, line: int, col: int) -> Point | None:
        if not 0 <= line < len(self.lines) or col < 0:
            return None
        byte = self._column(line, col)
        return Point(self.file, line + 1, byte) if byte is not None else None


def _selected_file(
    doc: pb.Document, sources: Mapping[str, bytes], prefix: str
) -> str | None:
    path = PurePosixPath(prefix, doc.relative_path.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        return None
    file = path.as_posix()
    readable = (pb.Unspecified, pb.UTF8, pb.UTF16, pb.UTF32)
    if file not in sources or doc.position_encoding not in readable:
        return None
    return file


def read_index(data: bytes, sources: Mapping[str, bytes], prefix: str = "") -> Symbols:
    """Read only documents in the caller's selection, never paths from the wire."""
    index = pb.Index.FromString(data)
    result = Symbols(external={s.symbol for s in index.external_symbols if s.symbol})
    for doc in index.documents:
        file = _selected_file(doc, sources, prefix)
        if file is None:
            continue
        result.files.add(file)
        positions = Positions(file, sources[file], doc.position_encoding)
        for info in doc.symbols:
            if info.symbol:
                _read_symbol(info, file, result)
        for occ in doc.occurrences:
            if occ.symbol and (point := positions.start(occ)):
                _read_occurrence(occ, point, positions, result)
    return result


def _read_symbol(info: pb.SymbolInformation, file: str, result: Symbols) -> None:
    key = _key(info.symbol, file)
    result.owners.setdefault(key, set()).add(file)
    result.information[key] = info
    if namespace := package(key):
        result.packages.add(namespace)
    for rel in info.relationships:
        if not rel.symbol:
            continue
        pair = key, _key(rel.symbol, file)
        if rel.is_implementation:
            result.implementations.add(pair)
        if rel.is_reference:
            result.references.add(pair)


def _read_occurrence(
    occ: pb.Occurrence, point: Point, positions: Positions, result: Symbols
) -> None:
    key = _key(occ.symbol, positions.file)
    result.at.setdefault(point, set()).add(key)
    if occ.symbol_roles & pb.Definition:
        result.definitions.setdefault(key, set()).add(point)
        if namespace := package(key):
            result.packages.add(namespace)
        if occ.symbol_roles & pb.Generated:
            result.generated.add(key)
    if enclosing := positions.start(occ, enclosing=True):
        result.enclosing.setdefault(key, set()).add(enclosing)
