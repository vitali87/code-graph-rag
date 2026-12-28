from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ...utils.path_utils import (
    is_eligible_rel_file,
    is_junction_left_out,
    is_regular_file,
    is_symlink_entry,
)
from .model import Catalog, Pom

type _Stamp = tuple[int, int, int]


class ParsedFiles[T]:
    """Files parsed once while they stay unchanged on disk.

    Every module of a build reads the same parent POMs and version catalog.
    Parsing them for each one lets a small crafted repository, one large
    parent and thousands of children, keep the index busy for hours. A file
    that fails to parse fails again without being read again.
    """

    __slots__ = ("_held",)

    def __init__(self) -> None:
        self._held: dict[Path, tuple[_Stamp, T | Exception]] = {}

    def read(self, path: Path, parse: Callable[[Path], T]) -> T:
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        held = self._held.get(path)
        if held is None or held[0] != stamp:
            held = (stamp, _parsed(path, parse))
            self._held[path] = held
        if isinstance(held[1], Exception):
            raise held[1].with_traceback(None)
        return held[1]

    def clear(self) -> None:
        self._held.clear()


def _parsed[T](path: Path, parse: Callable[[Path], T]) -> T | Exception:
    try:
        return parse(path)
    except Exception as error:
        return error


@dataclass(frozen=True, slots=True)
class ParsedBuildFiles:
    """The POMs and version catalogs one index run has parsed."""

    poms: ParsedFiles[Pom | None] = field(default_factory=ParsedFiles)
    catalogs: ParsedFiles[Catalog] = field(default_factory=ParsedFiles)

    def clear(self) -> None:
        self.poms.clear()
        self.catalogs.clear()


@dataclass(frozen=True, slots=True)
class BuildFiles:
    root: Path
    exclude: frozenset[str] | None = None
    unignore: frozenset[str] | None = None
    parsed: ParsedBuildFiles = field(default_factory=ParsedBuildFiles)

    def lookup(self, path: Path) -> Path | None:
        """A parent POM or catalog must be a file the project walk could read."""
        root = self.root.absolute()
        path = Path(os.path.abspath(path))
        if not path.is_relative_to(root):
            return None
        relative = path.relative_to(root)
        if not is_eligible_rel_file(relative.as_posix(), self.exclude, self.unignore):
            return None
        current = root
        for part in relative.parts:
            current /= part
            if is_symlink_entry(current) or is_junction_left_out(current, root):
                return None
        return path if is_regular_file(path) else None
