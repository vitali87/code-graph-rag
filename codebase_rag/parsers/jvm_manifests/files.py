from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ...utils.path_utils import (
    is_eligible_rel_file,
    is_junction_left_out,
    is_regular_file,
    is_symlink_entry,
)


@dataclass(frozen=True, slots=True)
class BuildFiles:
    root: Path
    exclude: frozenset[str] | None = None
    unignore: frozenset[str] | None = None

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
