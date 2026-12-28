"""A limit on work that grows faster than the repository it is done for."""

from __future__ import annotations

from loguru import logger


class Budget:
    """How many more comparisons one step may make.

    Some facts are compared in pairs, so a repository that declares thousands
    of them would keep an index busy for hours. Past the limit the rest is
    left out, and `warning` says so once.
    """

    def __init__(self, limit: int, warning: str) -> None:
        self.left = limit
        self._warning = warning

    def spend(self, work: int) -> bool:
        """Whether `work` more comparisons fit in what is left."""
        if work <= self.left:
            self.left -= work
            return True
        if self.left:
            logger.warning(self._warning)
            self.left = 0
        return False
