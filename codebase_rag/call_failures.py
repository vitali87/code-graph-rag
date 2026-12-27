"""The files whose calls a sync could not finish, kept beside the hash cache.

The graph's Project node holds the same list for `cgr status`, but it is
written last, and a sync completes even when that write fails (#3173). This
record goes out before the hash cache that marks the files to be read again,
so a run that still cannot read one of them knows its calls are missing.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

from loguru import logger

from . import constants as cs
from . import logs as ls
from .utils.json_io import loads_json, replace_json


def read(path: Path) -> frozenset[str]:
    """The files recorded at `path`; none when it is missing or unusable."""
    try:
        recorded = loads_json(path.read_text(encoding=cs.ENCODING_UTF8))
    except (OSError, ValueError):
        return frozenset()
    if not isinstance(recorded, list):
        return frozenset()
    return frozenset(key for key in recorded if isinstance(key, str))


def write(path: Path, keys: Collection[str]) -> None:
    """Record `keys` at `path`, or remove the record when there are none."""
    try:
        if keys:
            path.parent.mkdir(parents=True, exist_ok=True)
            replace_json(path, sorted(keys))
        else:
            path.unlink(missing_ok=True)
    except OSError as error:
        logger.warning(ls.CALL_FAILURES_SAVE_FAILED.format(path=path, error=error))
