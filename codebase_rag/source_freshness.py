"""Whether a file still holds the text the graph's line numbers come from.

The graph stores where a definition starts and ends, not its text, so a tool
that quotes source reads those lines from disk. After an edit the graph was
not told about, they hold whatever moved there, and the tool returned that as
the definition asked for.

Every sync records the digest of the bytes it parsed for each file, and a
file whose digest differs is not the one the lines were counted in. A file
with no recorded digest says nothing either way and is quoted as before: the
graph may come from another machine, or from a run that could not write its
state. Neither does a file that differs only in its line endings: git writes
those as each checkout is configured (`core.autocrlf`), so a worktree beside
the indexed checkout may hold the same commit with others, and no line moves.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from . import constants as cs
from .checkout_state import state_dir
from .types_defs import JsonValue
from .utils.json_io import load_json

_CACHED_STATES = 8
_CACHED_DIGESTS = 512
_CRLF = b"\r\n"
_LF = b"\n"
_CR = b"\r"


class _Stamp(NamedTuple):
    # The inode and change time tell apart a replacement that kept the size
    # and modification time, as every publish of the hash cache keeps the
    # latter on purpose.
    mtime_ns: int
    size: int
    ctime_ns: int
    inode: int


def _stamp(path: Path) -> _Stamp:
    stat = path.stat()
    return _Stamp(stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns, stat.st_ino)


@lru_cache(maxsize=_CACHED_STATES)
def _recorded_digests(cache_path: Path, stamp: _Stamp) -> Mapping[str, JsonValue]:
    try:
        with cache_path.open(encoding=cs.ENCODING_UTF8) as stream:
            recorded = load_json(stream)
    except ValueError:
        return {}
    return recorded if isinstance(recorded, dict) else {}


def _digest(text: bytes) -> str:
    # The digest `graph_updater._hash_file` records, of the same bytes.
    return hashlib.md5(text, usedforsecurity=False).hexdigest()


@lru_cache(maxsize=_CACHED_DIGESTS)
def _holds_recorded(path: Path, stamp: _Stamp, recorded: str) -> bool:
    text = path.read_bytes()
    if _digest(text) == recorded:
        return True
    unix = text.replace(_CRLF, _LF)
    if _CR in unix:
        # A CR of its own ends a line too, as in the CR CR LF an ending
        # converted twice leaves, so the lines may have moved.
        return False
    return recorded in (_digest(unix), _digest(unix.replace(_LF, _CRLF)))


def changed_since_sync(indexed_root: Path, rel_path: str, file: Path) -> bool:
    """Whether `file` differs, in more than its line endings, from what the
    last sync of `indexed_root` parsed at `rel_path`.

    `file` is given apart from the root because a sibling worktree may be
    read against a graph of the checkout beside it. Ask after reading the
    lines, not before: an edit landing between the two is then seen.
    """
    cache_path = state_dir(indexed_root) / cs.HASH_CACHE_FILENAME
    try:
        recorded = _recorded_digests(cache_path, _stamp(cache_path)).get(
            Path(rel_path).as_posix()
        )
        if not isinstance(recorded, str) or recorded == cs.HASH_CACHE_UNREADABLE:
            return False
        return not _holds_recorded(file, _stamp(file), recorded)
    except OSError:
        return False
