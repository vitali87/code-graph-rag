"""The Go modules owed a type check, kept between runs (issue #1462).

A run whose Go type check did not cover a module links that module by name
and arity, and a later run that checks it repairs only the files it reads
again (`GraphUpdater._mark_go_types_degraded_for_retry`). The marks a run
leaves in the hash cache to have them read again serve the next run alone. A
run that cannot check the module either (its build lock refused, its build
failed and remembered for an hour) reads the marked files, links them by
name again and publishes their hashes in place of the marks; a run or a
re-ingest whose cache fails to publish never leaves them. This record
outlives both: a module stays in it until a run checks the module and reads
its files again.

The two debts differ in when they are paid:

- `retry`: the module's check did not finish (a timeout, a crash), which
  says nothing of the next run's, so no sync is in sync until one checks it.
- `unchecked`: the run had no type check at all, for a cause the runs after
  it meet too (a build that failed, a lock that cannot be made). Refusing
  the in-sync check for it would cost every sync a full run for as long as
  that lasts, so a sync with nothing to read stays in sync, and the first
  run that checks the module reads it again.

With the type checker off by its setting, or for want of Go, no run can pay
either, and a run clears the record instead: turning the checker back on
changes the parser fingerprint, which has every file read again. A module
whose `go.mod` is removed is never checked again either, so a run passes
its debt to the modules that now hold its Go files, or clears it; one whose
`go.mod` is there but cannot be read stays owed.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from loguru import logger

from . import constants as cs
from . import exceptions as ex
from . import logs as ls
from .types_defs import GoTypesOwedRecord, JsonValue
from .utils.json_io import loads_json


class GoTypesOwed(NamedTuple):
    """The module roots, spelled as the type checker's facts spell them
    (`.` for the repository's own), owed a check of each kind."""

    retry: frozenset[str] = frozenset()
    unchecked: frozenset[str] = frozenset()

    @property
    def modules(self) -> frozenset[str]:
        return self.retry | self.unchecked

    def owing(self, retry: Iterable[str], unchecked: Iterable[str]) -> GoTypesOwed:
        """This debt with `retry` and `unchecked` added. A module owed both
        is owed the retry, the sooner of the two."""
        now_retry = self.retry.union(retry)
        return GoTypesOwed(now_retry, self.unchecked.union(unchecked) - now_retry)

    def paid(self, checked: Iterable[str]) -> GoTypesOwed:
        """This debt less the modules in `checked`."""
        done = frozenset(checked)
        return GoTypesOwed(self.retry - done, self.unchecked - done)


@dataclass
class GoTypesOwedState:
    """The record as one run or re-ingest holds it: what it owes now, and
    whether the file must be written afresh whatever that is (it could not
    be used, or its last write failed)."""

    owed: GoTypesOwed = GoTypesOwed()
    stale: bool = False

    @classmethod
    def read(cls, path: Path) -> GoTypesOwedState:
        """The record at `path`; none, with a warning, when it cannot be
        used. A missing file is the record of a checkout that owes nothing."""
        try:
            text = path.read_text(encoding=cs.ENCODING_UTF8)
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError) as error:
            return cls._unusable(path, error)
        try:
            return cls(_parsed(loads_json(text)))
        except ValueError as error:
            return cls._unusable(path, error)

    @classmethod
    def _unusable(cls, path: Path, error: Exception) -> GoTypesOwedState:
        logger.warning(ls.GO_TYPES_OWED_UNREADABLE.format(path=path, error=error))
        return cls(stale=True)

    def write(self, path: Path, owed: GoTypesOwed) -> None:
        """Hold `owed`, and write it to `path` unless the file already says
        so. Held in memory even when the write fails, which leaves the
        record stale for the next write to try again."""
        if owed == self.owed and not self.stale:
            return
        self.owed = owed
        self.stale = not _save(path, owed)


def _parsed(data: JsonValue) -> GoTypesOwed:
    if (
        not isinstance(data, dict)
        or data.get(cs.GoTypesOwedKey.VERSION) != cs.GO_TYPES_OWED_VERSION
    ):
        raise _not_a_record()
    return GoTypesOwed(
        _modules(data.get(cs.GoTypesOwedKey.RETRY)),
        _modules(data.get(cs.GoTypesOwedKey.UNCHECKED)),
    )


def _modules(value: JsonValue) -> frozenset[str]:
    if not isinstance(value, list):
        raise _not_a_record()
    modules = [item for item in value if isinstance(item, str)]
    if len(modules) != len(value):
        raise _not_a_record()
    return frozenset(modules)


def _not_a_record() -> ValueError:
    return ValueError(
        ex.GO_TYPES_OWED_NOT_A_RECORD.format(version=cs.GO_TYPES_OWED_VERSION)
    )


def _save(path: Path, owed: GoTypesOwed) -> bool:
    """Write `owed` to `path` whole, through a sibling replaced into place,
    so a reader sees the previous record or this one, never part of one; a
    record that owes nothing is removed, so a checkout that owes nothing
    holds none. Whether it was written."""
    try:
        if not owed.modules:
            path.unlink(missing_ok=True)
            return True
        record = GoTypesOwedRecord(
            version=cs.GO_TYPES_OWED_VERSION,
            retry=sorted(owed.retry),
            unchecked=sorted(owed.unchecked),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        _replace(path, json.dumps(record, indent=cs.JSON_INDENT))
    except OSError as error:
        logger.warning(ls.GO_TYPES_OWED_SAVE_FAILED.format(path=path, error=error))
        return False
    return True


def _replace(path: Path, text: str) -> None:
    handle, name = tempfile.mkstemp(
        dir=path.parent, prefix=f"{path.name}.", suffix=cs.TMP_EXTENSION
    )
    temp = Path(name)
    try:
        with os.fdopen(handle, "w", encoding=cs.ENCODING_UTF8) as out:
            out.write(text)
        os.replace(temp, path)
    finally:
        with contextlib.suppress(OSError):
            temp.unlink(missing_ok=True)
