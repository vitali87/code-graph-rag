"""Keeps a note on its definition when a parser upgrade renames it.

A re-parse puts a note back on the definition that has the recorded name, and
grading then compares content hashes. A definition of the pattern tier (Nix,
Kotlin, Ruby, ...) has no hash, so a name that changed meaning went unseen:
once Nix functions were named by their enclosing bindings, the note on
`str.check`, until then `lib_nix.check`, sat on an outer `check` as EXACT.

So a run that re-parses files nobody edited reads where every such note sits
before the old definitions go (`notes_on_unhashed`), and places it from that
once the new ones are written (`follow_renames`):

* the file's text is the one the old graph was built from: the definition of
  the same name on the same lines is the one the note was about, whatever it
  is called now;
* the text changed too, or no single definition is on those lines: the name
  is trusted only while the file holds no more definitions of that simple
  name than before. Otherwise the note is AMBIGUOUS, attached to nothing,
  with the candidates listed, as `gloss_repair` leaves one it cannot place.

A mention follows the first rule only: a "see also" is not worth losing over
a guess.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import NamedTuple

from . import constants as cs
from . import cypher_queries as cq
from .gloss_repair import WriteFn
from .graph_query import QueryFn
from .types_defs import PropertyParams, ResultRow


class _Definition(NamedTuple):
    qualified_name: str
    name: str
    path: str
    start_line: int
    end_line: int

    def same_place(self, other: _Definition) -> bool:
        return self[1:] == other[1:]


class NotePlace(NamedTuple):
    """Where a note, or one of its mentions, sat before the re-parse."""

    note: str
    write_id: str
    is_mention: bool
    subject: _Definition
    # How many definitions of that simple name its file held.
    same_named: int
    # The file still holds the text those lines were read from.
    text_unchanged: bool


def _definition(row: ResultRow) -> _Definition | None:
    qn = row.get(cs.KEY_QUALIFIED_NAME)
    name = row.get(cs.KEY_NAME)
    path = row.get(cs.KEY_PATH)
    start = row.get(cs.KEY_START_LINE)
    end = row.get(cs.KEY_END_LINE)
    if (
        isinstance(qn, str)
        and isinstance(name, str)
        and isinstance(path, str)
        and isinstance(start, int)
        and isinstance(end, int)
    ):
        return _Definition(qn, name, path, start, end)
    return None


def _definitions_at(
    fetch_all: QueryFn, scope: PropertyParams, paths: set[str]
) -> list[_Definition]:
    rows = fetch_all(
        cq.CYPHER_UNHASHED_DEFINITIONS_AT,
        {**scope, cs.CYPHER_PARAM_PATHS: sorted(paths)},
    )
    return sorted(found for row in rows if (found := _definition(row)) is not None)


def notes_on_unhashed(
    fetch_all: QueryFn,
    scope: PropertyParams,
    old_hashes: Mapping[str, str],
    new_hashes: Mapping[str, str],
) -> list[NotePlace]:
    """Every note of the project on a definition with no hash, and where that
    definition is. Read before the re-parse deletes it."""
    found = [
        (row, subject)
        for row in fetch_all(cq.CYPHER_NOTES_ON_UNHASHED, scope)
        if (subject := _definition(row)) is not None
    ]
    if not found:
        return []
    paths = {subject.path for _row, subject in found}
    named = Counter((d.path, d.name) for d in _definitions_at(fetch_all, scope, paths))
    return sorted(
        NotePlace(
            note=str(row.get(cs.KEY_NOTE, "")),
            write_id=str(row.get(cs.KEY_WRITE_ID) or ""),
            is_mention=row.get(cs.KEY_REL) == cs.RelationshipType.MENTIONS.value,
            subject=subject,
            same_named=named[(subject.path, subject.name)],
            text_unchanged=subject.path in old_hashes
            and old_hashes[subject.path] == new_hashes.get(subject.path),
        )
        for row, subject in found
    )


def follow_renames(
    fetch_all: QueryFn,
    execute_write: WriteFn,
    scope: PropertyParams,
    places: list[NotePlace],
) -> dict[tuple[str, str], str]:
    """Place each note whose definition the re-parse renamed; the mentions to
    rename come back as new name by note and old name, for `repair_mentions`."""
    renamed: dict[tuple[str, str], str] = {}
    if not places:
        return renamed
    now = _definitions_at(fetch_all, scope, {p.subject.path for p in places})
    for place in places:
        same, there = _candidates(now, place)
        if len(there) == 1:
            old, new = place.subject.qualified_name, there[0].qualified_name
            if old == new:
                continue
            if place.is_mention:
                renamed[(place.note, old)] = new
            else:
                _follow(execute_write, place, there[0])
        elif len(same) > place.same_named and not place.is_mention:
            execute_write(
                cq.CYPHER_GLOSS_DETACH_RENAMED,
                {
                    cs.KEY_QN: place.note,
                    cs.KEY_WRITE_ID: place.write_id,
                    cs.KEY_CANDIDATE_QNS: [d.qualified_name for d in there or same],
                },
            )
    return renamed


def _candidates(
    now: list[_Definition], place: NotePlace
) -> tuple[list[_Definition], list[_Definition]]:
    """The definitions of the noted name in its file, and those of them at the
    noted place, which only an unchanged file can tell."""
    same = [
        d for d in now if (d.path, d.name) == (place.subject.path, place.subject.name)
    ]
    if not place.text_unchanged:
        return same, []
    return same, [d for d in same if d.same_place(place.subject)]


def _follow(execute_write: WriteFn, place: NotePlace, found: _Definition) -> None:
    execute_write(
        cq.CYPHER_GLOSS_FOLLOW_RENAME,
        {
            cs.KEY_QN: place.note,
            cs.KEY_WRITE_ID: place.write_id,
            cs.KEY_TARGET_QN: found.qualified_name,
            cs.KEY_PATH: found.path,
            cs.KEY_START_LINE: found.start_line,
            cs.KEY_END_LINE: found.end_line,
        },
    )
