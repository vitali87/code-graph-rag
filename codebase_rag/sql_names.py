"""PostgreSQL identifier normalization.

One normalizer serves both sides of SQL routine resolution: the definition
side (`CREATE FUNCTION App."MyFunc"`) and the string-call side
(`callSp('App."MyFunc"')`). If the two sides folded differently, a routine
and the call that names it would register under different keys and never
connect.

PostgreSQL's rules: an unquoted identifier folds to lowercase; a quoted one
keeps its case, may contain dots that are NOT qualifier separators, and
doubles its quotes to embed one (`"a""b"` names `a"b`).
"""

from __future__ import annotations

import re

# A dot INSIDE a quoted identifier, encoded so the canonical key keeps it
# apart from a qualifier separator: "billing.v1".usp_total and
# billing."v1.usp_total" must not collide, and every downstream consumer
# (FQN joining, the registry trie, dotted-suffix lookup) splits on ".".
# ONE DOT LEADER renders as a dot to a human. Because PostgreSQL permits
# the leader characters themselves inside quoted identifiers, the encoding
# is a proper escape scheme (TWO DOT LEADER escapes itself and ONE DOT
# LEADER), so it stays injective on any input.
QUOTED_DOT = "․"  # U+2024 ONE DOT LEADER: an encoded literal dot
_ESCAPE = "‥"  # U+2025 TWO DOT LEADER: escapes itself and QUOTED_DOT


# One piece of a reference: a quoted run (its text is the group; an unclosed
# one goes to the end), a dot, whitespace, or a run of other characters.
_PIECE = re.compile(r'"((?:[^"]|"")*)"?|\.|\s+|[^".\s]+')


def _encode_quoted_segment(segment: str) -> str:
    segment = segment.replace(_ESCAPE, _ESCAPE + _ESCAPE)
    segment = segment.replace(QUOTED_DOT, _ESCAPE + QUOTED_DOT)
    return segment.replace(".", QUOTED_DOT)


def _settled_segment(texts: list[str], quoted: bool) -> str:
    segment = "".join(texts)
    return _encode_quoted_segment(segment) if quoted else segment.lower()


def normalize_sql_reference(reference: str) -> str:
    """`App."My.Func"` -> `app.My․Func`; `"a""b"` -> `a"b`; `MyFunc` -> `myfunc`.

    Splits into segments on dots OUTSIDE quotes only, folds unquoted segments
    to lowercase, and keeps quoted segments verbatim (quotes stripped, doubled
    quotes unescaped, embedded dots encoded as QUOTED_DOT). Whitespace
    outside quotes at a segment's edges (`app . "MyFunc"`) is not part of the
    identifier, unlike whitespace inside the quotes. Empty segments vanish,
    so a malformed reference still yields its salvageable parts rather than
    nothing.
    """
    segments: list[str] = []
    texts: list[str] = []
    # Whitespace outside quotes, kept only between a segment's characters:
    # at its edges it separates the segment from the dot, not its name.
    gap = ""
    quoted = False
    for piece in _PIECE.finditer(reference):
        run, inside = piece.group(0, 1)
        if run == ".":
            segments.append(_settled_segment(texts, quoted))
            texts, gap, quoted = [], "", False
        elif run.isspace():
            gap = run if texts else ""
        elif inside is None:
            texts.append(gap + run)
            gap = ""
        else:
            quoted = True
            if text := gap + inside.replace('""', '"'):
                texts.append(text)
            gap = ""
    segments.append(_settled_segment(texts, quoted))
    return ".".join(filter(None, segments))
