"""One grammar for the duplicate-qn marker, read in three ways (issue #2114).

`function_registry` appends `@<line>`, optionally `_<col>`, to a qn that is
already registered. Readers used to spell that grammar themselves; each now
calls `qn_markers`, and this table pins what every entry point answers, so
a fifth spelling, or a change to one of these, fails here rather than in
whichever reader drifted.
"""

from __future__ import annotations

from codebase_rag.utils import qn_markers

# (input, end-anchored strip, strip from every segment, line of the trailing marker)
TABLE = [
    ("Box@12", "Box", "Box", 12),
    ("Box@12_5", "Box", "Box", 12),
    ("@event", "@event", "@event", None),
    ("@event@12", "@event", "@event", 12),
    ("@event@12_4", "@event", "@event", 12),
    ("@lock", "@lock", "@lock", None),
    # A marker on an INNER segment: a duplicate-suffixed outer type with a
    # nested type. Only the whole-path form strips it.
    ("proj.Lib@7.Helper", "proj.Lib@7.Helper", "proj.Lib.Helper", None),
    ("proj.Lib@7.Helper@12", "proj.Lib@7.Helper", "proj.Lib.Helper", 12),
    ("proj.@lock.Inner", "proj.@lock.Inner", "proj.@lock.Inner", None),
    ("plain", "plain", "plain", None),
]


def test_every_entry_point_and_reader_agrees_on_qn_marker_grammar() -> None:
    from codebase_rag.duplicates import _qn_normalized
    from codebase_rag.trace.resolution import _natural_qualified_name

    for name, end, every, line in TABLE:
        assert qn_markers.strip_dup_marker(name) == end, name
        assert qn_markers.strip_all_markers(name) == every, name
        assert qn_markers.marker_line(name) == line, name
        assert _natural_qualified_name(name) == end, name
        assert _qn_normalized(name) == every, name
        position = qn_markers.marker_position(name)
        assert (None if position is None else position[0]) == line, name

    for name, position in (
        ("Box@12", (12, -1)),
        ("Box@12_5", (12, 5)),
        ("@event@12_4", (12, 4)),
        ("proj.Lib@7.Helper", None),
    ):
        assert qn_markers.marker_position(name) == position, name
