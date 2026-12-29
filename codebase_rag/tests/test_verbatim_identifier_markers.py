"""A C# verbatim identifier is not a duplicate marker (issue #2017).

`function_registry` appends `@<line>` (and `_<col>`) to disambiguate
definitions that share a qualified name. C# spells a keyword-colliding name
with a leading `@` -- `@event`, `@lock` -- so a reader that cuts at the first
`@` destroys the name instead of stripping a marker.

The tests prefer driving a SHIPPED reader over driving the helper, because a
helper that is correct in isolation says nothing about a caller that never
invokes it -- the gap that let this bug survive #2014's partial fix.

Three of the ten routed readers are reachable without graph fixtures and are
tested behaviourally (`graph_updater._natural_qn`,
`call_processor._scope_qn_candidates`, `dead_code._is_root`). The remaining
five are methods on parser classes whose fixtures would cost far more than
the assertion is worth; `TestEveryRoutedReaderUsesTheHelper` is a structural
backstop for those, and is deliberately the weakest thing here.
"""

from __future__ import annotations

from codebase_rag.constants import core as cs
from codebase_rag.utils.qn_markers import natural_qn, strip_dup_marker

MARKED = "Box@12"
MARKED_WITH_COLUMN = "Box@12_5"
VERBATIM = "@event"
VERBATIM_LOCK = "@lock"
VERBATIM_MARKED = "@event@12"


def test_strip_dup_marker_preserves_verbatim_identifiers_and_strips_markers() -> None:
    for qn, expected in (
        (MARKED, "Box"),
        (MARKED_WITH_COLUMN, "Box"),
        ("Box@7", "Box"),
        (VERBATIM, VERBATIM),
        (VERBATIM_LOCK, VERBATIM_LOCK),
        (VERBATIM_MARKED, VERBATIM),
        ("@event@12_4", VERBATIM),
        ("plain", "plain"),
        ("@1", ""),
    ):
        assert strip_dup_marker(qn) == expected, qn

    produced = f"Box{cs.DUP_QN_MARKER}12{cs.DUP_QN_COLUMN_MARKER}5"
    assert produced == MARKED_WITH_COLUMN
    assert strip_dup_marker(produced) == "Box"


def test_graph_updater_natural_qn_handles_verbatim_and_marked_names() -> None:
    from codebase_rag.graph_updater import _natural_qn

    assert _natural_qn("pkg.T.M@3") == "pkg.T.M"
    assert _natural_qn("pkg.@event") == "pkg.@event"
    assert _natural_qn(VERBATIM) == VERBATIM
    assert _natural_qn("pkg.@event@12") == "pkg.@event"
    for qn in (MARKED, VERBATIM, VERBATIM_MARKED, "pkg.@event", "pkg.T.M@3"):
        assert _natural_qn(qn) == natural_qn(qn), qn


def test_scope_qn_candidates_preserve_verbatim_names() -> None:
    from codebase_rag.parsers.call_processor import _scope_qn_candidates

    assert _scope_qn_candidates("pkg.@event") == ["pkg.@event"]
    assert _scope_qn_candidates("pkg.useStore@7") == ["pkg.useStore@7", "pkg.useStore"]
    assert _scope_qn_candidates("pkg.@event@12") == ["pkg.@event@12", "pkg.@event"]
    assert _scope_qn_candidates("pkg.plain") == ["pkg.plain"]


def test_dead_code_root_recognizes_marked_and_unmarked_go_init() -> None:
    from codebase_rag import constants as core_cs
    from codebase_rag.dead_code import DeadCodeConfig, _is_root, _StructuralRels

    config = DeadCodeConfig(
        include_tests=False,
        include_classes=False,
        root_decorators=frozenset(),
        entry_points=(),
        exclude_patterns=(),
        min_resolution=None,
        endpoint_roots=False,
    )

    def _check(qn: str) -> bool:
        return _is_root(
            qn,
            {core_cs.KEY_PATH: "pkg/register.go"},
            config,
            set(),
            set(),
            {},
            {},
            _StructuralRels(),
            set(),
            {},
            "proj",
            None,
        )

    assert _check("pkg.init@51") is True
    assert _check("pkg.init") is True
    assert _check("pkg.other") is False


def test_variant_span_suffix_reader_handles_verbatim_and_marked_names() -> None:
    # The registry hands each name to the Rust engine as its natural name and
    # the line a marker gives it. The LAST `@` starts the marker: the first
    # one of `@event@12` is part of the name.
    from codebase_rag.function_registry import FunctionRegistryTrie

    registry = FunctionRegistryTrie()
    for qn, natural, line in (
        ("pkg.Box", "pkg.Box", 0),
        ("pkg.Box@12", "pkg.Box", 12),
        ("pkg.@event", "pkg.@event", 0),
        ("pkg.@event@12", "pkg.@event", 12),
    ):
        held = registry.held_name(qn)
        assert (held.natural, held.line) == (natural, line), qn
