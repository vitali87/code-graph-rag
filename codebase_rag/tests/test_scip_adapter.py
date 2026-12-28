"""SCIP wire compatibility and language-neutral source joins."""

import pytest

from codebase_rag import constants as cs
from codebase_rag.parsers.frontends.protocol import ImplementsPair, ResolvedCallSite
from codebase_rag.parsers.scip.adapter import SourceMap, to_facts
from codebase_rag.parsers.scip.index import package, read_index
from codebase_rag.parsers.scip.schema import Declaration, GeneratedItem, Point
from codec import scip_pb2 as pb


@pytest.mark.parametrize(
    ("encoding", "col"), [(pb.UTF8, 4), (pb.UTF16, 2), (pb.UTF32, 1)]
)
def test_typed_and_legacy_columns(
    encoding: pb.PositionEncoding.ValueType, col: int
) -> None:
    index = pb.Index()
    doc = index.documents.add(relative_path="a", position_encoding=encoding)
    # A typed range takes precedence even when a legacy range survived.
    occ = doc.occurrences.add(
        symbol="local 1", range=[0, 0, 1], symbol_roles=pb.Definition
    )
    occ.single_line_range.CopyFrom(
        pb.SingleLineRange(line=0, start_character=col, end_character=col + 1)
    )
    occ.multi_line_enclosing_range.CopyFrom(
        pb.MultiLineRange(start_line=0, end_line=1, end_character=5)
    )
    doc.occurrences.add(symbol="local 1", range=[1, col, 1, col + 1])
    occ = doc.occurrences.add(symbol="local 1")
    occ.multi_line_range.CopyFrom(
        pb.MultiLineRange(
            start_line=2, start_character=col, end_line=3, end_character=0
        )
    )
    occ.single_line_enclosing_range.CopyFrom(
        pb.SingleLineRange(line=2, end_character=col + 1)
    )
    for invalid in ([-1, 0, 1], [8, 0, 1], [0, -1, 0], [0, 500, 600], [1, 0]):
        doc.occurrences.add(symbol="local 1", range=invalid)
    if encoding == pb.UTF16:
        doc.occurrences.add(symbol="local 1", range=[0, 1, 3])
    for path in ("../b", "/a", "unselected"):
        index.documents.add(relative_path=path)
    data = read_index(
        index.SerializeToString(),
        {"pkg/a": "💡x\n💡x\n💡x\n".encode(), "b": b""},
        "pkg",
    )
    assert data.files == {"pkg/a"}
    assert set(data.at) == {Point("pkg/a", n, 4) for n in range(1, 4)}
    assert list(data.enclosing.values()) == [
        {Point("pkg/a", 1, 0), Point("pkg/a", 3, 0)}
    ]


def test_file_scoped_locals_and_conflicting_definitions() -> None:
    index = pb.Index()
    source = SourceMap()
    for path in ("a", "b"):
        doc = index.documents.add(relative_path=path)
        doc.occurrences.add(
            symbol="local 1", range=[0, 0, 1], symbol_roles=pb.Definition
        )
        doc.occurrences.add(symbol="local 1", range=[0, 1, 2])
        doc.occurrences.add(
            symbol="shared", range=[0, 2, 3], symbol_roles=pb.Definition
        )
        doc.occurrences.add(symbol="shared", range=[0, 3, 4])
        for name in ("local 1", "shared"):
            doc.occurrences.add(symbol=name, range=[0, 4, 5])
        for col in (0, 2):
            start = Point(path, 1, col)
            source.declarations[start] = Declaration("f", start, cs.NodeLabel.FUNCTION)
        for col in (1, 3, 4):
            source.calls[Point(path, 1, col)] = "f"
    symbols = read_index(index.SerializeToString(), dict.fromkeys(("a", "b"), b"fffff"))
    facts = to_facts(symbols, source)
    assert facts.resolved_call_sites == {
        (file, 1, 1, "f"): ResolvedCallSite("f", file, 1, 0) for file in ("a", "b")
    }
    assert not facts.external_sites


def test_relationships_generation_and_external_evidence() -> None:
    index = pb.Index()
    package_id = "tool cargo pkg 1 "
    assert package("tool cargo two  words 1 f().") == "tool cargo two  words 1 "
    doc = index.documents.add(relative_path="a")
    source = SourceMap()
    for line, (name, label) in enumerate(
        (
            ("C", cs.NodeLabel.CLASS),
            ("T", cs.NodeLabel.INTERFACE),
            ("f", cs.NodeLabel.METHOD),
            ("f", cs.NodeLabel.METHOD),
        )
    ):
        site = Point("a", line + 1, 0)
        source.declarations[site] = Declaration(name, site, label)
        symbol = package_id + str(line)
        info = doc.symbols.add(symbol=symbol)
        doc.occurrences.add(
            symbol=symbol, symbol_roles=pb.Definition, range=[line, 0, 1]
        )
        if line == 0:
            info.relationships.add(symbol=package_id + "1", is_implementation=True)
        if line == 2:
            info.relationships.add(symbol=package_id + "3", is_reference=True)
    generated = package_id + "foo()."
    doc.occurrences.add(
        symbol=generated, range=[4, 1, 4], symbol_roles=pb.Generated | pb.Definition
    )
    index.external_symbols.add(symbol="unknown")
    for i, symbol in enumerate(
        (
            generated,
            "tool cargo other 1 foo().",
            "unknown",
            package_id + "missing().",
            "local 1",
        )
    ):
        doc.occurrences.add(symbol=symbol, range=[5 + i, 0, 3])
        source.calls[Point("a", 6 + i, 0)] = "foo"
    symbols = read_index(index.SerializeToString(), {"a": b"foo()\n" * 10})
    assert symbols.generated == {generated}
    source.generated[generated] = GeneratedItem(
        Declaration("foo", Point("a", 5, 0), cs.NodeLabel.FUNCTION), generator="emit"
    )
    facts = to_facts(symbols, source)
    assert facts.base_kinds == {("a", 1): {"T": "interface"}}
    assert facts.implements_pairs == [ImplementsPair("a", 1, 0, "a", 2, 0)]
    assert facts.override_pairs == {(Point("a", 3, 0), Point("a", 4, 0))}
    assert facts.invisible_constructs == [source.generated[generated]]
    assert facts.resolved_call_sites == {
        ("a", 6, 0, "foo"): ResolvedCallSite("foo", "a", 5, 0)
    }
    assert facts.external_sites == {("a", 7, 0, "foo"), ("a", 8, 0, "foo")}
    assert not facts.is_empty()
