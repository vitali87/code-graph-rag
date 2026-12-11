# Document tier (issue #1426). Markdown files are parsed for heading
# structure, emitting a Section per heading nested by heading level via
# CONTAINS_SECTION, plus the Module node the other tiers emit. These tests
# index real .md files end to end and assert those nodes/edges land.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

pytest.importorskip(
    "tree_sitter_markdown",
    reason="markdown grammar ships in the treesitter-full extra",
)

SECTION = cs.NodeLabel.SECTION.value
MODULE = cs.NodeLabel.MODULE.value
CONTAINS_SECTION = cs.RelationshipType.CONTAINS_SECTION.value

NESTED = (
    "# Project Plan\n"
    "\n"
    "Intro prose.\n"
    "\n"
    "## Phase One\n"
    "\n"
    "Body.\n"
    "\n"
    "### Subtask A\n"
    "\n"
    "Detail.\n"
    "\n"
    "## Phase Two\n"
    "\n"
    "More.\n"
)


def _run(tmp_path: Path, files: dict[str, str]) -> MagicMock:
    parsers, queries = load_parsers()
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        # newline="" disables the platform newline translation write_text
        # applies by default: on Windows a "\n" in a fixture would reach disk
        # as "\r\n", so a heading spanning lines would parse as "Alpha\r\nBeta"
        # and any assertion naming the literal text would fail there only.
        # Fixtures are byte-for-byte what the test wrote on every platform.
        path.write_text(content, encoding="utf-8", newline="")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock, repo_path=tmp_path, parsers=parsers, queries=queries
    ).run()
    return mock


def _nodes(mock: MagicMock, label: str) -> list[dict]:
    return [
        c.args[1]
        for c in mock.ensure_node_batch.call_args_list
        if str(c.args[0]) == label
    ]


def _prop_values(mock: MagicMock, label: str, key: str) -> set[str]:
    """Every value of one property across the emitted nodes of a label.

    A node missing the key would silently become None in the set, which reads
    as a passing assertion about a node that was never emitted properly.
    """
    values = set()
    for props in _nodes(mock, label):
        assert key in props, f"{label} node missing {key!r}: {props}"
        values.add(str(props[key]))
    return values


def _node_names(mock: MagicMock, label: str) -> set[str]:
    return _prop_values(mock, label, cs.KEY_NAME)


def _qns(mock: MagicMock, label: str) -> set[str]:
    return _prop_values(mock, label, cs.KEY_QUALIFIED_NAME)


def _rels(mock: MagicMock, rel_type: str) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2])
        for c in mock.ensure_relationship_batch.call_args_list
        if str(c.args[1]) == rel_type
    }


def _module_qn(tmp_path: Path, rel: str) -> str:
    """The Module qn for a document, whose suffix is part of its identity."""
    stem, _, suffix = rel.rpartition(".")
    parts = f"{stem}_{suffix}".split("/")
    return ".".join([tmp_path.name, *parts])


def _section_by_name(mock: MagicMock, name: str) -> dict:
    matches = [p for p in _nodes(mock, SECTION) if p.get(cs.KEY_NAME) == name]
    assert matches, f"no Section named {name!r}"
    return matches[0]


class TestHeadingExtraction:
    def test_every_heading_becomes_a_section(self, tmp_path: Path) -> None:
        mock = _run(tmp_path, {"plan.md": NESTED})
        assert _node_names(mock, SECTION) == {
            "Project Plan",
            "Phase One",
            "Subtask A",
            "Phase Two",
        }

    def test_section_span_covers_the_prose_beneath_the_heading(
        self, tmp_path: Path
    ) -> None:
        # The heading node's own end line would report a 1-2 line span for
        # every section, losing the body the section actually owns.
        doc = "# Top\n\nline3\nline4\n\n## Child\n\nline8\nline9\n"
        mock = _run(tmp_path, {"span.md": doc})
        child = _section_by_name(mock, "Child")
        assert (child[cs.KEY_START_LINE], child[cs.KEY_END_LINE]) == (6, 9)

    def test_parent_span_contains_its_subsections(self, tmp_path: Path) -> None:
        # A deeper heading is a child, so it stays inside the parent's span
        # rather than closing it.
        doc = "# Top\n\n## A\n\na-body\n\n## B\n\nb-body\n"
        mock = _run(tmp_path, {"sib.md": doc})
        top = _section_by_name(mock, "Top")
        assert (top[cs.KEY_START_LINE], top[cs.KEY_END_LINE]) == (1, 9)


class TestNesting:
    def test_subsection_is_contained_by_its_parent_heading(
        self, tmp_path: Path
    ) -> None:
        mock = _run(tmp_path, {"plan.md": NESTED})
        edges = _rels(mock, CONTAINS_SECTION)
        top = f"{_module_qn(tmp_path, 'plan.md')}.Project Plan"
        assert (top, f"{top}.Phase One") in edges
        assert (f"{top}.Phase One", f"{top}.Phase One.Subtask A") in edges
        assert (top, f"{top}.Phase Two") in edges

    def test_skipped_level_nests_under_the_open_heading(self, tmp_path: Path) -> None:
        # h1 -> h3 with no h2: the h3 is a child of the h1, not an orphan.
        mock = _run(tmp_path, {"skip.md": "# One\n\n### Three\n"})
        base = _module_qn(tmp_path, "skip.md")
        assert (f"{base}.One", f"{base}.One.Three") in _rels(mock, CONTAINS_SECTION)


class TestSetextHeadings:
    # Setext headings ("Title" over "====") do NOT produce nested `section`
    # nodes the way ATX headings do, and their text sits one level deeper, in
    # a paragraph. Both traps are silent: naive readers drop these entirely.
    SETEXT = "Title Here\n==========\n\nBody.\n\nSub Here\n--------\n\nMore.\n"

    def test_mixed_atx_and_setext(self, tmp_path: Path) -> None:
        mock = _run(tmp_path, {"mixed.md": "Setext Top\n==========\n\n## Atx Child\n"})
        base = _module_qn(tmp_path, "mixed.md")
        assert (f"{base}.Setext Top", f"{base}.Setext Top.Atx Child") in _rels(
            mock, CONTAINS_SECTION
        )


class TestQualifiedNames:
    def test_repeated_sibling_headings_stay_distinct(self, tmp_path: Path) -> None:
        # Two "## Notes" under one parent share a qn, which would merge them
        # into a single graph node.
        mock = _run(
            tmp_path, {"dup.md": "# Top\n\n## Notes\n\ntext\n\n## Notes\n\nmore\n"}
        )
        notes = [p for p in _nodes(mock, SECTION) if p[cs.KEY_NAME] == "Notes"]
        assert len(notes) == 2
        assert len({p[cs.KEY_QUALIFIED_NAME] for p in notes}) == 2

    def test_dots_in_a_heading_do_not_create_phantom_levels(
        self, tmp_path: Path
    ) -> None:
        mock = _run(tmp_path, {"v.md": "# Release 1.2.3\n"})
        qn = next(iter(_qns(mock, SECTION)))
        assert qn == f"{_module_qn(tmp_path, 'v.md')}.Release 1_2_3"
        # The display name keeps the dots.
        assert _node_names(mock, SECTION) == {"Release 1.2.3"}


class TestFileHandling:
    def test_same_stem_with_different_suffixes_stays_separate(
        self, tmp_path: Path
    ) -> None:
        # Both suffixes are handled by this tier, so dropping the extension
        # from the module qn would merge the two files onto one Module node
        # and merge their identically-named sections with it.
        mock = _run(
            tmp_path,
            {"docs/guide.md": "# Alpha\n", "docs/guide.markdown": "# Alpha\n"},
        )
        # Asserts the qualified names each file actually gets, not merely
        # that they differ: a rule that mangled the stem would still produce
        # two distinct names and satisfy a uniqueness-only check.
        by_path = {
            str(p[cs.KEY_PATH]): p[cs.KEY_QUALIFIED_NAME]
            for p in _nodes(mock, MODULE)
            if str(p.get(cs.KEY_PATH, "")).startswith("docs/guide")
        }
        assert by_path == {
            "docs/guide.md": f"{tmp_path.name}.docs.guide_md",
            "docs/guide.markdown": f"{tmp_path.name}.docs.guide_markdown",
        }
        assert _qns(mock, SECTION) == {
            f"{tmp_path.name}.docs.guide_md.Alpha",
            f"{tmp_path.name}.docs.guide_markdown.Alpha",
        }


def _export_index(tmp_path: Path, document: str = NESTED):
    """Index a document through the protobuf sink and read the artifact back."""
    import codec.schema_pb2 as pb
    from codebase_rag.services.protobuf_service import ProtobufFileIngestor

    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    (project_dir / "d.md").write_text(document, encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    parsers, queries = load_parsers()
    GraphUpdater(
        ProtobufFileIngestor(str(out), split_index=False),
        project_dir,
        parsers,
        queries,
    ).run()

    index = pb.GraphCodeIndex()
    index.ParseFromString((out / "index.bin").read_bytes())
    return index


def _exported_sections(index) -> dict:
    return {
        node.section.name: node.section
        for node in index.nodes
        if node.WhichOneof("payload") == "section"
    }


class TestProtobufExport:
    # `cgr index --output` serialises through ProtobufFileIngestor, which
    # DROPS any label with no oneof mapping (logging a warning) and writes
    # RELATIONSHIP_TYPE_UNSPECIFIED for an unmapped edge. Without the schema
    # entries the exported index would silently lose the whole hierarchy.
    def test_sections_survive_protobuf_export(self, tmp_path: Path) -> None:
        sections = _exported_sections(_export_index(tmp_path))
        assert set(sections) == {
            "Project Plan",
            "Phase One",
            "Subtask A",
            "Phase Two",
        }


def _exported_modules(index) -> dict:
    return {
        node.module.path: node.module
        for node in index.nodes
        if node.WhichOneof("payload") == "module"
    }


class TestFrontMatterSurvivesProtobufExport:
    """Front matter must reach the exported artifact, not just the graph.

    `ProtobufFileIngestor.ensure_node_batch` assigns only properties the
    protobuf payload declares, and skips anything else WITHOUT warning. So
    a property can be emitted correctly by the parser, be present in
    Memgraph, and still vanish from `cgr index --output` -- which is what
    happened here until `Module.front_matter` was added to the schema.

    These read the artifact back rather than inspecting the ingestor's
    calls: a mock would have agreed the property was passed and still
    missed the drop.
    """

    def test_declared_front_matter_reaches_the_artifact(self, tmp_path: Path) -> None:
        document = "---\npurpose: planning\nscope: service-X\n---\n\n# Doc\n"

        modules = _exported_modules(_export_index(tmp_path, document))

        assert modules, "no Module node was exported"
        front_matter = set(next(iter(modules.values())).front_matter)
        assert front_matter == {"purpose=planning", "scope=service-X"}


class TestDegradedGrammar:
    def test_process_file_is_a_noop_without_the_grammar(self, tmp_path: Path) -> None:
        from codebase_rag.parsers.document_tier import DocumentTier

        ingestor = MagicMock()
        tier = DocumentTier(ingestor, tmp_path, "proj")
        object.__setattr__(tier, "_parser", None)
        (tmp_path / "d.md").write_text("# H\n", encoding="utf-8")
        tier.process_file(tmp_path / "d.md", {})
        ingestor.ensure_node_batch.assert_not_called()


LINKS_TO = cs.RelationshipType.LINKS_TO.value


def _link_targets(mock: MagicMock) -> set[str]:
    """The absolute path of every LINKS_TO edge target."""
    return {target for _, target in _rels(mock, LINKS_TO)}


class TestLinkExtraction:
    """Issue #164: relative links to other repository files become edges."""

    def test_relative_link_becomes_an_edge(self, tmp_path: Path) -> None:
        mock = _run(
            tmp_path,
            {
                "guide.md": "# Guide\n\nSee [the API](api.md) for details.\n",
                "api.md": "# API\n",
            },
        )
        assert _link_targets(mock) == {(tmp_path / "api.md").resolve().as_posix()}

    def test_root_relative_link_resolves_against_the_repo(self, tmp_path: Path) -> None:
        """A leading "/" conventionally means repo root, not filesystem root."""
        mock = _run(
            tmp_path,
            {
                "docs/guide.md": "# Guide\n\n[root](/root.md)\n",
                "root.md": "# Root\n",
            },
        )
        assert _link_targets(mock) == {(tmp_path / "root.md").resolve().as_posix()}

    def test_links_to_non_markdown_files_are_edges_too(self, tmp_path: Path) -> None:
        """A guide linking source is stating what it documents."""
        mock = _run(
            tmp_path,
            {
                "guide.md": "# Guide\n\n[the module](mod.py)\n",
                "mod.py": "x = 1\n",
            },
        )
        assert _link_targets(mock) == {(tmp_path / "mod.py").resolve().as_posix()}


class TestLinksThatAreNotFileReferences:
    """Each case pairs its negative with a resolvable link in the same file.

    A bare "no edges emitted" assertion passes just as well when extraction
    never ran at all, so every test here proves the extractor was live by
    requiring the control link to land.
    """

    CONTROL = "api.md"

    def _assert_only_control(self, mock: MagicMock, tmp_path: Path) -> None:
        assert _link_targets(mock) == {(tmp_path / self.CONTROL).resolve().as_posix()}

    def test_external_url_is_not_a_file_link(self, tmp_path: Path) -> None:
        mock = _run(
            tmp_path,
            {
                "guide.md": (
                    "# Guide\n\n[site](https://example.com/x.md) [api](api.md)\n"
                ),
                "api.md": "# API\n",
            },
        )
        self._assert_only_control(mock, tmp_path)

    def test_traversal_outside_the_repo_is_rejected(self, tmp_path: Path) -> None:
        """`../` past the repo root must not attach an edge to a foreign file."""
        outside = tmp_path.parent / "outside_the_repo.md"
        outside.write_text("# Outside\n", encoding="utf-8")
        try:
            mock = _run(
                tmp_path,
                {
                    "guide.md": (
                        f"# Guide\n\n[out](../{outside.name}) [api](api.md)\n"
                    ),
                    "api.md": "# API\n",
                },
            )
            self._assert_only_control(mock, tmp_path)
        finally:
            outside.unlink()


class TestReferenceStyleLinks:
    """``[text][label]`` with the target defined elsewhere in the document.

    A reference link carries no destination at its use site, so the naive
    reading is that it cannot be resolved. The definition (``[label]: path``)
    does carry one, and a document that links its files that way would
    otherwise contribute no edges at all.
    """

    def test_reference_link_definition_resolves_to_an_edge(
        self, tmp_path: Path
    ) -> None:
        mock = _run(
            tmp_path,
            {
                "guide.md": "# Guide\n\nSee [the API][api].\n\n[api]: api.md\n",
                "api.md": "# API\n",
            },
        )
        assert _link_targets(mock) == {(tmp_path / "api.md").resolve().as_posix()}


class TestPercentEncodedTargets:
    """Markdown escapes spaces and other characters in link destinations."""

    def test_percent_encoded_space_resolves_to_the_real_file(
        self, tmp_path: Path
    ) -> None:
        """``[guide](My%20Guide.md)`` points at ``My Guide.md``.

        Resolving the raw destination looks for a literal ``My%20Guide.md``,
        finds nothing, and drops the edge with no error.
        """
        mock = _run(
            tmp_path,
            {
                "index.md": "# Index\n\nSee [guide](My%20Guide.md).\n",
                "My Guide.md": "# Guide\n",
            },
        )
        assert _link_targets(mock) == {(tmp_path / "My Guide.md").resolve().as_posix()}
