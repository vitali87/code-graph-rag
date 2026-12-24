"""A note stays on its definition when a parser upgrade renames it (PR #4115).

Nix functions were keyed `<module>.<name>` until they were named by their
enclosing bindings. The old key of a function nested in `str` can be the new
key of an outer one, and Nix definitions carry no content hash, so the first
sync after the upgrade handed the note on `str.check` to the outer `check`
and read it back as EXACT.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import gloss
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor

pytest.importorskip("ast_grep_py", reason="Nix needs the ast-grep extra")

_LIB = """\
{ lib }:
let
  check = y: y + 1;
  str = {
    check = x: builtins.isString x;
  };
  other = z: z;
in
{ inherit str check other; }
"""
_OUTER = "proj.lib_nix.check"
_NESTED = "proj.lib_nix.str.check"
_OTHER = "proj.lib_nix.other"

_PLACES = """MATCH (g:Gloss)
OPTIONAL MATCH (g)-[:ANNOTATES]->(t)
RETURN g.target_qn AS target, g.anchor_state AS state, g.moved_from AS moved_from,
       g.candidate_qns AS candidates, g.mention_qns AS mentions,
       t.qualified_name AS subject"""


class _Project:
    """A Nix project whose graph an older parser built, naming flatly."""

    def __init__(self, graph: MemgraphIngestor, root: Path) -> None:
        self.graph = graph
        self.root = root
        root.mkdir()
        self.lib = root / "lib.nix"
        self.lib.write_text(_LIB, encoding="utf-8")
        self.parsers, self.queries = load_parsers()
        state = self.sync()
        # What the older parser left: one node per simple name, here the
        # nested one, which it reached last.
        graph.execute_write(
            "MATCH (n:Function {qualified_name: $qn}) DETACH DELETE n", {"qn": _OUTER}
        )
        graph.execute_write(
            "MATCH (n:Function {qualified_name: $qn}) SET n.qualified_name = $old",
            {"qn": _NESTED, "old": _OUTER},
        )
        stamp = state / cs.PARSER_FINGERPRINT_FILENAME
        assert stamp.is_file()
        stamp.write_text("older", encoding="utf-8")

    def sync(self, force: bool = False) -> Path:
        """Sync the project; returns the directory its state is kept in."""
        updater = GraphUpdater(
            ingestor=self.graph,
            repo_path=self.root,
            parsers=self.parsers,
            queries=self.queries,
            project_name="proj",
        )
        updater.run(force=force)
        self.graph.flush_all()
        return updater.state_dir

    def note(self, target: str, mentions: str | None = None) -> None:
        written = gloss.write_gloss(
            self.graph.fetch_all,
            self.graph.execute_write,
            "proj",
            target,
            body="takes only strings",
            kind="invariant",
            mentions=mentions,
        )
        assert cs.KEY_TARGET_QN in written, written

    def notes(self) -> list[dict[str, object]]:
        return [dict(row) for row in self.graph.fetch_all(_PLACES)]


@pytest.fixture
def project(tmp_path: Path) -> Iterator[_Project]:
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as graph:
        graph.ensure_constraints()
        yield _Project(graph, tmp_path / "proj")


@pytest.mark.parametrize("force", [False, True])
def test_a_note_follows_the_definition_an_upgrade_renamed(
    project: _Project, force: bool
) -> None:
    project.note(_OUTER)

    project.sync(force=force)

    [note] = project.notes()
    assert note["subject"] == note["target"] == _NESTED
    assert note["state"] == cs.GlossAnchorState.MOVED
    assert note["moved_from"] == _OUTER

    project.sync()  # nothing changed: the note stays where it was put
    assert project.notes() == [note]


def test_a_mention_follows_the_definition_an_upgrade_renamed(
    project: _Project,
) -> None:
    project.note(_OTHER, mentions=_OUTER)

    project.sync()

    [note] = project.notes()
    assert note["subject"] == _OTHER
    assert note["state"] == cs.GlossAnchorState.EXACT
    assert note["mentions"] == [_NESTED]
    [edge] = project.graph.fetch_all(
        "MATCH (g:Gloss)-[:MENTIONS]->(t) RETURN t.qualified_name AS qn"
    )
    assert edge["qn"] == _NESTED


def test_a_file_edited_since_leaves_the_note_with_its_candidates(
    project: _Project,
) -> None:
    project.note(_OUTER)
    project.lib.write_text("# edited\n" + _LIB, encoding="utf-8")

    for _ in range(2):  # the next sync must not attach it by name either
        project.sync()

        [note] = project.notes()
        assert note["subject"] is None
        assert note["state"] == cs.GlossAnchorState.AMBIGUOUS
        assert sorted(note["candidates"]) == [_OUTER, _NESTED]  # type: ignore[call-overload]


def test_a_note_whose_definition_kept_its_name_is_left_alone(
    project: _Project,
) -> None:
    project.note(_OTHER)
    project.lib.write_text("# edited\n" + _LIB, encoding="utf-8")

    project.sync()

    [note] = project.notes()
    assert note["subject"] == note["target"] == _OTHER
    assert note["state"] == cs.GlossAnchorState.EXACT
    assert note["moved_from"] is None


def test_an_ordinary_edit_does_not_detach_a_note(project: _Project) -> None:
    project.sync()
    project.note(_OUTER)
    project.lib.write_text(
        _LIB.replace("in\n", "  num = {\n    check = n: n;\n  };\nin\n"),
        encoding="utf-8",
    )

    project.sync()

    [note] = project.notes()
    assert note["subject"] == note["target"] == _OUTER
    assert note["state"] == cs.GlossAnchorState.EXACT
