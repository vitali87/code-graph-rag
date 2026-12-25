# Real-Memgraph check of PR #4115: Nix functions got their enclosing bindings
# in their names, so an old flat name can belong to another function now. A
# note on a definition without a content hash is followed by its place in the
# unchanged file, or left AMBIGUOUS, by the two statements only an upgrade
# runs (`gloss_upgrade`).
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from codebase_rag import constants as cs
from codebase_rag import gloss
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

if TYPE_CHECKING:
    from codebase_rag.services.graph_service import MemgraphIngestor

pytest.importorskip("ast_grep_py", reason="Nix needs the ast-grep extra")

pytestmark = [pytest.mark.integration]

P = "gu"
OUTER = f"{P}.lib_nix.check"
NESTED = f"{P}.lib_nix.str.check"
OTHER = f"{P}.lib_nix.other"
LIB = """\
let
  check = y: y + 1;
  str = {
    check = x: builtins.isString x;
  };
  other = z: z;
in
{ inherit str check other; }
"""


class _OldGraph:
    """A graph an older parser built: one node per flat name."""

    def __init__(self, ingestor: MemgraphIngestor, root: Path) -> None:
        self.ingestor = ingestor
        self.lib = root / "lib.nix"
        self.lib.write_text(LIB, encoding="utf-8")
        ingestor.ensure_constraints()
        parsers, queries = load_parsers()
        self.updater = GraphUpdater(
            ingestor=ingestor,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name=P,
        )
        self.updater.run()
        ingestor.execute_write(
            "MATCH (n:Function {qualified_name: $qn}) DETACH DELETE n", {"qn": OUTER}
        )
        ingestor.execute_write(
            "MATCH (n:Function {qualified_name: $qn}) SET n.qualified_name = $old",
            {"qn": NESTED, "old": OUTER},
        )
        stamp = self.updater.state_dir / cs.PARSER_FINGERPRINT_FILENAME
        stamp.write_text("older", encoding="utf-8")
        for target, mentions in ((OUTER, None), (OTHER, OUTER)):
            row = gloss.write_gloss(
                ingestor.fetch_all,
                ingestor.execute_write,
                P,
                target,
                "takes only strings",
                cs.GlossKind.INVARIANT,
                mentions=mentions,
            )
            assert row.get("target_qn") == target, row

    def notes(self) -> dict[str, tuple[object, object, object]]:
        """Each note's subject, state and edges, by the name it records."""
        rows = self.ingestor.fetch_all(
            "MATCH (g:Gloss) WHERE g.project = $project_name "
            "OPTIONAL MATCH (g)-[:ANNOTATES]->(t) "
            "OPTIONAL MATCH (g)-[:MENTIONS]->(m) "
            "RETURN g.target_qn AS target, t.qualified_name AS subject, "
            "g.anchor_state AS state, collect(m.qualified_name) AS mentions",
            {cs.KEY_PROJECT_NAME: P},
        )
        return {
            str(row["target"]): (row["subject"], row["state"], row["mentions"])
            for row in rows
        }


@pytest.fixture
def old_graph(memgraph_ingestor: MemgraphIngestor, tmp_path: Path) -> _OldGraph:
    return _OldGraph(memgraph_ingestor, tmp_path)


def test_a_note_and_a_mention_follow_the_renamed_definition(
    old_graph: _OldGraph,
) -> None:
    old_graph.updater.run()

    assert old_graph.notes() == {
        NESTED: (NESTED, "MOVED", []),
        OTHER: (OTHER, "EXACT", [NESTED]),
    }


def test_a_note_in_an_edited_file_is_left_ambiguous(old_graph: _OldGraph) -> None:
    old_graph.lib.write_text("# edited\n" + LIB, encoding="utf-8")

    for _ in range(2):  # the next sync must not attach it by name either
        old_graph.updater.run()

        assert old_graph.notes()[OUTER] == (None, "AMBIGUOUS", [])
