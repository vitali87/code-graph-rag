"""Writing and reading Gloss nodes through the MCP tools (issue #1808, stage two).

The fake store below answers exactly the fixed queries the gloss code issues
and raises on anything else, so a query the tests do not model cannot pass
by returning an empty list. Its `execute_write` mirrors the real statements'
one property that matters here: a MATCH on a subject that is not there
writes nothing and raises nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import gloss
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.types_defs import PropertyDict, ResultRow

P = "proj"
RUN = f"{P}.app.run"
STORE = f"{P}.app.Store"
STORE_GET = f"{P}.app.Store.get"
UTIL_GET = f"{P}.util.get"
VALIDATE = f"{P}.util.validate"
BODY = "safe because validate() runs first"


def _node(
    label: str, qn: str, path: str, start: int, end: int, **extra: Any
) -> ResultRow:
    row: ResultRow = {
        cs.KEY_LABEL: label,
        cs.KEY_QUALIFIED_NAME: qn,
        cs.KEY_NAME: qn.rsplit(".", 1)[-1],
        cs.KEY_PATH: path,
        cs.KEY_START_LINE: start,
        cs.KEY_END_LINE: end,
    }
    row.update(extra)
    return row


NODES: list[ResultRow] = [
    _node("Module", f"{P}.app", "app.py", 1, 20),
    _node("Function", RUN, "app.py", 3, 8, anchor_hash="fp-run"),
    _node("Class", STORE, "app.py", 10, 18, anchor_hash="fp-store"),
    _node("Method", STORE_GET, "app.py", 11, 13, anchor_hash="fp-store-get"),
    # A property trio: the registry names the setter and deleter `x@<line>`
    # (issue #1808); the getter keeps the natural name.
    _node("Method", f"{STORE}.x", "app.py", 14, 15, decorators=["@property"]),
    _node("Method", f"{STORE}.x@16", "app.py", 16, 17, decorators=["@x.setter"]),
    _node("Method", f"{STORE}.x@18", "app.py", 18, 19, decorators=["@x.deleter"]),
    _node("Module", f"{P}.util", "util.py", 1, 10),
    _node("Function", UTIL_GET, "util.py", 1, 4),
    _node("Function", VALIDATE, "util.py", 6, 9, anchor_hash="fp-validate"),
]


class FakeGraph:
    """The fixture graph plus the glosses written into it."""

    def __init__(self, root: str = "/elsewhere/foreign-checkout") -> None:
        self.nodes = {str(n[cs.KEY_QUALIFIED_NAME]): n for n in NODES}
        self.glosses: dict[str, PropertyDict] = {}
        self.annotates: set[tuple[str, str]] = set()
        self.mentions: set[tuple[str, str]] = set()
        self.writes: list[tuple[str, PropertyDict]] = []
        self.root = root
        # When set, the subject is gone by the time the write statement runs.
        self.vanish_on_write = False

    def _gloss_row(self, key: str) -> ResultRow:
        row: ResultRow = dict(self.glosses[key])
        row[cs.KEY_QUALIFIED_NAME] = key
        row[cs.KEY_MENTIONS] = [qn for g, qn in self.mentions if g == key]
        return row

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        p = params or {}
        out: list[ResultRow] = []
        if query == cq.CYPHER_PROJECT_ROOT_PATH:
            return [{cs.KEY_ROOT_PATH: self.root}]
        if query in (cq.CYPHER_GRAPH_RESOLVE_NAME, cq.CYPHER_GRAPH_RESOLVE_LOCATION):
            assert p[cs.KEY_PROJECT_PREFIX] == f"{P}.", "every read is project-scoped"
        if query == cq.CYPHER_GRAPH_RESOLVE_NAME:
            for n in self.nodes.values():
                q = str(n[cs.KEY_QUALIFIED_NAME])
                if (
                    q == p[cs.KEY_QN]
                    or q.endswith(str(p[cs.KEY_SUFFIX]))
                    or n[cs.KEY_NAME] == p[cs.KEY_NAME]
                ):
                    out.append(n)
        elif query == cq.CYPHER_GRAPH_RESOLVE_LOCATION:
            line = int(p[cs.KEY_LINE])  # type: ignore[arg-type]
            for n in self.nodes.values():
                if n[cs.KEY_PATH] == p[cs.KEY_PATH] and int(
                    n[cs.KEY_START_LINE]  # type: ignore[arg-type]
                ) <= line <= int(n[cs.KEY_END_LINE]):  # type: ignore[arg-type]
                    out.append(n)
        elif query == cq.CYPHER_GLOSS_VARIANTS:
            prefix = str(p[cs.KEY_VARIANT_PREFIX])
            for n in self.nodes.values():
                q = str(n[cs.KEY_QUALIFIED_NAME])
                if q == p[cs.KEY_QN] or q.startswith(prefix):
                    out.append({**n, cs.KEY_DECORATORS: n.get(cs.KEY_DECORATORS)})
        elif query == cq.CYPHER_GLOSS_TARGET:
            n = self.nodes.get(str(p[cs.KEY_QN]))
            if n is not None:
                out.append(
                    {
                        cs.KEY_TARGET_HASH: n.get(cs.KEY_ANCHOR_HASH),
                        cs.KEY_NAME: n.get(cs.KEY_NAME),
                        cs.KEY_PATH: n.get(cs.KEY_PATH),
                        cs.KEY_START_LINE: n.get(cs.KEY_START_LINE),
                        cs.KEY_END_LINE: n.get(cs.KEY_END_LINE),
                    }
                )
        elif query == cq.CYPHER_GLOSS_READ:
            key = str(p[cs.KEY_QN])
            if key in self.glosses:
                out.append(self._gloss_row(key))
        elif query == cq.CYPHER_GLOSSES_ANNOTATING:
            out = [self._gloss_row(g) for g, qn in self.annotates if qn == p[cs.KEY_QN]]
        elif query == cq.CYPHER_GLOSSES_MENTIONING:
            out = [self._gloss_row(g) for g, qn in self.mentions if qn == p[cs.KEY_QN]]
        elif query in (cq.CYPHER_GLOSSES_ORPHANED_ON, cq.CYPHER_GLOSSES_ORPHANED_UNDER):
            attached = {g for g, _qn in self.annotates}
            under = query == cq.CYPHER_GLOSSES_ORPHANED_UNDER

            def in_project(props: PropertyDict) -> bool:
                recorded = props.get(cs.KEY_PROJECT)
                if recorded is not None:
                    return recorded == p[cs.KEY_PROJECT_NAME]
                return str(props.get(cs.KEY_TARGET_QN, "")).startswith(
                    str(p[cs.KEY_PROJECT_PREFIX])
                )

            def names_target(props: PropertyDict) -> bool:
                qn = str(props.get(cs.KEY_TARGET_QN, ""))
                if under:
                    return qn == p[cs.KEY_QN] or qn.startswith(
                        str(p[cs.KEY_VARIANT_PREFIX])
                    )
                return qn == p[cs.KEY_QN] or qn.endswith(str(p[cs.KEY_SUFFIX]))

            out = [
                self._gloss_row(g)
                for g, props in self.glosses.items()
                if in_project(props) and names_target(props) and g not in attached
            ]
        elif query == cq.CYPHER_GLOSS_MENTION_ANCHORS:
            # The mention pass (issue #3230): attached notes that mention
            # anything, with the edges they have now.
            attached = {g for g, _qn in self.annotates}
            out = [
                {**row, cs.KEY_ATTACHED: row[cs.KEY_MENTIONS]}
                for g, props in self.glosses.items()
                if g in attached and props.get(cs.KEY_MENTION_QNS)
                for row in [self._gloss_row(g)]
            ]
        elif query in (
            cq.CYPHER_DEFINITIONS_BY_QNS,
            cq.CYPHER_DEFINITIONS_BY_ANCHOR_HASH,
        ):
            by_qn = query == cq.CYPHER_DEFINITIONS_BY_QNS
            wanted = {str(v) for v in p[cs.KEY_QNS if by_qn else cs.KEY_HASHES]}  # type: ignore[union-attr]
            out = [
                {
                    cs.KEY_QUALIFIED_NAME: qn,
                    cs.KEY_ANCHOR_HASH: n.get(cs.KEY_ANCHOR_HASH),
                }
                for qn, n in self.nodes.items()
                if (qn if by_qn else n.get(cs.KEY_ANCHOR_HASH)) in wanted
                and (by_qn or qn.startswith(str(p[cs.KEY_PROJECT_PREFIX])))
            ]
        else:
            raise AssertionError(f"unexpected query: {query[:60]}")
        # Deliberately unsorted: the tools must sort.
        return list(reversed(out))

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        """The single write statement, all or nothing.

        Mirrors the real query's gate: the subject and EVERY mentioned
        definition must be present, or the row is dropped before any MERGE
        and nothing changes. `ON CREATE SET` keeps the first author and
        creation time; every other property is replaced (a null unsets it).
        """
        p = params or {}
        self.writes.append((query, p))
        if query == cq.CYPHER_GLOSS_SET_MENTIONS:
            self._set_mentions(p)
            return
        if query != cq.CYPHER_GLOSS_WRITE:
            raise AssertionError(f"unexpected write: {query[:60]}")
        key = str(p[cs.KEY_QN])
        prefix = str(p[cs.KEY_PROJECT_PREFIX])
        target = str(p[cs.KEY_TARGET_QN])
        wanted = [str(m) for m in p[cs.KEY_MENTION_QNS]]  # type: ignore[union-attr]
        present = [
            qn for qn in [target, *wanted] if qn in self.nodes and qn.startswith(prefix)
        ]
        if self.vanish_on_write or len(present) != 1 + len(wanted):
            return
        created = {
            k: p[k]
            for k in (cs.KEY_CREATED_BY, cs.KEY_CREATED_AT)
            if key not in self.glosses
        }
        kept = {
            k: v
            for k, v in self.glosses.get(key, {}).items()
            if k in (cs.KEY_CREATED_BY, cs.KEY_CREATED_AT)
        }
        skip = {
            cs.KEY_QN,
            cs.KEY_PROJECT_PREFIX,
            cs.KEY_PROJECT_NAME,
            cs.KEY_CREATED_BY,
            cs.KEY_CREATED_AT,
        }
        self.glosses[key] = {
            **kept,
            **created,
            **{k: v for k, v in p.items() if k not in skip and v is not None},
            # `g.project = $project_name`: the parameter lands on the node
            # under the property name.
            cs.KEY_PROJECT: p[cs.KEY_PROJECT_NAME],
        }
        # A fresh write against a name is EXACT at that name: any earlier
        # subject edge (a note that had MOVED) is dropped and the repair
        # state cleared, mirroring the statement.
        self.annotates = {(g, qn) for g, qn in self.annotates if g != key}
        self.annotates.add((key, target))
        self.glosses[key].pop(cs.KEY_MOVED_FROM, None)
        self.glosses[key].pop(cs.KEY_CANDIDATE_QNS, None)
        # A repeat write replaces the note's mentions.
        self.mentions = {(g, qn) for g, qn in self.mentions if g != key}
        for qn in wanted:
            self.mentions.add((key, qn))

    def _set_mentions(self, p: PropertyDict) -> None:
        """The mention pass's write, with the real statement's two gates: the
        note still carries the nonce the pass read, and every followed key
        still names a definition carrying that hash. Else nothing changes."""
        key = str(p[cs.KEY_QN])
        props = self.glosses[key]
        if props.get(cs.KEY_WRITE_ID, "") != p[cs.KEY_WRITE_ID]:
            return
        separator = str(p[cs.KEY_KEY_SEPARATOR])
        targets = [str(q) for q in p[cs.KEY_ATTACH_QNS] if str(q) in self.nodes]  # type: ignore[union-attr]
        for attach_key in p[cs.KEY_ATTACH_KEYS]:  # type: ignore[union-attr]
            qn, _sep, anchor_hash = str(attach_key).partition(separator)
            if self.nodes.get(qn, {}).get(cs.KEY_ANCHOR_HASH) != anchor_hash:
                return
            targets.append(qn)
        for name in (
            cs.KEY_MENTION_QNS,
            cs.KEY_MENTION_HASHES,
            cs.KEY_MENTION_QUOTES,
            cs.KEY_MENTIONS_LOST,
        ):
            if p[name] is None:
                props.pop(name, None)
            else:
                props[name] = p[name]
        self.mentions = {(g, qn) for g, qn in self.mentions if g != key}
        self.mentions |= {(key, qn) for qn in targets}


def _write(graph: FakeGraph, target: str, **kw: Any) -> Any:
    args = {"body": BODY, "kind": cs.GlossKind.SAFETY_PRECONDITION.value}
    args.update(kw)
    return gloss.write_gloss(graph.fetch_all, graph.execute_write, P, target, **args)


def _is_refusal(result: Any) -> bool:
    return isinstance(result, dict) and cs.DICT_KEY_ERROR in result


# --- writing -----------------------------------------------------------------


def test_a_note_on_an_exact_qualified_name_is_stored_with_its_edges() -> None:
    graph = FakeGraph()
    row = _write(graph, RUN, mentions=VALIDATE)
    assert not _is_refusal(row)
    key = row["qualified_name"]
    assert key.startswith(cs.GLOSS_ID_PREFIX)
    assert row["target_qn"] == RUN
    assert row["anchor_state"] == cs.GlossAnchorState.EXACT.value
    assert row["target_hash"] == "fp-run"
    assert row["kind"] == cs.GlossKind.SAFETY_PRECONDITION.value
    assert row["status"] == cs.GLOSS_STATUS_ACCEPTED
    assert row["created_by"] == cs.GLOSS_DEFAULT_AUTHOR
    assert row["body"] == BODY
    assert row["mentions"] == [VALIDATE]
    assert graph.annotates == {(key, RUN)}
    assert graph.mentions == {(key, VALIDATE)}
    # The note carries its own record of what it is attached to, which the
    # post-sync re-anchor pass rebuilds the edges from.
    assert graph.glosses[key][cs.KEY_TARGET_QN] == RUN
    assert graph.glosses[key][cs.KEY_MENTION_QNS] == [VALIDATE]


def test_the_same_note_twice_is_one_node() -> None:
    graph = FakeGraph()
    first = _write(graph, RUN)
    second = _write(graph, RUN)
    assert first["qualified_name"] == second["qualified_name"]
    assert len(graph.glosses) == 1


def test_a_bare_name_matching_several_definitions_is_refused_with_candidates() -> None:
    graph = FakeGraph()
    result = _write(graph, "get")
    assert _is_refusal(result)
    assert "2 definitions" in result[cs.DICT_KEY_ERROR]
    assert [c["qualified_name"] for c in result["candidates"]] == [
        STORE_GET,
        UTIL_GET,
    ]
    assert graph.writes == []


def test_an_unknown_target_is_refused_and_writes_nothing() -> None:
    graph = FakeGraph()
    result = _write(graph, "nothing_here")
    assert _is_refusal(result)
    assert "nothing_here" in result[cs.DICT_KEY_ERROR]
    assert "candidates" not in result
    assert graph.writes == []


def test_an_unknown_kind_is_refused_naming_the_kinds() -> None:
    graph = FakeGraph()
    result = _write(graph, RUN, kind="todo")
    assert _is_refusal(result)
    for kind in cs.GlossKind:
        assert kind.value in result[cs.DICT_KEY_ERROR]
    assert graph.writes == []


def test_an_unresolvable_mention_refuses_the_whole_write() -> None:
    graph = FakeGraph()
    result = _write(graph, RUN, mentions=f"{VALIDATE}, get")
    assert _is_refusal(result)
    assert "'get'" in result[cs.DICT_KEY_ERROR]
    assert graph.writes == [], "resolution happens before any write"


def test_a_location_anchors_to_the_innermost_definition() -> None:
    graph = FakeGraph()
    row = _write(graph, "app.py:12")
    # Line 12 is inside the module (1-20), the class (10-18) and the method
    # (11-13); the method is what the line "is in".
    assert row["target_qn"] == STORE_GET
    assert row["target_hash"] == "fp-store-get"


def test_a_repeat_write_replaces_the_mentions() -> None:
    graph = FakeGraph()
    first = _write(graph, RUN, mentions=VALIDATE)
    key = first["qualified_name"]
    assert graph.mentions == {(key, VALIDATE)}
    changed = _write(graph, RUN, mentions=UTIL_GET)
    assert changed["mentions"] == [UTIL_GET]
    assert graph.mentions == {(key, UTIL_GET)}
    cleared = _write(graph, RUN)
    assert cleared["mentions"] == []
    assert graph.mentions == set()


# --- reading -----------------------------------------------------------------


def test_read_separates_notes_on_a_symbol_from_notes_that_mention_it() -> None:
    graph = FakeGraph()
    on_run = _write(graph, RUN, mentions=VALIDATE)
    on_validate = _write(graph, VALIDATE, body="pure; no I/O")
    about_validate = gloss.glosses_for(graph.fetch_all, P, VALIDATE)
    assert about_validate["target"]["qualified_name"] == VALIDATE
    assert [g["qualified_name"] for g in about_validate["annotating"]] == [
        on_validate["qualified_name"]
    ]
    assert [g["qualified_name"] for g in about_validate["mentioning"]] == [
        on_run["qualified_name"]
    ]
    about_run = gloss.glosses_for(graph.fetch_all, P, RUN)
    assert [g["qualified_name"] for g in about_run["annotating"]] == [
        on_run["qualified_name"]
    ]
    assert about_run["mentioning"] == []


def test_read_on_a_gone_definition_returns_its_orphaned_notes_with_the_error() -> None:
    # Stage four of #1808: a note whose definition's name is gone is LOST or
    # AMBIGUOUS and attached to nothing, so the read that used to find it
    # attached would report "no definition" and nothing else. The refusal
    # stands (the name does not resolve, and nothing is re-bound), and the
    # notes written against that exact name come back with it, state and
    # candidates included, so the orphaning is visible rather than silent.
    graph = FakeGraph()
    gone = f"{P}.app.removed"
    graph.glosses["gloss:lost"] = {
        cs.KEY_TARGET_QN: gone,
        cs.KEY_BODY: "b1",
        cs.KEY_CREATED_AT: "2026-09-13T10:00:00+00:00",
        cs.KEY_ANCHOR_STATE: cs.GlossAnchorState.LOST.value,
    }
    graph.glosses["gloss:amb"] = {
        cs.KEY_TARGET_QN: gone,
        cs.KEY_BODY: "b2",
        cs.KEY_CREATED_AT: "2026-09-13T09:00:00+00:00",
        cs.KEY_ANCHOR_STATE: cs.GlossAnchorState.AMBIGUOUS.value,
        cs.KEY_CANDIDATE_QNS: [UTIL_GET, STORE_GET],
    }
    # A note on the same old name that has since MOVED is attached, so it is
    # not orphaned and must not appear here.
    graph.glosses["gloss:moved"] = {
        cs.KEY_TARGET_QN: RUN,
        cs.KEY_MOVED_FROM: gone,
        cs.KEY_BODY: "b3",
        cs.KEY_CREATED_AT: "2026-09-13T08:00:00+00:00",
        cs.KEY_ANCHOR_STATE: cs.GlossAnchorState.MOVED.value,
    }
    graph.annotates.add(("gloss:moved", RUN))
    result = gloss.glosses_for(graph.fetch_all, P, gone)
    assert _is_refusal(result)
    assert cs.KEY_CANDIDATES not in result
    orphaned = result[cs.KEY_ORPHANED]
    assert [g["qualified_name"] for g in orphaned] == ["gloss:amb", "gloss:lost"]
    assert orphaned[0]["anchor_state"] == cs.GlossAnchorState.AMBIGUOUS.value
    assert orphaned[0]["candidate_qns"] == [STORE_GET, UTIL_GET], "sorted"
    assert orphaned[1]["anchor_state"] == cs.GlossAnchorState.LOST.value
    assert orphaned[1]["candidate_qns"] == []


# --- the MCP surface ----------------------------------------------------------


@pytest.fixture(params=["asyncio"])
def anyio_backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def _registry(graph: FakeGraph, tmp_path: Path) -> MCPToolsRegistry:
    ingestor = MagicMock()
    ingestor.fetch_all.side_effect = graph.fetch_all
    ingestor.execute_write.side_effect = graph.execute_write
    ingestor.list_projects.return_value = [P, "other"]
    with patch("codebase_rag.mcp.tools.load_parsers", return_value=({}, {})):
        return MCPToolsRegistry(
            project_root=str(tmp_path), ingestor=ingestor, cypher_gen=MagicMock()
        )


@pytest.mark.anyio
async def test_mcp_annotate_writes_and_glosses_reads_it_back(tmp_path: Path) -> None:
    graph = FakeGraph()
    registry = _registry(graph, tmp_path)
    row = await registry.annotate(
        target=RUN,
        body=BODY,
        kind=cs.GlossKind.INVARIANT.value,
        mentions=VALIDATE,
        project=P,
    )
    assert not _is_refusal(row)
    assert graph.annotates == {(row["qualified_name"], RUN)}
    read = await registry.glosses(target=VALIDATE, project=P)
    assert [g["qualified_name"] for g in read["mentioning"]] == [row["qualified_name"]]


@pytest.mark.anyio
async def test_mcp_refuses_both_tools_while_the_graph_is_partial(
    tmp_path: Path,
) -> None:
    """A partial graph makes an ambiguous name look unique, so a note written
    against it lands on the wrong definition; both tools refuse like every
    other graph reader, and the write never reaches the store."""
    graph = FakeGraph()
    registry = _registry(graph, tmp_path)
    registry._graph_incomplete = True
    registry._incomplete_project = P
    written = await registry.annotate(
        target=RUN, body=BODY, kind=cs.GlossKind.INVARIANT.value, project=P
    )
    read = await registry.glosses(target=RUN, project=P)
    assert _is_refusal(written)
    assert _is_refusal(read)
    assert graph.writes == []
    # The control: the same registry with the flag clear writes.
    registry._graph_incomplete = False
    registry._incomplete_project = None
    ok = await registry.annotate(
        target=RUN, body=BODY, kind=cs.GlossKind.INVARIANT.value, project=P
    )
    assert not _is_refusal(ok)
    assert len(graph.glosses) == 1


# --- surviving an incremental re-parse -----------------------------------------


class _RecordingStore:
    def __init__(self) -> None:
        self.writes: list[str] = []
        self.fail = False
        # When set, the store reports one note the name tier left unattached
        # (no comparable hash), so the repair tier has something to mark.
        self.unanchored: list[ResultRow] = []
        # When set, attached notes whose mentions the mention pass places.
        self.mentioning: list[ResultRow] = []

    def fetch_all(self, query: str, params: PropertyDict | None = None) -> list:
        if query == cq.CYPHER_UNANCHORED_GLOSSES:
            return list(self.unanchored)
        if query == cq.CYPHER_GLOSS_MENTION_ANCHORS:
            return list(self.mentioning)
        return []

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        if self.fail:
            raise RuntimeError("store down")
        self.writes.append(query)

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        return None

    def ensure_relationship_batch(self, *args: object, **kwargs: object) -> None:
        return None

    def flush_all(self) -> None:
        return None


def test_reanchoring_rebuilds_edges_from_the_notes_own_record(tmp_path: Path) -> None:
    # The statements read the note's recorded names, not a captured edge set,
    # so a rebuild that recreated the definitions (or a capture that could
    # not be read) still ends with every note attached.
    store = _RecordingStore()
    store.unanchored = [
        {
            cs.KEY_QUALIFIED_NAME: "gloss:orphan",
            cs.KEY_TARGET_QN: f"{P}.gone.f",
            cs.KEY_TARGET_HASH: None,
            cs.KEY_ANCHOR_STATE: cs.GlossAnchorState.EXACT.value,
            cs.KEY_PROJECT: P,
        }
    ]
    # An attached note whose one mention has no edge now: the mention pass
    # rebuilds its edges (here, marks the mention lost: nothing carries it).
    store.mentioning = [
        {
            cs.KEY_QUALIFIED_NAME: "gloss:attached",
            cs.KEY_TARGET_QN: RUN,
            cs.KEY_PROJECT: P,
            cs.KEY_MENTION_QNS: [VALIDATE],
            cs.KEY_ATTACHED: [],
        }
    ]
    # The repair and the mention pass cover the syncing project's notes only
    # (issue #3236).
    updater = GraphUpdater(
        ingestor=store,  # type: ignore[arg-type]
        repo_path=tmp_path,
        parsers={},
        queries={},
        project_name=P,
    )
    updater._reanchor_glosses()
    # Name tier first; then the repair tier places or marks what the name
    # tier left unattached (here: one note with no comparable hash, marked
    # LOST); then the mentions, so a note that has just MOVED gets its
    # MENTIONS edges back in the same run; then grading.
    assert store.writes == [
        cq.CYPHER_REANCHOR_GLOSSES,
        cq.CYPHER_GLOSS_MARK,
        cq.CYPHER_GLOSS_SET_MENTIONS,
        cq.CYPHER_GRADE_GLOSS_ANCHORS,
    ]
    assert "g.target_qn" in cq.CYPHER_REANCHOR_GLOSSES
    assert "g.mention_qns" in cq.CYPHER_GLOSS_MENTION_ANCHORS
    # Only an unattached note is re-anchored; an attached one is left alone.
    assert "WHERE subjects = 0" in cq.CYPHER_REANCHOR_GLOSSES


def test_grading_compares_the_recorded_hash_with_the_subjects_current_one() -> None:
    # After re-anchoring, a note whose recorded hash no longer matches the
    # subject's `anchor_hash` reads STALE; a match reads EXACT again; a
    # subject or note without a hash is left as it is, never guessed at.
    q = cq.CYPHER_GRADE_GLOSS_ANCHORS
    assert "g.target_hash = t.anchor_hash" in q
    assert f"ELSE '{cs.GlossAnchorState.STALE.value}' END" in q
    # A note that followed its definition to a new name stays MOVED while the
    # hashes agree: `moved_from` is what keeps the move visible.
    assert (
        f"CASE WHEN g.moved_from IS NULL\n          THEN '{cs.GlossAnchorState.EXACT.value}' "
        f"ELSE '{cs.GlossAnchorState.MOVED.value}' END" in q
    )
    assert "g.target_hash IS NOT NULL AND t.anchor_hash IS NOT NULL" in q
    # A note that recorded a pre-format hash (stage two wrote the clone
    # skeleton) is not comparable and is left alone, not read as STALE.
    assert f"g.target_hash STARTS WITH '{cs.ANCHOR_HASH_VERSION}'" in q
    assert "SET g.anchor_state" in q
    assert "DELETE" not in q


def test_a_full_rebuild_ends_by_reanchoring_the_notes(tmp_path: Path) -> None:
    # The finding this pins: a forced rebuild whose inbound-edge capture failed
    # deleted and recreated the definitions with nothing to restore, leaving
    # every note unattached. The re-anchor pass runs at the end of the run.
    from codebase_rag.parser_loader import load_parsers

    (tmp_path / "m.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    parsers, queries = load_parsers()
    store = _RecordingStore()
    store.fetch_all = lambda query, params=None: (_ for _ in ()).throw(  # type: ignore[method-assign]
        RuntimeError("graph down")
    )
    updater = GraphUpdater(
        ingestor=store,  # type: ignore[arg-type]
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        project_name=P,
    )
    with patch.object(GraphUpdater, "_reanchor_glosses", autospec=True) as reanchor:
        updater.run(force=True)
    reanchor.assert_called_once()


# --- the text-quote anchor at write time (stage five) ------------------------

APP_PY = (
    "import os\n\n\ndef run(v):\n    y = helper(v)\n    return y * 2\n\n\n" + "\n" * 12
)


def _reader(files: dict[str, str]) -> tuple[list[tuple[str, str]], Any]:
    from codebase_rag.gloss_anchor import ParsedSource, parse_source
    from codebase_rag.parser_loader import load_parsers

    parsers, _ = load_parsers()
    calls: list[tuple[str, str]] = []

    def read(project: str, path: str) -> ParsedSource | None:
        calls.append((project, path))
        text = files.get(path)
        if text is None:
            return None
        return ParsedSource(text, parse_source(parsers, Path(path), text))

    return calls, read


def test_a_note_records_its_subjects_text_quote_when_the_source_is_readable() -> None:
    from codebase_rag.gloss_anchor import text_anchor

    graph = FakeGraph()
    calls, read = _reader({"app.py": APP_PY})
    row = _write(graph, RUN, read_source=read)
    assert not _is_refusal(row)
    stored = graph.glosses[row["qualified_name"]]
    # Expected from a parse of its own, so the reader's call list stays
    # what the write alone produced.
    _other_calls, parse_only = _reader({"app.py": APP_PY})
    parsed = parse_only(P, "app.py")
    assert parsed is not None
    assert parsed.tree is not None
    expected = text_anchor(parsed, "run", 3, 8)
    assert expected is not None
    assert stored[cs.KEY_ANCHOR_QUOTE] == expected.quote
    assert stored[cs.KEY_ANCHOR_PREFIX] == expected.prefix
    assert stored[cs.KEY_ANCHOR_SUFFIX] == expected.suffix
    assert calls == [(P, "app.py")]


class TestPropertyDescriptors:
    """A property's getter, setter and deleter share one qualified name; the
    registry names the later members `x@<line>`, which shifts with the
    file. `#getter`, `#setter` and `#deleter` name them stably (issue
    #1808)."""

    def test_each_descriptor_names_its_member(self) -> None:
        graph = FakeGraph()
        for descriptor, expected in (
            ("getter", f"{STORE}.x"),
            ("setter", f"{STORE}.x@16"),
            ("deleter", f"{STORE}.x@18"),
        ):
            found = gloss.resolve_one(graph.fetch_all, P, f"{STORE}.x#{descriptor}")
            assert not gloss._is_refusal(found), found
            assert found["qualified_name"] == expected  # type: ignore[index]
        # The dotted-suffix form resolves the base the same way.
        found = gloss.resolve_one(graph.fetch_all, P, "Store.x#setter")
        assert found["qualified_name"] == f"{STORE}.x@16"  # type: ignore[index]

    def test_a_note_on_a_gone_member_is_reported_orphaned(self) -> None:
        """The note filed through `x#setter` sits on `x@16`; once the setter
        is gone the descriptor target no longer resolves, and the read
        must still surface the orphaned note (bot review)."""
        graph = FakeGraph()
        stored = gloss.write_gloss(
            graph.fetch_all,
            graph.execute_write,
            P,
            f"{STORE}.x#setter",
            "validates before storing",
            "invariant",
        )
        assert not gloss._is_refusal(stored), stored
        gone = f"{STORE}.x@16"
        del graph.nodes[gone]
        graph.annotates = {(g, qn) for g, qn in graph.annotates if qn != gone}
        result = gloss.glosses_for(graph.fetch_all, P, f"{STORE}.x#setter")
        assert gloss._is_refusal(result)
        assert ".setter" in result[cs.DICT_KEY_ERROR]  # type: ignore[index]
        orphaned = result[cs.KEY_ORPHANED]  # type: ignore[typeddict-item]
        assert [g["target_qn"] for g in orphaned] == [gone]
        # The deleter's note is still attached, so it is not orphaned.
        graph.annotates.add(("gloss:kept", f"{STORE}.x@18"))
        graph.glosses["gloss:kept"] = {
            cs.KEY_TARGET_QN: f"{STORE}.x@18",
            cs.KEY_BODY: "b",
        }
        again = gloss.glosses_for(graph.fetch_all, P, f"{STORE}.x#setter")
        assert [g["target_qn"] for g in again[cs.KEY_ORPHANED]] == [gone]  # type: ignore[typeddict-item]
