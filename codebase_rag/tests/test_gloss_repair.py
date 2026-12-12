"""The repair tiers below the name match (issue #1808, stage four).

The fake store answers exactly the fixed queries `gloss_repair` issues and
raises on anything else, so a lookup the tests do not model cannot pass by
returning an empty list. Its writes are applied to its own state, which is
what lets a second pass be run over the result of the first.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.gloss_anchor import (
    ParsedSource,
    TextAnchor,
    parse_source,
    text_anchor,
)
from codebase_rag.gloss_repair import RepairReport, repair_unanchored
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyDict, ResultRow

A = "alpha"
B = "beta"
H = f"{cs.ANCHOR_HASH_VERSION}deadbeef"
H2 = f"{cs.ANCHOR_HASH_VERSION}cafef00d"
# `note(project=_DERIVED)` records the first segment of the target, which is
# what a real write records for an undotted project name.
_DERIVED = "<derived>"
_PARSERS, _ = load_parsers()


def _parsed(text: str, path: str = "mod.py") -> ParsedSource:
    return ParsedSource(text, parse_source(_PARSERS, Path(path), text))


class FakeStore:
    def __init__(self) -> None:
        # One entry per PHYSICAL definition node: (qualified_name, anchor_hash).
        # Two entries may share a name (a Function and a Method with one qn).
        self.definitions: list[tuple[str, str | None]] = []
        # The span of each physical definition, for the quote tier:
        # (qualified_name, name, path, start_line, end_line, anchor_hash).
        self.spans: list[tuple[str, str | None, str, int, int, str | None]] = []
        # path -> file text, served by `read_source`; a missing path is None.
        self.files: dict[str, str] = {}
        self.source_reads: list[tuple[str, str]] = []
        # Runs once, right after the quote tier's span query has answered.
        self.after_spans: Callable[[], None] | None = None
        # gloss key -> properties, plus the set of attached keys.
        self.glosses: dict[str, PropertyDict] = {}
        # Registered Project nodes, for the legacy-note fallback.
        self.projects: list[str] = []
        self.attached: set[str] = set()
        self.reads: list[tuple[str, PropertyDict | None]] = []
        self.writes: list[tuple[str, PropertyDict | None]] = []
        # Runs once, right after the hash lookup has answered: another
        # updater changing the graph between the pass's read and its write.
        self.after_lookup: Callable[[], None] | None = None

    def define(
        self,
        qn: str,
        anchor_hash: str | None,
        *,
        name: str | None = None,
        path: str | None = None,
        span: tuple[int, int] | None = None,
    ) -> None:
        self.definitions.append((qn, anchor_hash))
        if path is not None and span is not None:
            self.spans.append((qn, name, path, span[0], span[1], anchor_hash))

    def read_source(self, project: str, path: str) -> ParsedSource | None:
        self.source_reads.append((project, path))
        text = self.files.get(path)
        if text is None:
            return None
        return _parsed(text, path)

    def undefine(self, qn: str) -> None:
        self.definitions = [(q, h) for q, h in self.definitions if q != qn]

    def note(
        self,
        key: str,
        target_qn: str,
        target_hash: str | None,
        state: str = cs.GlossAnchorState.EXACT.value,
        attached: bool = False,
        candidate_qns: list[str] | None = None,
        moved_from: str | None = None,
        project: str | None = _DERIVED,
        anchor: TextAnchor | None = None,
    ) -> None:
        if project == _DERIVED:
            project = target_qn.split(".", 1)[0]
        self.glosses[key] = {
            cs.KEY_TARGET_QN: target_qn,
            cs.KEY_TARGET_HASH: target_hash,
            cs.KEY_ANCHOR_STATE: state,
            cs.KEY_CANDIDATE_QNS: candidate_qns,
            cs.KEY_MOVED_FROM: moved_from,
            cs.KEY_PROJECT: project,
            cs.KEY_ANCHOR_QUOTE: anchor.quote if anchor else None,
            cs.KEY_ANCHOR_PREFIX: anchor.prefix if anchor else None,
            cs.KEY_ANCHOR_SUFFIX: anchor.suffix if anchor else None,
        }
        if attached:
            self.attached.add(key)

    def _targets(self, target_hash: str, prefix: str) -> list[str]:
        return [
            q for q, h in self.definitions if h == target_hash and q.startswith(prefix)
        ]

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        self.reads.append((query, params))
        if query == cq.CYPHER_UNANCHORED_GLOSSES:
            rows: list[ResultRow] = [
                {cs.KEY_QUALIFIED_NAME: key, **props}
                for key, props in self.glosses.items()
                if key not in self.attached
            ]
            return list(reversed(rows))  # unsorted on purpose
        if query == cq.CYPHER_LIST_PROJECTS:
            return [
                {cs.KEY_NAME: name, cs.KEY_ROOT_PATH: None} for name in self.projects
            ]
        if query == cq.CYPHER_DEFINITIONS_BY_ANCHOR_HASH:
            assert params is not None
            wanted = set(params[cs.KEY_HASHES])  # type: ignore[arg-type]
            prefix = str(params[cs.KEY_PROJECT_PREFIX])
            out: list[ResultRow] = [
                {cs.KEY_QUALIFIED_NAME: qn, cs.KEY_ANCHOR_HASH: h}
                for qn, h in self.definitions
                if h in wanted and qn.startswith(prefix)
            ]
            if self.after_lookup is not None:
                self.after_lookup()
                self.after_lookup = None
            return out
        if query == cq.CYPHER_DEFINITION_SPANS:
            assert params is not None
            prefix = str(params[cs.KEY_PROJECT_PREFIX])
            spans: list[ResultRow] = [
                {
                    cs.KEY_QUALIFIED_NAME: qn,
                    cs.KEY_NAME: name,
                    cs.KEY_PATH: path,
                    cs.KEY_START_LINE: start,
                    cs.KEY_END_LINE: end,
                    cs.KEY_ANCHOR_HASH: anchor_hash,
                }
                for qn, name, path, start, end, anchor_hash in self.spans
                if qn.startswith(prefix)
            ]
            if self.after_spans is not None:
                self.after_spans()
                self.after_spans = None
            return spans
        if query == cq.CYPHER_GLOSS_READ:
            assert params is not None
            key = str(params[cs.KEY_QN])
            if key not in self.glosses:
                return []
            return [
                {cs.KEY_QUALIFIED_NAME: key, **self.glosses[key], cs.KEY_MENTIONS: []}
            ]
        raise AssertionError(f"unexpected query: {query[:60]}")

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        self.writes.append((query, params))
        assert params is not None
        key = str(params[cs.KEY_QN])
        props = self.glosses[key]
        if query == cq.CYPHER_GLOSS_MOVE:
            # Mirrors the statement: the targets are collected INSIDE the
            # write, and anything but exactly one physical node is a no-op.
            targets = self._targets(
                str(params[cs.KEY_TARGET_HASH]), str(params[cs.KEY_PROJECT_PREFIX])
            )
            if len(targets) != 1:
                return
            # ... and a note that gained a subject since the pass's read is
            # left alone rather than given a second one.
            if key in self.attached:
                return
            new_qn = targets[0]
            origin = props.get(cs.KEY_MOVED_FROM) or props[cs.KEY_TARGET_QN]
            if origin == new_qn:
                props[cs.KEY_MOVED_FROM] = None
                props[cs.KEY_ANCHOR_STATE] = cs.GlossAnchorState.EXACT.value
            else:
                props[cs.KEY_MOVED_FROM] = origin
                props[cs.KEY_ANCHOR_STATE] = cs.GlossAnchorState.MOVED.value
            props[cs.KEY_TARGET_QN] = new_qn
            props[cs.KEY_CANDIDATE_QNS] = None
            self.attached.add(key)
        elif query == cq.CYPHER_GLOSS_MOVE_TO_QN:
            # Mirrors the statement: exactly one PHYSICAL node under the
            # name, at the file, span and hash the index saw, and the note
            # still unattached, or a no-op.
            prefix = str(params[cs.KEY_PROJECT_PREFIX])
            target = str(params[cs.KEY_TARGET_QN])
            targets = [
                q
                for q, _n, p, s, e, h in self.spans
                if q == target
                and q.startswith(prefix)
                and p == params[cs.KEY_PATH]
                and (s, e) == (params[cs.KEY_START_LINE], params[cs.KEY_END_LINE])
                and (h or "") == (params[cs.KEY_ANCHOR_HASH] or "")
            ]
            if len(targets) != 1 or key in self.attached:
                return
            origin = props.get(cs.KEY_MOVED_FROM) or props[cs.KEY_TARGET_QN]
            if origin == target:
                props[cs.KEY_MOVED_FROM] = None
                props[cs.KEY_ANCHOR_STATE] = cs.GlossAnchorState.EXACT.value
            else:
                props[cs.KEY_MOVED_FROM] = origin
                props[cs.KEY_ANCHOR_STATE] = cs.GlossAnchorState.MOVED.value
            props[cs.KEY_TARGET_QN] = target
            props[cs.KEY_CANDIDATE_QNS] = None
            props[cs.KEY_ANCHOR_PREFIX] = params[cs.KEY_ANCHOR_PREFIX]
            props[cs.KEY_ANCHOR_SUFFIX] = params[cs.KEY_ANCHOR_SUFFIX]
            self.attached.add(key)
        elif query == cq.CYPHER_GLOSS_MARK:
            props[cs.KEY_ANCHOR_STATE] = params[cs.KEY_ANCHOR_STATE]
            props[cs.KEY_CANDIDATE_QNS] = params[cs.KEY_CANDIDATE_QNS]
        else:
            raise AssertionError(f"unexpected write: {query[:60]}")


def _run(store: FakeStore, *, with_source: bool = False) -> RepairReport:
    return repair_unanchored(
        store.fetch_all,
        store.execute_write,
        store.read_source if with_source else None,
    )


def _writes(store: FakeStore, query: str) -> list[PropertyDict | None]:
    return [p for q, p in store.writes if q == query]


# --- the three verdicts ------------------------------------------------------


def test_one_definition_with_the_hash_means_the_note_follows_it() -> None:
    store = FakeStore()
    store.define(f"{A}.new.place", H)
    store.note("gloss:1", f"{A}.old.place", H)
    report = _run(store)
    assert report == RepairReport(moved=["gloss:1"], ambiguous=[], lost=[])
    assert _writes(store, cq.CYPHER_GLOSS_MOVE) == [
        {cs.KEY_QN: "gloss:1", cs.KEY_TARGET_HASH: H, cs.KEY_PROJECT_PREFIX: f"{A}."}
    ], "the statement re-validates hash and project itself; no name is passed"
    g = store.glosses["gloss:1"]
    assert g[cs.KEY_ANCHOR_STATE] == cs.GlossAnchorState.MOVED.value
    assert g[cs.KEY_TARGET_QN] == f"{A}.new.place"
    assert g[cs.KEY_MOVED_FROM] == f"{A}.old.place", "the move stays visible"
    assert "gloss:1" in store.attached


def test_two_definitions_with_the_hash_is_ambiguous_and_binds_nothing() -> None:
    store = FakeStore()
    store.define(f"{A}.z.place", H)
    store.define(f"{A}.a.place", H)
    store.note("gloss:1", f"{A}.old.place", H)
    report = _run(store)
    assert report == RepairReport(moved=[], ambiguous=["gloss:1"], lost=[])
    assert _writes(store, cq.CYPHER_GLOSS_MOVE) == []
    assert _writes(store, cq.CYPHER_GLOSS_MARK) == [
        {
            cs.KEY_QN: "gloss:1",
            cs.KEY_ANCHOR_STATE: cs.GlossAnchorState.AMBIGUOUS.value,
            cs.KEY_CANDIDATE_QNS: [f"{A}.a.place", f"{A}.z.place"],
        }
    ], "candidates are sorted, so the same graph gives the same write"
    assert "gloss:1" not in store.attached


def test_no_definition_with_the_hash_is_lost() -> None:
    store = FakeStore()
    store.define(f"{A}.other", H2)
    store.note("gloss:1", f"{A}.old.place", H)
    report = _run(store)
    assert report == RepairReport(moved=[], ambiguous=[], lost=["gloss:1"])
    assert _writes(store, cq.CYPHER_GLOSS_MARK) == [
        {
            cs.KEY_QN: "gloss:1",
            cs.KEY_ANCHOR_STATE: cs.GlossAnchorState.LOST.value,
            cs.KEY_CANDIDATE_QNS: None,
        }
    ]
    assert "gloss:1" not in store.attached


# --- idempotence and scoping -------------------------------------------------


def test_a_second_pass_over_an_unchanged_graph_writes_nothing() -> None:
    store = FakeStore()
    store.define(f"{A}.a.place", H)
    store.define(f"{A}.z.place", H)
    store.note("gloss:amb", f"{A}.old.place", H)
    store.note("gloss:lost", f"{A}.gone", H2)
    _run(store)
    first = len(store.writes)
    assert first == 2
    report = _run(store)
    assert len(store.writes) == first, "an unchanged verdict is not re-written"
    assert report == RepairReport(
        moved=[], ambiguous=["gloss:amb"], lost=["gloss:lost"]
    ), "the report still names them: the state is read, not re-derived"


def test_a_definition_in_another_project_is_never_a_candidate() -> None:
    # Two projects can hold byte-identical functions. A note about alpha's
    # says nothing about beta's, so beta's copy is neither a MOVED target nor
    # an AMBIGUOUS candidate.
    store = FakeStore()
    store.define(f"{B}.same", H)
    store.note("gloss:1", f"{A}.gone", H)
    report = _run(store)
    assert report.lost == ["gloss:1"]
    assert _writes(store, cq.CYPHER_GLOSS_MOVE) == []
    store.define(f"{A}.here", H)
    assert _run(store).moved == ["gloss:1"]
    assert store.glosses["gloss:1"][cs.KEY_TARGET_QN] == f"{A}.here"


# --- the project is recorded, not read off the name --------------------------


# --- physical nodes, not names -----------------------------------------------


# --- a hash that leads back home ---------------------------------------------


def test_a_moved_note_whose_hash_returns_to_its_origin_is_exact_again() -> None:
    # MOVED A -> B; B is gone; A is back with the same hash. Following the
    # hash to A is a return, not a second move: EXACT, and no `moved_from`
    # (local review: it read MOVED from itself).
    store = FakeStore()
    store.define(f"{A}.first", H)
    store.note(
        "gloss:1",
        f"{A}.second",
        H,
        state=cs.GlossAnchorState.MOVED.value,
        moved_from=f"{A}.first",
    )
    assert _run(store).moved == ["gloss:1"]
    g = store.glosses["gloss:1"]
    assert g[cs.KEY_ANCHOR_STATE] == cs.GlossAnchorState.EXACT.value
    assert g[cs.KEY_MOVED_FROM] is None
    assert g[cs.KEY_TARGET_QN] == f"{A}.first"


# --- query shapes -------------------------------------------------------------


# --- the text-quote tier (stage five) ----------------------------------------

# Three non-blank lines follow `run`, the full context window, so growth
# below the window does not move the suffix (a fixed window is a tie-breaker,
# not an anchor: appending code right after a definition changes it).
_ORIGINAL = (
    "import os\n\n\ndef run(v):\n    y = helper(v)\n    return y * 2\n\n\n"
    "def tail():\n    pass\n\n\nclass Other:\n    pass\n"
)
_RENAMED = _ORIGINAL.replace("def run(v):", "def execute(v):")
RUN = f"{A}.mod.run"
EXECUTE = f"{A}.mod.execute"


def _quoted_store(*, source_after: str = _RENAMED) -> FakeStore:
    """A note written on `run` (hash H, quote of its body); `run` is gone and
    `execute` now holds the same body under a different hash."""
    store = FakeStore()
    anchor = text_anchor(_parsed(_ORIGINAL), "run", 4, 6)
    assert anchor is not None
    store.note("n1", RUN, H, anchor=anchor)
    store.define(EXECUTE, H2, name="execute", path="mod.py", span=(4, 6))
    store.files["mod.py"] = source_after
    return store


# `run` renamed to `execute` AND moved to the end of the file, so its
# neighbours differ from the recorded ones; with one body match the context
# is not consulted, and what the note records afterwards is the new context.
_RENAMED_AND_MOVED = (
    "import os\n\n\ndef tail():\n    pass\n\n\nclass Other:\n    pass\n\n\n"
    "def execute(v):\n    y = helper(v)\n    return y * 2\n"
)


def test_a_renamed_definition_is_found_by_its_body_and_followed() -> None:
    store = _quoted_store(source_after=_RENAMED_AND_MOVED)
    store.definitions, store.spans = [], []
    store.define(EXECUTE, H2, name="execute", path="mod.py", span=(12, 14))
    report = _run(store, with_source=True)
    assert report == RepairReport(moved=["n1"], ambiguous=[], lost=[])
    props = store.glosses["n1"]
    assert props[cs.KEY_TARGET_QN] == EXECUTE
    assert props[cs.KEY_MOVED_FROM] == RUN
    assert props[cs.KEY_ANCHOR_STATE] == cs.GlossAnchorState.MOVED.value
    assert "n1" in store.attached
    # The hash is NOT re-recorded: the name is part of it, and a rename is
    # a signature change the grading pass should report as STALE.
    assert props[cs.KEY_TARGET_HASH] == H
    # The neighbours are re-recorded for the new location, not kept.
    recorded = text_anchor(_parsed(_ORIGINAL), "run", 4, 6)
    now = text_anchor(_parsed(_RENAMED_AND_MOVED), "execute", 12, 14)
    assert recorded is not None
    assert now is not None
    assert (now.prefix, now.suffix) != (recorded.prefix, recorded.suffix)
    assert (props[cs.KEY_ANCHOR_PREFIX], props[cs.KEY_ANCHOR_SUFFIX]) == (
        now.prefix,
        now.suffix,
    )


def test_the_hash_tier_is_tried_first_and_the_quote_never_consulted() -> None:
    store = _quoted_store()
    # Another definition still carries the hash: that is a same-name move
    # the hash tier owns, whatever the bodies say.
    store.define(f"{A}.other.run", H)
    report = _run(store, with_source=True)
    assert report.moved == ["n1"]
    assert store.glosses["n1"][cs.KEY_TARGET_QN] == f"{A}.other.run"
    assert store.source_reads == []
    assert all(q != cq.CYPHER_DEFINITION_SPANS for q, _p in store.reads)


def test_identical_bodies_are_told_apart_by_their_neighbours() -> None:
    # `alpha` has the same body as `run` had, appended at the end of the
    # file; `execute` has it where `run` was, between `import os` and `tail`.
    twin = _RENAMED + "\n\ndef alpha(v):\n    y = helper(v)\n    return y * 2\n"
    store = _quoted_store(source_after=twin)
    store.define(
        f"{A}.mod.alpha", "ah1:aaaa", name="alpha", path="mod.py", span=(17, 19)
    )
    report = _run(store, with_source=True)
    assert report.moved == ["n1"]
    assert store.glosses["n1"][cs.KEY_TARGET_QN] == EXECUTE


def test_identical_bodies_and_neighbours_are_ambiguous_and_bind_nothing() -> None:
    # A second file that is a copy of the first under another name: the same
    # body AND the same neighbours, so nothing tells the two apart.
    store = _quoted_store()
    store.files["twin.py"] = _ORIGINAL.replace("def run(v):", "def again(v):")
    store.define(
        f"{A}.mod.again", "ah1:bbbb", name="again", path="twin.py", span=(4, 6)
    )
    report = _run(store, with_source=True)
    assert report == RepairReport(moved=[], ambiguous=["n1"], lost=[])
    props = store.glosses["n1"]
    assert props[cs.KEY_ANCHOR_STATE] == cs.GlossAnchorState.AMBIGUOUS.value
    assert props[cs.KEY_CANDIDATE_QNS] == [f"{A}.mod.again", EXECUTE]
    assert props[cs.KEY_TARGET_QN] == RUN
    assert "n1" not in store.attached


# --- scoped to the syncing project (issue #3236) -------------------------------


def _scoped(
    store: FakeStore, project: str, *, with_source: bool = False
) -> RepairReport:
    return repair_unanchored(
        store.fetch_all,
        store.execute_write,
        store.read_source if with_source else None,
        project_name=project,
    )


def test_a_scoped_pass_leaves_another_projects_notes_alone() -> None:
    # A sync of beta changed beta's definitions only, so alpha's unattached
    # note is neither looked up nor re-graded: the lookups were full-graph
    # scans, paid per project on every sync of every other project.
    store = FakeStore()
    store.define(f"{B}.new", H2)
    store.note("gloss:a", f"{A}.gone", H)
    store.note("gloss:b", f"{B}.old", H2)

    report = _scoped(store, B)

    assert report == RepairReport(moved=["gloss:b"], ambiguous=[], lost=[])
    lookups = [p for q, p in store.reads if q == cq.CYPHER_DEFINITIONS_BY_ANCHOR_HASH]
    assert lookups == [{cs.KEY_HASHES: [H2], cs.KEY_PROJECT_PREFIX: f"{B}."}]
    assert all(p is None or p.get(cs.KEY_QN) != "gloss:a" for _q, p in store.writes), (
        store.writes
    )
    assert store.glosses["gloss:a"][cs.KEY_ANCHOR_STATE] == (
        cs.GlossAnchorState.EXACT.value
    )


def test_an_unscoped_pass_still_repairs_every_project() -> None:
    # Negative: the default stays whole-graph for a caller that asks for it.
    store = FakeStore()
    store.define(f"{A}.here", H)
    store.define(f"{B}.new", H2)
    store.note("gloss:a", f"{A}.gone", H)
    store.note("gloss:b", f"{B}.old", H2)

    assert _run(store).moved == ["gloss:a", "gloss:b"]
