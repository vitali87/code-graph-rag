from __future__ import annotations

from pathlib import Path

from check_isolation_helpers import (
    PROJECT,
    _check,
    _state,
    _write,
)

from codebase_rag import constants as cs
from codebase_rag.check_isolation import IsolationGuard
from evals.cgr_graph import _StatefulIngestor

# --- what the restore must not commit -----------------------------------------


class _BufferingStore:
    """A store with production's buffering semantics, over the eval double.

    `MemgraphIngestor` queues batch writes and applies them at `flush_all`
    (or at `batch_size`), while `execute_write` goes straight through. The
    eval double writes batches through immediately and its `flush_all` is a
    no-op, so it cannot express a re-ingest that raised with writes still
    queued -- the case where the restore's own flush would commit a failed
    parse (issue #1718, greptile-local).
    """

    def __init__(self, inner: _StatefulIngestor) -> None:
        self._inner = inner
        self.node_buffer: list[tuple[str, dict]] = []
        self._rel_groups: dict[tuple, list[tuple]] = {}
        self._rel_count = 0

    def fetch_all(self, query: str, params: dict | None = None) -> list:
        return self._inner.fetch_all(query, params)

    def execute_write(self, query: str, params: dict | None = None) -> None:
        self._inner.execute_write(query, params)

    def ensure_node_batch(self, label: str, properties: dict) -> None:
        self.node_buffer.append((label, dict(properties)))

    def ensure_relationship_batch(
        self,
        from_spec: tuple,
        rel_type: str,
        to_spec: tuple,
        properties: dict | None = None,
    ) -> None:
        self._rel_groups.setdefault((from_spec[0], rel_type, to_spec[0]), []).append(
            (from_spec, rel_type, to_spec, properties)
        )
        self._rel_count += 1

    def flush_all(self) -> None:
        for label, props in self.node_buffer:
            self._inner.ensure_node_batch(label, props)
        self.node_buffer.clear()
        for rows in self._rel_groups.values():
            for from_spec, rel_type, to_spec, properties in rows:
                self._inner.ensure_relationship_batch(
                    from_spec, rel_type, to_spec, properties
                )
        self._rel_groups.clear()
        self._rel_count = 0


def test_a_failed_reingests_queued_writes_are_not_committed_by_the_restore(
    indexed: tuple[Path, _StatefulIngestor],
) -> None:
    """The restore flushes, so it must first drop what the failed run queued.

    A re-ingest that raises after its first write leaves parsed entities in
    the store's buffer. The restore issues its deletes immediately and then
    flushes its own re-emissions; without dropping the buffer, that flush
    commits the failed parse straight after the deletes meant to remove it.
    """
    root, inner = indexed
    store = _BufferingStore(inner)
    guard = IsolationGuard(store, PROJECT, root)
    before = _state(inner)

    guard.capture(["pkg/util.py"])
    # What a re-ingest does: delete the subtree, then queue the re-parse.
    store.execute_write(
        cs.CYPHER_DELETE_MODULE,
        {
            cs.KEY_PATH: "pkg/util.py",
            cs.KEY_PROJECT_NAME: PROJECT,
            cs.KEY_PROJECT_PREFIX: PROJECT + ".",
            cs.KEY_NESTED_PROJECTS: [],
        },
    )
    store.ensure_node_batch(
        cs.NodeLabel.FUNCTION.value,
        {
            cs.KEY_QUALIFIED_NAME: f"{PROJECT}.pkg.util.assist",
            cs.KEY_PATH: "pkg/util.py",
        },
    )
    # The re-parse raises here; nothing is flushed.

    guard.restore()

    assert (
        cs.NodeLabel.FUNCTION.value,
        f"{PROJECT}.pkg.util.assist",
    ) not in inner.nodes
    assert _state(inner) == before


def test_a_key_the_check_added_to_a_surviving_node_is_removed(
    indexed: tuple[Path, _StatefulIngestor],
) -> None:
    """The batch write merges (`SET n += props`), so re-emitting a captured
    node restores its keys but keeps any the check added. A File node at a
    scope path survives the check, so it is exactly that case (bot review):
    the restore must set its captured properties verbatim."""
    root, store = indexed
    file_label = cs.NodeLabel.FILE.value
    file_node = next(
        node
        for node, props in store.nodes.items()
        if node[0] == file_label
        and str(props.get(cs.KEY_ABSOLUTE_PATH, "")).endswith("pkg/util.py")
    )
    captured_props = dict(store.nodes[file_node])
    before = _state(store)
    guard = IsolationGuard(store, PROJECT, root)

    guard.capture(["pkg/util.py"])
    # What a merge-write during the check does to a surviving node.
    store.ensure_node_batch(file_label, {**captured_props, "added_by_the_check": True})
    assert store.nodes[file_node]["added_by_the_check"] is True
    guard.restore()

    assert store.nodes[file_node] == captured_props
    assert _state(store) == before


def test_the_finding_cleanup_spares_another_projects_findings(
    indexed: tuple[Path, _StatefulIngestor],
) -> None:
    """Findings are keyed on a repo-relative path, and two projects in the
    shared graph can hold the same one. The cleanup must scope by project
    the way the module delete beside it does, or an isolated check on one
    project deletes the sibling's findings (greptile-local, #1718).

    What this can and cannot prove: the eval store dispatches on query
    IDENTITY, so editing the Cypher's text makes it match no case and do
    nothing, which passes this test for the wrong reason. It therefore
    discriminates against the store's MODELLING of the query (mutating the
    project test out of `_delete_check_findings` reddens it), while the
    production Cypher's own scoping is covered by the integration test.
    """
    root, store = indexed
    mine = (cs.NodeLabel.CODE_SMELL.value, f"{PROJECT}.pkg.util.3.0.bare_except")
    theirs = (cs.NodeLabel.CODE_SMELL.value, "other.pkg.util.3.0.bare_except")
    for label, qn in (mine, theirs):
        store.ensure_node_batch(
            label, {cs.KEY_QUALIFIED_NAME: qn, cs.KEY_PATH: "pkg/util.py"}
        )
    guard = IsolationGuard(store, PROJECT, root)

    guard.capture(["pkg/util.py"])
    guard.restore()

    assert theirs in store.nodes, "the sibling project's finding was deleted"
    assert mine not in store.nodes, (
        "this project's uncaptured finding should have been cleaned up, "
        "or the test proves nothing about scoping"
    )


def test_a_shared_node_another_project_anchors_survives_the_restore(
    indexed: tuple[Path, _StatefulIngestor],
) -> None:
    """Newly reachable from the scope is not newly created (bot review).

    `requests` already exists, imported by another project's module; the
    edit makes this project import it too, so the restore finds it reachable
    from the scope and outside the capture. Deleting it globally would take
    the other project's import with it. `numpy` is the control: nothing else
    anchors it, so it is the check's own and must go.
    """
    root, store = indexed
    ext = cs.NodeLabel.EXTERNAL_MODULE.value
    other = ("Module", "other__proj.mod")
    store.ensure_node_batch(other[0], {cs.KEY_QUALIFIED_NAME: other[1]})
    store.ensure_node_batch(ext, {cs.KEY_QUALIFIED_NAME: "requests"})
    store.ensure_relationship_batch(
        (other[0], cs.KEY_QUALIFIED_NAME, other[1]),
        cs.RelationshipType.IMPORTS.value,
        (ext, cs.KEY_QUALIFIED_NAME, "requests"),
    )
    store.flush_all()
    before = _state(store)
    _write(
        root,
        "pkg/util.py",
        "import numpy\nimport requests\n\n\ndef helper(a):\n    return a + 1\n",
    )

    _check(root, store, isolated=True)

    assert (ext, "requests") in store.nodes, "a pre-existing shared node was deleted"
    assert (ext, "numpy") not in store.nodes, "the check's own shared node survived"
    assert _state(store) == before
