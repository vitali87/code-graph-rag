"""Issue #2396: a dependency removed from a manifest leaves the graph.

An incremental sync re-parsed a changed manifest, but re-parsing only
MERGEs the dependencies still named, so a removed one kept its
DEPENDS_ON_EXTERNAL edge forever while a fresh index of the same files
dropped it.
"""

from __future__ import annotations

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyDict
from evals.cgr_graph import _StatefulIngestor

PROJECT = "proj"

CARGO = '[package]\nname = "demo"\nversion = "0.1.0"\n\n[dependencies]\n{deps}'
BEFORE: dict[str, str] = {
    "src/main.rs": "fn main() {}\n",
    "Cargo.toml": CARGO.format(deps='ryu = "1.0"\nitoa = "1.0"\n'),
    "requirements.txt": "requests==2.31.0\nflask>=3.0\n",
    "web/package.json": (
        '{"name": "web", "dependencies": {"lodash": "^4.17.21", "express": "^4.0.0"}}\n'
    ),
}


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _updater(
    store: _StatefulIngestor, repo: Path, project: str = PROJECT
) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=project,
    )


def _dependencies(store: _StatefulIngestor) -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for edge in store.keyed_edges:
        from_label, from_val, rel, to_label, to_val, _site = edge
        if (
            from_label == cs.NodeLabel.PROJECT
            and from_val == PROJECT
            and rel == cs.RelationshipType.DEPENDS_ON_EXTERNAL
            and to_label == cs.NodeLabel.EXTERNAL_PACKAGE
        ):
            spec = store.props_for(edge).get(cs.KEY_VERSION_SPEC)
            found[str(to_val)] = None if spec is None else str(spec)
    return found


def _packages(store: _StatefulIngestor) -> set[str]:
    return {
        str(uid)
        for (label, uid) in store.nodes
        if label == cs.NodeLabel.EXTERNAL_PACKAGE
    }


class _RecordingIngestor(_StatefulIngestor):
    def __init__(self) -> None:
        super().__init__()
        self.issued: list[str] = []

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        self.issued.append(query)
        super().execute_write(query, params)


def _synced_repo(tmp_path: Path) -> tuple[_RecordingIngestor, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _write(repo, BEFORE)
    store = _RecordingIngestor()
    _updater(store, repo).run(force=True)
    assert set(_dependencies(store)) == {
        "ryu",
        "itoa",
        "requests",
        "flask",
        "lodash",
        "express",
    }
    return store, repo


def test_a_lookalike_of_a_manifest_does_not_trigger_a_resync(
    tmp_path: Path,
) -> None:
    # `requirements-dev.txt` is a manifest since #3034; a `.txt.bak` copy of
    # one, or a notes file, still is not.
    store, repo = _synced_repo(tmp_path)
    _write(repo, {"requirements.txt.bak": "pytest\n", "package.md": "pytest\n"})
    _updater(store, repo).run(force=False)
    store.issued.clear()
    _write(repo, {"requirements.txt.bak": "pytest\nruff\n"})

    _updater(store, repo).run(force=False)

    assert cs.CYPHER_DELETE_PROJECT_DEPENDENCIES not in store.issued
    assert len(_dependencies(store)) == 6


def test_a_secondary_requirements_file_is_a_manifest(tmp_path: Path) -> None:
    # Only the file named exactly `requirements.txt` was parsed, so the pins
    # in `requirements-dev.txt` never reached the graph and editing it did not
    # resync the project's dependencies (#3034).
    store, repo = _synced_repo(tmp_path)
    _write(repo, {"requirements-dev.txt": "pytest\nruff\n"})
    _updater(store, repo).run(force=False)
    assert {"pytest", "ruff"} <= _packages(store)
    store.issued.clear()
    (repo / "requirements-dev.txt").unlink()

    _updater(store, repo).run(force=False)

    assert cs.CYPHER_DELETE_PROJECT_DEPENDENCIES in store.issued
    assert {"pytest", "ruff"}.isdisjoint(_packages(store))
    assert len(_dependencies(store)) == 6
