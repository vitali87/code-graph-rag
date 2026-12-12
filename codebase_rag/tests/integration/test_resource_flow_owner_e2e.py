"""Issue #2746: a resource-to-resource FLOWS_TO edge goes away with the code
that produced it.

`ENV::K -FLOWS_TO-> STDOUT` was written between two Resource nodes with only
`{kind: "resource"}`: no owner, and one edge shared by every function in every
project that leaked `K`. Neither the module delete of a re-parsed file nor
`delete-project` reaches an edge between two Resources, and the orphan sweep
keeps a component another project anchors (`STDOUT`). So a fixed leak stayed
in the graph through an incremental re-index, a full rebuild and the
deletion of the only project that ever produced it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

if TYPE_CHECKING:
    from codebase_rag.services.graph_service import MemgraphIngestor

pytestmark = [pytest.mark.integration]


# The embedded engine is the default backend, and the project delete's
# flow cleanup must compile there too.
@pytest.fixture(params=["memgraph_ingestor", "sqlite_ingestor"])
def ingestor(request: pytest.FixtureRequest) -> MemgraphIngestor:
    return request.getfixturevalue(request.param)


TOKEN = "resource::ENV::BILLING_TOKEN"
STDOUT = "resource::STDOUT::<dynamic>"

LEAK = """import os


def show_config():
    token = os.getenv("BILLING_TOKEN")
    print(token)
"""

FIXED = LEAK.replace("print(token)", 'print("config loaded")')

TWO_LEAKS = (
    LEAK
    + """

def audit():
    print(os.getenv("BILLING_TOKEN"))
"""
)

PRINTER = 'def hello():\n    print("hi")\n'


def _index(
    ingestor: MemgraphIngestor, root: Path, project: str, *, force: bool = False
) -> None:
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=ingestor,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=project,
        capture=resolve_capture([cs.CaptureGroup.IO.value]),
    ).run(force=force)


def _write(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        (root / rel).write_text(text, encoding="utf-8")
    return root


def _token_flows(ingestor: MemgraphIngestor) -> list[tuple[str, str | None]]:
    rows = ingestor.fetch_all(
        "MATCH (:Resource {qualified_name: $src})-[r:FLOWS_TO]->(b) "
        "RETURN b.qualified_name AS dst, r.scope AS scope",
        {"src": TOKEN},
    )
    return sorted(
        (str(row["dst"]), None if row["scope"] is None else str(row["scope"]))
        for row in rows
    )


def test_a_fixed_leak_loses_its_flow_on_an_incremental_reindex(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    root = _write(tmp_path / "billing", {"app.py": LEAK})
    _index(ingestor, root, "billing", force=True)
    assert [dst for dst, _ in _token_flows(ingestor)] == [STDOUT]

    _write(root, {"app.py": FIXED})
    _index(ingestor, root, "billing")

    assert _token_flows(ingestor) == []


def test_a_full_rebuild_drops_a_fixed_leak(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    root = _write(tmp_path / "billing", {"app.py": LEAK})
    _index(ingestor, root, "billing", force=True)

    _write(root, {"app.py": FIXED})
    _index(ingestor, root, "billing", force=True)

    assert _token_flows(ingestor) == []


def test_deleting_or_pruning_project_drops_its_flow_while_stdout_stays_anchored(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    _index(
        ingestor, _write(tmp_path / "other", {"main.py": PRINTER}), "other", force=True
    )
    _index(
        ingestor,
        _write(tmp_path / "billing", {"app.py": LEAK}),
        "billing",
        force=True,
    )
    root = ingestor.list_project_roots()["billing"]
    assert root is not None
    assert ingestor.delete_project("billing", expected_root=root) is True
    assert _token_flows(ingestor) == []


def test_each_function_owns_its_own_flow_and_removing_one_keeps_the_other(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    root = _write(tmp_path / "billing", {"app.py": TWO_LEAKS})
    _index(ingestor, root, "billing", force=True)
    assert _token_flows(ingestor) == [
        (STDOUT, "billing.app.audit"),
        (STDOUT, "billing.app.show_config"),
    ]

    _write(root, {"app.py": TWO_LEAKS.replace("print(token)", "print(1)")})
    _index(ingestor, root, "billing")
    assert _token_flows(ingestor) == [(STDOUT, "billing.app.audit")]


def test_a_prune_held_back_by_a_writing_run_keeps_the_flow(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    _index(
        ingestor,
        _write(tmp_path / "billing", {"app.py": LEAK}),
        "billing",
        force=True,
    )
    root = ingestor.list_project_roots()["billing"]
    assert root is not None
    ingestor._execute_query(
        cq.CYPHER_MARK_PROJECT_INCOMPLETE,
        {
            cs.KEY_PROJECT_NAME: "billing",
            cs.KEY_RUN_ID: "elsewhere",
            cs.KEY_WRITING: True,
        },
    )

    assert ingestor.delete_project("billing", expected_root=root) is False
    assert [dst for dst, _ in _token_flows(ingestor)] == [STDOUT]


def test_deleting_one_project_keeps_another_projects_same_leak(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    for project in ("billing", "payroll"):
        _index(
            ingestor,
            _write(tmp_path / project, {"app.py": LEAK}),
            project,
            force=True,
        )

    ingestor.delete_project("billing")
    assert [dst for dst, _ in _token_flows(ingestor)] == [STDOUT]


CALLER = 'import os\n\nfrom sink import log\n\n\ndef main():\n    log(os.getenv("BILLING_TOKEN"))\n'
SINK = "def log(value):\n    print(value)\n"
UNRELATED = "\n\ndef other():\n    return 1\n"


def test_an_edit_to_the_caller_alone_keeps_and_drops_cross_file_flow(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    root = _write(tmp_path / "billing", {"app.py": CALLER, "sink.py": SINK})
    _index(ingestor, root, "billing", force=True)
    composed = [(STDOUT, "billing.app.main")]
    assert _token_flows(ingestor) == composed

    _write(root, {"app.py": CALLER + UNRELATED})
    _index(ingestor, root, "billing")
    assert _token_flows(ingestor) == composed

    _write(root, {"app.py": CALLER.replace('os.getenv("BILLING_TOKEN")', '"plain"')})
    _index(ingestor, root, "billing")
    assert _token_flows(ingestor) == []
