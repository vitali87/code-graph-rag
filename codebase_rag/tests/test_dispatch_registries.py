# String-keyed dispatch registries (issue #913): a handler registered under a
# string key by a `@flow`/`@task` registrar decorator EXPOSES
# `resource::DISPATCH::<key>`; a producer scheduling work with a recognised
# dispatch keyword emits a WRITES_TO sink on the same node, so both sides meet
# without a resolution pass. A produced `name/deployment` key resolves to the
# bare registered `name` when no exact registration exists. A module-level
# `{str: func}` dict is deliberately NOT a registry (issue #1241): it is an
# ordinary lookup table and cannot be tied to a DISPATCH key by key text alone.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.capture import CaptureSelection, resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import _audit_recorded_graph

EXPOSES = cs.RelationshipType.EXPOSES.value
WRITES_TO = cs.RelationshipType.WRITES_TO.value
RESOLVES_TO = cs.RelationshipType.RESOLVES_TO.value
_CAPTURE_IO = resolve_capture([cs.CaptureGroup.IO.value])


def _run(
    tmp_path: Path,
    files: dict[str, str],
    capture: CaptureSelection = _CAPTURE_IO,
) -> set[tuple[str, str, str]]:
    parsers, queries = load_parsers()
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        capture=capture,
    ).run()
    # Every fixture run must survive the structural audit: a dangling edge
    # is a defect even when no assertion looks at it (issue #652 gate).
    _audit_recorded_graph(mock)
    return {
        (c.args[0][2], str(c.args[1]), c.args[2][2])
        for c in mock.ensure_relationship_batch.call_args_list
        if str(c.args[1]) in (EXPOSES, WRITES_TO, RESOLVES_TO)
    }


def test_registrars_non_registrars_and_producers(tmp_path: Path) -> None:
    # Dict lookup table is never a dispatch registry, even beside a colliding producer.
    r_dict = tmp_path / "dict_case"
    rels_dict = _run(
        r_dict,
        {
            "_compat.py": (
                "def get_binary_stdin():\n    return 1\n\n"
                "def get_binary_stdout():\n    return 2\n\n"
                'binary_streams = {"stdin": get_binary_stdin, "stdout": get_binary_stdout}\n'
            ),
            "producer.py": 'def schedule(client):\n    client.deploy(workflow_name="stdin")\n',
        },
    )
    assert (
        "dict_case.producer.schedule",
        WRITES_TO,
        "resource::DISPATCH::stdin",
    ) in rels_dict
    assert not any(EXPOSES == r for _a, r, _b in rels_dict)

    # Named @flow, bare @flow (hyphenated), unrelated decorator, literal/constant/escaped/dynamic producers.
    r_pos = tmp_path / "pos_case"
    rels_pos = _run(
        r_pos,
        {
            "flows.py": (
                "from prefect import flow\n\n"
                '@flow(name="create-datasets")\ndef create_datasets():\n    return 1\n\n'
                "@flow\ndef my_debug_flow():\n    return 1\n"
            ),
            "unrelated.py": (
                "def register(name):\n    return lambda f: f\n\n"
                '@register(name="not-dispatch")\ndef helper():\n    return 1\n'
            ),
            "producer.py": (
                'WF = "const-things/dev"\n\n'
                'def lit(client):\n    client.deploy(workflow_name="run-things/dev")\n\n'
                "def const(client):\n    client.deploy(workflow_name=WF)\n\n"
                'def esc(client):\n    client.deploy(workflow_name="esc-things\\x2fdev")\n\n'
                'def dyn(client, wf):\n    client.deploy(workflow_name=f"{wf}/dev")\n'
            ),
        },
    )
    assert (
        "pos_case.flows.create_datasets",
        EXPOSES,
        "resource::DISPATCH::create-datasets",
    ) in rels_pos
    assert (
        "pos_case.flows.my_debug_flow",
        EXPOSES,
        "resource::DISPATCH::my-debug-flow",
    ) in rels_pos
    assert (
        "pos_case.producer.lit",
        WRITES_TO,
        "resource::DISPATCH::run-things/dev",
    ) in rels_pos
    assert (
        "pos_case.producer.const",
        WRITES_TO,
        "resource::DISPATCH::const-things/dev",
    ) in rels_pos
    assert (
        "pos_case.producer.esc",
        WRITES_TO,
        "resource::DISPATCH::esc-things/dev",
    ) in rels_pos
    assert not any("not-dispatch" in b for _a, _r, b in rels_pos)
    assert not any(a.endswith(".dyn") for a, _r, _b in rels_pos)


def test_deployment_suffix_resolution_and_partial_captures(tmp_path: Path) -> None:
    files = {
        "flows.py": (
            "from prefect import flow\n\n"
            '@flow(name="run-things")\ndef run_things():\n    return 1\n'
        ),
        "producer.py": 'def schedule(client):\n    client.deploy(workflow_name="run-things/dev")\n',
    }
    edge = (
        "resource::DISPATCH::run-things/dev",
        RESOLVES_TO,
        "resource::DISPATCH::run-things",
    )
    assert edge in _run(tmp_path / "full", files)

    for idx, tokens in enumerate((["io", "-writes_to"], ["io", "-exposes"])):
        _run(tmp_path / f"partial_{idx}", files, capture=resolve_capture(tokens))

    rels_only = _run(
        tmp_path / "resolves_only",
        files,
        capture=resolve_capture(["io", "-exposes", "-writes_to"]),
    )
    assert edge in rels_only


def test_reprocessed_module_db_seed_and_unreadable_graph_tolerance() -> None:
    from codebase_rag.capture import ALL_ENABLED
    from codebase_rag.parsers.dispatch_registry import DispatchRegistryProcessor
    from codebase_rag.types_defs import NodeType

    parsers, _ = load_parsers()
    producer_tree = parsers["python"].parse(
        b'def schedule(client):\n    client.deploy(workflow_name="run-things/dev")\n'
    )

    class _Registry:
        def get(self, qn: str):  # noqa: ANN201
            return (
                NodeType.FUNCTION if qn.endswith((".run_things", ".schedule")) else None
            )

    # Reprocessing drops stale registration before finalize.
    ing1 = MagicMock()
    p1 = DispatchRegistryProcessor(ing1, ALL_ENABLED, _Registry())
    p1.process_file(
        parsers["python"]
        .parse(
            b'from prefect import flow\n\n@flow(name="run-things")\ndef run_things():\n    return 1\n'
        )
        .root_node,
        "proj.flows",
        cs.SupportedLanguage.PYTHON,
    )
    p1.process_file(
        parsers["python"].parse(b"def run_things():\n    return 1\n").root_node,
        "proj.flows",
        cs.SupportedLanguage.PYTHON,
    )
    ing1.reset_mock()
    p1.process_file(
        producer_tree.root_node, "proj.producer", cs.SupportedLanguage.PYTHON
    )
    p1.finalize()
    assert not [
        c
        for c in ing1.ensure_relationship_batch.call_args_list
        if str(c.args[1]) == RESOLVES_TO
    ]

    # Finalize seeds registrations from database for incremental runs.
    class _QueryIngestor(MagicMock):
        def fetch_all(self, query, params=None):  # noqa: ANN001, ANN201
            return [{"name": "run-things"}]

        def execute_write(self, query, params=None):  # noqa: ANN001, ANN201
            return None

    ing2 = _QueryIngestor()
    p2 = DispatchRegistryProcessor(ing2, ALL_ENABLED, _Registry())
    p2.process_file(
        producer_tree.root_node, "proj.producer", cs.SupportedLanguage.PYTHON
    )
    p2.finalize()
    assert [
        c
        for c in ing2.ensure_relationship_batch.call_args_list
        if str(c.args[1]) == RESOLVES_TO
    ]

    # Unreadable graph degrades gracefully during seed.
    class _DownIngestor(MagicMock):
        def fetch_all(self, query, params=None):  # noqa: ANN001, ANN201
            raise RuntimeError("graph down")

        def execute_write(self, query, params=None):  # noqa: ANN001, ANN201
            return None

    p3 = DispatchRegistryProcessor(_DownIngestor(), ALL_ENABLED, _Registry())
    p3.process_file(
        producer_tree.root_node, "proj.producer", cs.SupportedLanguage.PYTHON
    )
    p3.finalize()
