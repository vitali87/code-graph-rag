"""Issue #2407: `cgr daemon up` reports a failure once, briefly, and only when
the stack is actually unusable.

With anything on 127.0.0.1:3000 (Memgraph Lab's port) the command printed the
whole `docker compose up` progress dump twice (a loguru ERROR record and a
red echo), with the real cause as its last line, and exited 1 although
Memgraph and Qdrant had started: `cgr daemon status` said "running" straight
after. Lab is an optional UI.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner
from loguru import logger

from codebase_rag.stack import cli as stack_cli
from codebase_rag.stack import constants as stack_cs
from codebase_rag.stack.manager import StackError, StackManager

PROGRESS = """ Network cgr_default Creating
 Network cgr_default Created
 Container cgr-memgraph-1 Creating
 Container cgr-lab-1 Creating
 Container cgr-qdrant-1 Creating
 Container cgr-lab-1 Created
 Container cgr-memgraph-1 Created
 Container cgr-qdrant-1 Created
 Container cgr-lab-1 Starting
 Container cgr-qdrant-1 Starting
 Container cgr-memgraph-1 Starting
 Container cgr-qdrant-1 Started
 Container cgr-memgraph-1 Started
"""


def _bind_failure(service: str, port: int, project: str = "cgr") -> str:
    return PROGRESS.replace("cgr", project) + (
        "Error response from daemon: failed to set up container networking: "
        "driver failed programming external connectivity on endpoint "
        f"{project}-{service}-1 (fcf7977130513683d013447a8b854c4ead8edb6997b7): "
        f"failed to bind host port 127.0.0.1:{port}/tcp: address already in use\n"
    )


PULL_FAILURE = (
    " memgraph Pulling\n a1b2c3 Pulling fs layer\n"
    + " a1b2c3 Extracting 1B\n" * 20
    + "Error response from daemon: toomanyrequests: You have reached your pull "
    "rate limit.\n"
)


def _run(up_output: str, running: set[str]) -> object:
    def fake(cmd: Sequence[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        args = list(cmd)
        if "up" in args:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=up_output)
        if "config" in args:
            return subprocess.CompletedProcess(
                cmd, 0, stdout='{"services": {}}', stderr=""
            )
        if "ps" in args:
            service = args[-1]
            ids = "c0ffee" if service in running else ""
            return subprocess.CompletedProcess(cmd, 0, stdout=ids, stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    return fake


@pytest.fixture
def mgr(tmp_path: Path) -> StackManager:
    src = tmp_path / "compose.yaml"
    src.write_text("services: {}\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    return StackManager(home=home, package_compose=src)


def _up(mgr: StackManager, output: str, running: set[str]) -> list[str]:
    records: list[str] = []
    sink = logger.add(records.append, level="DEBUG", format="{level}|{message}")
    try:
        with (
            patch.object(mgr, "check_docker"),
            patch("codebase_rag.stack.manager.subprocess.run", _run(output, running)),
        ):
            mgr.up()
    finally:
        logger.remove(sink)
    return records


def test_optional_lab_failure_rules_across_project_names(
    mgr: StackManager, tmp_path: Path
) -> None:
    # Default project: Lab bind failure warns when Memgraph + Qdrant are running.
    records = _up(
        mgr,
        _bind_failure(stack_cs.SERVICE_LAB, 3000),
        {stack_cs.SERVICE_MEMGRAPH, stack_cs.SERVICE_QDRANT},
    )
    warnings = [r for r in records if r.startswith("WARNING|")]
    assert any("127.0.0.1:3000" in w and "LAB_PORT" in w for w in warnings), records

    # Custom project names (including regex metacharacters like '.') also treat Lab as optional.
    src = tmp_path / "compose_custom.yaml"
    src.write_text("services: {}\n", encoding="utf-8")
    for project in ("demo", "my.stack"):
        custom_home = tmp_path / f"home_{project}"
        custom_home.mkdir()
        custom_mgr = StackManager(
            home=custom_home, package_compose=src, project_name=project
        )
        custom_records = _up(
            custom_mgr,
            _bind_failure(stack_cs.SERVICE_LAB, 3000, project),
            {stack_cs.SERVICE_MEMGRAPH, stack_cs.SERVICE_QDRANT},
        )
        custom_warnings = [r for r in custom_records if r.startswith("WARNING|")]
        assert any(
            "127.0.0.1:3000" in w and "LAB_PORT" in w for w in custom_warnings
        ), custom_records

    # Another project's container is not treated as this stack's Lab.
    dot_home = tmp_path / "home_dot"
    dot_home.mkdir()
    dot_mgr = StackManager(home=dot_home, package_compose=src, project_name="my.stack")
    for other in ("myxstack", "cgr"):
        _arg_1 = _bind_failure(stack_cs.SERVICE_LAB, 3000, other)
        with pytest.raises(StackError):
            _up(dot_mgr, _arg_1, {stack_cs.SERVICE_MEMGRAPH, stack_cs.SERVICE_QDRANT})

    # Lab failure with Memgraph down still raises StackError.
    _arg_1 = _bind_failure(stack_cs.SERVICE_LAB, 3000)
    with pytest.raises(StackError) as exc:
        _up(mgr, _arg_1, {stack_cs.SERVICE_QDRANT})
    assert "127.0.0.1:3000" in str(exc.value)


def test_daemon_up_error_formatting_debug_log_and_cli_once(mgr: StackManager) -> None:
    # Bind failure names cause without compose progress noise.
    _arg_1 = _bind_failure(stack_cs.SERVICE_MEMGRAPH, 7687)
    _arg_2 = set()
    with pytest.raises(StackError) as bind_exc:
        _up(mgr, _arg_1, _arg_2)
    bind_msg = str(bind_exc.value)
    assert "127.0.0.1:7687" in bind_msg
    assert "MEMGRAPH_PORT" in bind_msg
    assert "Creating" not in bind_msg
    assert "Started" not in bind_msg

    # Pull failure keeps error line, drops progress, and logs raw output at DEBUG.
    debug_records: list[str] = []
    sink = logger.add(debug_records.append, level="DEBUG", format="{level}|{message}")
    try:
        with pytest.raises(StackError) as pull_exc:
            _up(mgr, PULL_FAILURE, set())
    finally:
        logger.remove(sink)
    pull_msg = str(pull_exc.value)
    assert "toomanyrequests" in pull_msg
    assert "Extracting" not in pull_msg
    assert any(r.startswith("DEBUG|") and "Extracting 1B" in r for r in debug_records)

    # Unrecognised failure is reported verbatim.
    with pytest.raises(StackError) as odd_exc:
        _up(mgr, "something odd happened\n", set())
    assert "something odd happened" in str(odd_exc.value)

    # CLI `up` prints failure exactly once.
    cli_records: list[str] = []
    cli_sink = logger.add(cli_records.append, level="DEBUG", format="{message}")
    try:
        with patch.object(
            StackManager, "ensure_running", side_effect=StackError("port clash")
        ):
            result = CliRunner().invoke(stack_cli.cli, ["up"])
    finally:
        logger.remove(cli_sink)
    assert result.exit_code == 1
    shown = result.output.count("port clash") + sum(
        r.count("port clash") for r in cli_records
    )
    assert shown == 1
