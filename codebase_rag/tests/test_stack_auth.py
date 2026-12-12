"""Optional authentication for the bundled Memgraph and Qdrant stack."""

from __future__ import annotations

import contextlib
import http.server
import json
import subprocess
import threading
import urllib.error
from collections.abc import Callable, Iterator
from email.message import Message
from pathlib import Path
from typing import TypedDict
from unittest.mock import MagicMock, patch

import pytest
import typer
import yaml
from click.testing import CliRunner
from loguru import logger

from codebase_rag.config import settings
from codebase_rag.stack import cli as stack_cli
from codebase_rag.stack import constants as cs
from codebase_rag.stack import health
from codebase_rag.stack import manager as manager_module
from codebase_rag.stack.manager import StackError, StackManager

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_PATH = REPO_ROOT / "codebase_rag" / "docker-compose.yaml"
BUNDLED_QDRANT_URL = "http://localhost:6333"
REAL_CONTAINER_IDS = manager_module._container_ids

MATCHING_ENV = {
    cs.SERVICE_MEMGRAPH: {
        cs.ENV_MEMGRAPH_USER: "cgr",
        cs.ENV_MEMGRAPH_PASSWORD: "s3cret",
    },
    cs.SERVICE_QDRANT: {cs.ENV_QDRANT_API_KEY: "qdrant-key"},
}
UNRESOLVED_ENV = {
    cs.SERVICE_MEMGRAPH: {cs.ENV_MEMGRAPH_USER: None, cs.ENV_MEMGRAPH_PASSWORD: None},
    cs.SERVICE_QDRANT: {cs.ENV_QDRANT_API_KEY: None},
}
FAILED_CONFIG = subprocess.CompletedProcess(
    args=[], returncode=1, stdout="", stderr="unknown flag: --format"
)


@pytest.fixture
def credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "MEMGRAPH_USERNAME", "cgr")
    monkeypatch.setattr(settings, "MEMGRAPH_PASSWORD", "s3cret")
    monkeypatch.setattr(settings, "QDRANT_API_KEY", "qdrant-key")
    monkeypatch.setattr(settings, "QDRANT_URL", BUNDLED_QDRANT_URL)
    monkeypatch.delenv(cs.COMPOSE_BIND_HOST_VAR, raising=False)


@pytest.fixture
def no_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "MEMGRAPH_USERNAME", None)
    monkeypatch.setattr(settings, "MEMGRAPH_PASSWORD", None)
    monkeypatch.setattr(settings, "QDRANT_API_KEY", None)


@pytest.fixture(autouse=True)
def _nothing_running_open(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        manager_module, "memgraph_accepts_anonymous", lambda *_, **__: False
    )
    monkeypatch.setattr(
        manager_module, "qdrant_accepts_anonymous", lambda *_, **__: False
    )
    monkeypatch.setattr(
        manager_module,
        "memgraph_anonymous_access",
        lambda *_, **__: cs.AnonymousAccess.REFUSED,
    )
    monkeypatch.setattr(
        manager_module,
        "qdrant_anonymous_access",
        lambda *_, **__: cs.AnonymousAccess.REFUSED,
    )
    monkeypatch.setattr(manager_module, "_container_ids", lambda *_: "")


def _manager(tmp_path: Path) -> StackManager:
    return StackManager(home=tmp_path / "cgr-home", package_compose=COMPOSE_PATH)


class _PortEntry(TypedDict, total=False):
    mode: str
    host_ip: str
    target: int
    published: str


class _ResolvedService(TypedDict, total=False):
    environment: dict[str, str | None]
    ports: list[_PortEntry]


def _compose_config(
    environments: dict[str, dict[str, str | None]],
    ports: dict[str, list[_PortEntry]] | None = None,
) -> subprocess.CompletedProcess[str]:
    services: dict[str, _ResolvedService] = {
        service: {"environment": env} for service, env in environments.items()
    }
    for service, entries in (ports or {}).items():
        services[service]["ports"] = entries
    return subprocess.CompletedProcess(
        args=[], returncode=0, stdout=json.dumps({"services": services}), stderr=""
    )


def _qdrant_ports(host_ip: str | None, published: str) -> list[_PortEntry]:
    http: _PortEntry = {"mode": "ingress", "target": 6333, "published": published}
    grpc: _PortEntry = {"mode": "ingress", "target": 6334, "published": "6334"}
    if host_ip is not None:
        http["host_ip"] = grpc["host_ip"] = host_ip
    return [grpc, http]


def _without_qdrant_key(
    environments: dict[str, dict[str, str | None]],
) -> dict[str, dict[str, str | None]]:
    return {**environments, cs.SERVICE_QDRANT: {cs.ENV_QDRANT_API_KEY: None}}


def _failure_of(action: Callable[[], None]) -> tuple[BaseException, list[str]]:
    messages: list[str] = []
    sink_id = logger.add(messages.append, level="WARNING")
    try:
        action()
    except (StackError, subprocess.TimeoutExpired, KeyboardInterrupt) as failure:
        return failure, messages
    finally:
        logger.remove(sink_id)
    raise AssertionError("the action did not fail")


@contextlib.contextmanager
def _left_running(mgr: StackManager, memgraph_open: bool) -> Iterator[MagicMock]:
    access = cs.AnonymousAccess.ALLOWED if memgraph_open else cs.AnonymousAccess.REFUSED
    with (
        patch(
            "codebase_rag.stack.manager.memgraph_accepts_anonymous",
            return_value=memgraph_open,
        ),
        patch(
            "codebase_rag.stack.manager.qdrant_accepts_anonymous", return_value=False
        ),
        patch(
            "codebase_rag.stack.manager.memgraph_anonymous_access", return_value=access
        ),
        patch.object(mgr, "stop") as stop,
    ):
        yield stop


def _ensure_running_on_a_healthy_stack(
    mgr: StackManager,
    memgraph_open: bool,
    qdrant_open: bool,
    qdrant_key_accepted: bool = True,
) -> tuple[str | None, MagicMock, MagicMock, MagicMock]:
    error: str | None = None
    with (
        patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=True),
        patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True),
        patch(
            "codebase_rag.stack.manager.memgraph_accepts_anonymous",
            return_value=memgraph_open,
        ) as memgraph_probe,
        patch(
            "codebase_rag.stack.manager.qdrant_accepts_anonymous",
            return_value=qdrant_open,
        ) as qdrant_probe,
        patch(
            "codebase_rag.stack.manager.qdrant_accepts_key",
            return_value=qdrant_key_accepted,
        ) as key_probe,
    ):
        try:
            mgr.ensure_running()
        except StackError as refused:
            error = str(refused)
    return error, memgraph_probe, qdrant_probe, key_probe


def _ok_response() -> MagicMock:
    response = MagicMock()
    response.__enter__.return_value.status = 200
    return response


@contextlib.contextmanager
def _loopback_server(
    handler: type[http.server.BaseHTTPRequestHandler],
) -> Iterator[int]:
    server = http.server.HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


def test_compose_file_and_env_credential_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    services = yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))["services"]
    assert cs.ENV_MEMGRAPH_USER in services[cs.SERVICE_MEMGRAPH]["environment"]
    assert cs.ENV_MEMGRAPH_PASSWORD in services[cs.SERVICE_MEMGRAPH]["environment"]
    assert cs.ENV_QDRANT_API_KEY in services[cs.SERVICE_QDRANT]["environment"]

    # Configured credentials populate compose env; whitespace is stripped.
    monkeypatch.setattr(settings, "MEMGRAPH_USERNAME", " cgr ")
    monkeypatch.setattr(settings, "MEMGRAPH_PASSWORD", " s3cret\n")
    monkeypatch.setattr(settings, "QDRANT_API_KEY", "qdrant-key")
    monkeypatch.setattr(settings, "QDRANT_URL", BUNDLED_QDRANT_URL)
    mgr = _manager(tmp_path)
    assert mgr.memgraph_credentials == ("cgr", "s3cret")
    env = mgr._compose_env()
    assert env[cs.ENV_MEMGRAPH_USER] == "cgr"
    assert env[cs.ENV_MEMGRAPH_PASSWORD] == "s3cret"
    assert env[cs.ENV_QDRANT_API_KEY] == "qdrant-key"

    # Half-set Memgraph credentials are ignored.
    monkeypatch.setattr(settings, "QDRANT_API_KEY", None)
    for username, password in [
        ("cgr", None),
        (None, "s3cret"),
        ("cgr", "   "),
        ("  ", "s3cret"),
    ]:
        monkeypatch.setattr(settings, "MEMGRAPH_USERNAME", username)
        monkeypatch.setattr(settings, "MEMGRAPH_PASSWORD", password)
        mgr = _manager(tmp_path)
        assert mgr.memgraph_credentials is None
        assert cs.ENV_MEMGRAPH_USER not in mgr._compose_env()

    # Without credentials, inherited auth vars are stripped while other env vars remain.
    monkeypatch.setattr(settings, "MEMGRAPH_USERNAME", None)
    monkeypatch.setattr(settings, "MEMGRAPH_PASSWORD", None)
    for name in cs.STACK_AUTH_ENV_VARS:
        monkeypatch.setenv(name, "stray")
    monkeypatch.setenv("CGR_STACK_BIND_HOST", "127.0.0.1")
    env = _manager(tmp_path)._compose_env()
    assert not (set(cs.STACK_AUTH_ENV_VARS) & env.keys())
    assert env["CGR_STACK_BIND_HOST"] == "127.0.0.1"


def test_compose_config_verification_and_up_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "MEMGRAPH_USERNAME", "cgr")
    monkeypatch.setattr(settings, "MEMGRAPH_PASSWORD", "s3cret")
    monkeypatch.setattr(settings, "QDRANT_API_KEY", "qdrant-key")
    monkeypatch.setattr(settings, "QDRANT_URL", BUNDLED_QDRANT_URL)
    monkeypatch.delenv(cs.COMPOSE_BIND_HOST_VAR, raising=False)
    mgr = _manager(tmp_path)

    # Matching config verifies and `up()` passes credentials to both `config` and `up -d`.
    with (
        patch.object(mgr, "check_docker"),
        patch(
            "codebase_rag.stack.manager.subprocess.run",
            side_effect=[
                _compose_config(MATCHING_ENV),
                subprocess.CompletedProcess([], 0),
            ],
        ) as run,
    ):
        mgr.up()
    cfg_call, up_call = run.call_args_list
    assert "config" in cfg_call.args[0]
    assert up_call.args[0][-2:] == ["up", "-d"]
    for c in (cfg_call, up_call):
        assert c.kwargs["env"][cs.ENV_MEMGRAPH_USER] == "cgr"
        assert c.kwargs["env"][cs.ENV_QDRANT_API_KEY] == "qdrant-key"

    # YAML output (with or without --format fallback) is accepted.
    yaml_cfg = subprocess.CompletedProcess(
        [],
        0,
        stdout=yaml.safe_dump(
            {"services": {s: {"environment": e} for s, e in MATCHING_ENV.items()}}
        ),
        stderr="",
    )
    with patch(
        "codebase_rag.stack.manager.subprocess.run",
        side_effect=[FAILED_CONFIG, yaml_cfg],
    ) as run:
        mgr._verify_resolved_auth(mgr._resolved_config())
    assert "--format" in run.call_args_list[0].args[0]
    assert run.call_args_list[1].args[0][-1] == "config"
    with patch("codebase_rag.stack.manager.subprocess.run", return_value=yaml_cfg):
        mgr._verify_resolved_auth(mgr._resolved_config())

    # Stale/missing environment and hardcoded empty key fail auth verification.
    for bad_cfg, expected_in, forbidden in [
        (
            _compose_config({cs.SERVICE_MEMGRAPH: {}, cs.SERVICE_QDRANT: {}}),
            cs.ENV_MEMGRAPH_USER,
            None,
        ),
        (
            _compose_config(
                {
                    cs.SERVICE_MEMGRAPH: MATCHING_ENV[cs.SERVICE_MEMGRAPH],
                    cs.SERVICE_QDRANT: {cs.ENV_QDRANT_API_KEY: ""},
                }
            ),
            f"{cs.SERVICE_QDRANT}: {cs.ENV_QDRANT_API_KEY}",
            f"{cs.SERVICE_MEMGRAPH}: {cs.ENV_MEMGRAPH_USER}",
        ),
    ]:
        with patch("codebase_rag.stack.manager.subprocess.run", return_value=bad_cfg):
            resolved = mgr._resolved_config()
            with pytest.raises(StackError) as exc:
                mgr._verify_resolved_auth(resolved)
        assert expected_in in str(exc.value)
        if forbidden:
            assert forbidden not in str(exc.value)

    with (
        patch("codebase_rag.stack.manager.subprocess.run", return_value=FAILED_CONFIG),
        pytest.raises(StackError, match="unknown flag: --format"),
    ):
        mgr._resolved_config()

    # `up()` refuses unresolved config without starting containers or stopping anything.
    with (
        patch.object(mgr, "check_docker"),
        patch(
            "codebase_rag.stack.manager.subprocess.run",
            return_value=_compose_config(UNRESOLVED_ENV),
        ) as run,
        _left_running(mgr, memgraph_open=True) as stop,
        pytest.raises(StackError, match="does not come from"),
    ):
        mgr.up()
    assert run.call_count == 1
    stop.assert_not_called()

    # Dynamic/unfixed Qdrant ports are refused before `up -d`.
    for entry, shown in [
        ({"mode": "ingress", "target": 6333}, "none"),
        ({"mode": "ingress", "host_ip": "127.0.0.1", "target": 6333}, "none"),
        (
            {
                "mode": "ingress",
                "host_ip": "127.0.0.1",
                "target": 6333,
                "published": "16333-16340",
            },
            "'16333-16340'",
        ),
        (
            {
                "mode": "ingress",
                "host_ip": "127.0.0.1",
                "target": 6333,
                "published": "0",
            },
            "'0'",
        ),
    ]:
        with (
            patch.object(mgr, "check_docker"),
            patch(
                "codebase_rag.stack.manager.subprocess.run",
                return_value=_compose_config(
                    MATCHING_ENV, {cs.SERVICE_QDRANT: [entry]}
                ),
            ) as run,
            pytest.raises(StackError, match="no fixed host port") as exc,
        ):
            mgr.up()
        assert f"resolves it to {shown})" in str(exc.value)
        assert run.call_count == 1

    # Without credentials: unresolved vars succeed, stray key from .env is rejected without leaking secret.
    monkeypatch.setattr(settings, "MEMGRAPH_USERNAME", None)
    monkeypatch.setattr(settings, "MEMGRAPH_PASSWORD", None)
    monkeypatch.setattr(settings, "QDRANT_API_KEY", None)
    no_cred_mgr = _manager(tmp_path)
    with patch(
        "codebase_rag.stack.manager.subprocess.run",
        return_value=_compose_config(UNRESOLVED_ENV),
    ):
        no_cred_mgr._verify_resolved_auth(no_cred_mgr._resolved_config())
    env_file_cfg = _compose_config(
        {
            cs.SERVICE_MEMGRAPH: UNRESOLVED_ENV[cs.SERVICE_MEMGRAPH],
            cs.SERVICE_QDRANT: {cs.ENV_QDRANT_API_KEY: "key-from-env-file"},
        }
    )
    with patch("codebase_rag.stack.manager.subprocess.run", return_value=env_file_cfg):
        _arg_1 = no_cred_mgr._resolved_config()
        with pytest.raises(StackError) as exc:
            no_cred_mgr._verify_resolved_auth(_arg_1)
    assert cs.ENV_QDRANT_API_KEY in str(exc.value)
    assert "key-from-env-file" not in str(exc.value)


@pytest.mark.usefixtures("credentials")
def test_qdrant_only_start_never_probes_memgraph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _forbidden(*_: object, **__: object) -> bool:
        raise AssertionError("a Qdrant-only stack probed Memgraph")

    for probe in (
        "wait_for_memgraph",
        "memgraph_accepts_anonymous",
        "memgraph_anonymous_access",
        "memgraph_rejects_credentials",
    ):
        monkeypatch.setattr(manager_module, probe, _forbidden)
    qdrant_up = iter([False, True, True])
    mgr = StackManager(
        home=tmp_path / "cgr-home",
        package_compose=COMPOSE_PATH,
        services=(cs.SERVICE_QDRANT,),
    )
    qdrant_only = {cs.SERVICE_QDRANT: MATCHING_ENV[cs.SERVICE_QDRANT]}
    with (
        patch.object(mgr, "check_docker"),
        patch.object(mgr, "locate_published_qdrant"),
        patch.object(mgr, "_adopt_published_qdrant", return_value=False),
        patch(
            "codebase_rag.stack.manager.wait_for_qdrant",
            side_effect=lambda *_, **__: next(qdrant_up),
        ),
        patch(
            "codebase_rag.stack.manager.subprocess.run",
            side_effect=[
                _compose_config(qdrant_only),
                subprocess.CompletedProcess([], 0),
            ],
        ) as run,
    ):
        status = mgr.ensure_running()

    assert status.state == cs.StackState.RUNNING
    assert run.call_args_list[-1].args[0][-3:] == ["up", "-d", cs.SERVICE_QDRANT]


@pytest.mark.usefixtures("credentials")
def test_started_and_failed_starts_stop_only_newly_started_open_services(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr = _manager(tmp_path)

    # Health probes pass Memgraph credentials on wait_healthy and status.
    with (
        patch(
            "codebase_rag.stack.manager.wait_for_memgraph", return_value=True
        ) as probe,
        patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True),
    ):
        mgr.wait_healthy(timeout=0.1)
        mgr.status()
    assert all(
        c.kwargs["credentials"] == ("cgr", "s3cret") for c in probe.call_args_list
    )

    # Open service discovered after wait_healthy is stopped and refused.
    for mg_open, qd_open, name in [(True, False, "memgraph"), (False, True, "qdrant")]:
        with (
            patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=True),
            patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True),
            patch(
                "codebase_rag.stack.manager.memgraph_accepts_anonymous",
                return_value=mg_open,
            ),
            patch(
                "codebase_rag.stack.manager.qdrant_accepts_anonymous",
                return_value=qd_open,
            ),
            patch.object(mgr, "stop") as stop,
            pytest.raises(StackError, match=f"without them: {name}\\."),
        ):
            mgr.wait_healthy(timeout=0.1)
        stop.assert_called_once_with(name)

    # Failed stop warns without hiding the credential error.
    for stop_err in (
        StackError("daemon gone"),
        subprocess.TimeoutExpired(["docker", "compose", "stop"], 120),
        FileNotFoundError("docker"),
    ):
        with (
            patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=True),
            patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True),
            patch(
                "codebase_rag.stack.manager.memgraph_accepts_anonymous",
                return_value=True,
            ),
            patch(
                "codebase_rag.stack.manager.qdrant_accepts_anonymous",
                return_value=False,
            ),
            patch.object(mgr, "stop", side_effect=stop_err),
        ):
            err, msgs = _failure_of(lambda: mgr.wait_healthy(0.1))
        assert "still accept" in str(err)
        assert any(str(stop_err) in m and "cgr daemon down" in m for m in msgs)

    # Failed health wait or failed `up -d` stops only open services it started.
    for qd_ready, failure_cls in [
        (False, StackError),
        (KeyboardInterrupt(), KeyboardInterrupt),
    ]:
        for mg_open, expected_stops in [(True, [(cs.SERVICE_MEMGRAPH,)]), (False, [])]:
            with (
                patch(
                    "codebase_rag.stack.manager.wait_for_memgraph", return_value=True
                ),
                patch(
                    "codebase_rag.stack.manager.wait_for_qdrant", side_effect=[qd_ready]
                ),
                _left_running(mgr, mg_open) as stop,
            ):
                err, msgs = _failure_of(lambda: mgr.wait_healthy(0))
            assert isinstance(err, failure_cls)
            assert [c.args for c in stop.call_args_list] == expected_stops
            assert (
                any("did not finish" in m and cs.SERVICE_MEMGRAPH in m for m in msgs)
                is mg_open
            )

    for compose_up, failure_cls in [
        (subprocess.CompletedProcess([], 1, "", "port allocated"), StackError),
        (subprocess.TimeoutExpired(["docker"], 120), subprocess.TimeoutExpired),
        (KeyboardInterrupt(), KeyboardInterrupt),
    ]:
        for mg_open, expected_stops in [(True, [(cs.SERVICE_MEMGRAPH,)]), (False, [])]:
            access = (
                cs.AnonymousAccess.ALLOWED if mg_open else cs.AnonymousAccess.REFUSED
            )
            with (
                patch.object(mgr, "check_docker"),
                patch(
                    "codebase_rag.stack.manager.subprocess.run",
                    side_effect=[_compose_config(MATCHING_ENV), compose_up],
                ),
                patch(
                    "codebase_rag.stack.manager.memgraph_anonymous_access",
                    return_value=access,
                ),
                patch.object(mgr, "stop") as stop,
            ):
                err, _ = _failure_of(mgr.up)
            assert isinstance(err, failure_cls)
            assert [c.args for c in stop.call_args_list] == expected_stops

    # Container ownership: pre-existing open container is refused/warned, not stopped; new or unknown is stopped.
    for running_after, expected_stops, left_running in [
        ({"memgraph": "a1b2", "qdrant": ""}, [], True),
        ({"memgraph": "c3d4", "qdrant": ""}, [(cs.SERVICE_MEMGRAPH,)], False),
        (None, [(cs.SERVICE_MEMGRAPH,)], False),
    ]:
        with (
            patch.object(mgr, "check_docker"),
            patch(
                "codebase_rag.stack.manager.subprocess.run",
                side_effect=[
                    _compose_config(MATCHING_ENV),
                    subprocess.CompletedProcess([], 1, "", "err"),
                ],
            ),
            patch.object(
                mgr,
                "_running_containers",
                side_effect=[{"memgraph": "a1b2", "qdrant": ""}, running_after],
            ),
            patch(
                "codebase_rag.stack.manager.memgraph_anonymous_access",
                return_value=cs.AnonymousAccess.ALLOWED,
            ),
            patch.object(mgr, "stop") as stop,
        ):
            err, msgs = _failure_of(mgr.up)
        assert isinstance(err, StackError)
        assert [c.args for c in stop.call_args_list] == expected_stops
        assert (
            any("already running before this start" in m for m in msgs) is left_running
        )

    # Already-running open container before wait_healthy or up is not stopped.
    mgr._containers_before_start = {"memgraph": "a1b2", "qdrant": ""}
    with (
        patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=True),
        patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True),
        patch.object(
            mgr, "_running_containers", return_value={"memgraph": "a1b2", "qdrant": ""}
        ),
        _left_running(mgr, memgraph_open=True) as stop,
        pytest.raises(StackError, match="without them: memgraph\\."),
    ):
        mgr.wait_healthy(0)
    stop.assert_not_called()
    mgr._containers_before_start = None

    with (
        patch.object(mgr, "check_docker"),
        patch(
            "codebase_rag.stack.manager.subprocess.run",
            return_value=_compose_config(MATCHING_ENV),
        ) as run,
        _left_running(mgr, memgraph_open=True) as stop,
        pytest.raises(StackError, match="without them: memgraph\\."),
    ):
        mgr.up()
    assert all(c.args[0][-2:] != ["up", "-d"] for c in run.call_args_list)
    stop.assert_not_called()

    # Slow-initializing Qdrant is re-probed until answer or timeout.
    monkeypatch.setattr(cs, "DEFAULT_HEALTH_INTERVAL_S", 0)
    for answers, expected_stops in [
        (
            [cs.AnonymousAccess.NO_ANSWER, cs.AnonymousAccess.ALLOWED],
            [(cs.SERVICE_QDRANT,)],
        ),
        ([cs.AnonymousAccess.NO_ANSWER, cs.AnonymousAccess.REFUSED], []),
    ]:
        with (
            patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=True),
            patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=False),
            patch(
                "codebase_rag.stack.manager.qdrant_anonymous_access",
                side_effect=answers,
            ) as qp,
            patch.object(mgr, "stop") as stop,
        ):
            err, _ = _failure_of(lambda: mgr.wait_healthy(0))
        assert isinstance(err, StackError)
        assert qp.call_count == len(answers)
        assert [c.args for c in stop.call_args_list] == expected_stops

    monkeypatch.setattr(cs, "STARTED_SERVICES_CHECK_TIMEOUT_S", 0.05)
    monkeypatch.setattr(cs, "DEFAULT_HEALTH_INTERVAL_S", 0.01)
    with (
        patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=True),
        patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=False),
        patch(
            "codebase_rag.stack.manager.qdrant_anonymous_access",
            return_value=cs.AnonymousAccess.NO_ANSWER,
        ) as qp,
        patch.object(mgr, "stop") as stop,
        pytest.raises(StackError, match="qdrant did not become healthy"),
    ):
        mgr.wait_healthy(0)
    assert qp.call_count > 1
    assert stop.call_count == 0


def test_running_stack_cli_restart_stop_and_container_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "MEMGRAPH_USERNAME", "cgr")
    monkeypatch.setattr(settings, "MEMGRAPH_PASSWORD", "s3cret")
    monkeypatch.setattr(settings, "QDRANT_API_KEY", "qdrant-key")
    monkeypatch.setattr(settings, "QDRANT_URL", BUNDLED_QDRANT_URL)
    mgr = _manager(tmp_path)

    # Running open stack is refused without stopping; protected stack succeeds.
    with patch.object(mgr, "stop") as stop:
        err, _, _, _ = _ensure_running_on_a_healthy_stack(mgr, True, True)
    assert err is not None
    assert "still accept" in err
    assert cs.SERVICE_MEMGRAPH in err
    assert cs.SERVICE_QDRANT in err
    stop.assert_not_called()

    err, _, _, _ = _ensure_running_on_a_healthy_stack(mgr, False, False)
    assert err is None

    # Wrong Qdrant key is refused only when plain-HTTP opt-in is enabled, and left running.
    monkeypatch.setattr(settings, "QDRANT_ALLOW_INSECURE_API_KEY", False)
    err, _, _, key_probe = _ensure_running_on_a_healthy_stack(
        mgr, False, False, qdrant_key_accepted=False
    )
    assert err is None
    assert key_probe.call_count == 0

    monkeypatch.setattr(settings, "QDRANT_ALLOW_INSECURE_API_KEY", True)
    err, _, _, _ = _ensure_running_on_a_healthy_stack(
        mgr, False, False, qdrant_key_accepted=False
    )
    assert err is not None
    assert "rejects the configured QDRANT_API_KEY" in err
    with (
        patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=True),
        patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True),
        patch("codebase_rag.stack.manager.qdrant_accepts_key", return_value=False),
        _left_running(mgr, memgraph_open=False) as stop,
        pytest.raises(StackError, match="rejects the configured QDRANT_API_KEY"),
    ):
        mgr.wait_healthy(0)
    stop.assert_not_called()

    # Memgraph rejecting login fails ensure_running without calling up(), and reports clearly in wait_healthy.
    with (
        patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=False),
        patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True),
        patch(
            "codebase_rag.stack.manager.memgraph_rejects_credentials", return_value=True
        ),
        patch.object(mgr, "up") as up,
        pytest.raises(StackError, match="rejects the configured"),
    ):
        mgr.ensure_running()
    up.assert_not_called()

    for rejected, msg in [
        (True, "rejects the configured"),
        (False, "did not become healthy"),
    ]:
        with (
            patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=False),
            patch(
                "codebase_rag.stack.manager.memgraph_rejects_credentials",
                return_value=rejected,
            ),
            _left_running(mgr, memgraph_open=False),
            pytest.raises(StackError, match=msg),
        ):
            mgr.wait_healthy(timeout=0)

    # `cgr daemon restart` stops an open service; `mgr.stop` issues compose stop.
    with (
        patch.object(stack_cli, "StackManager", return_value=mgr),
        patch.object(mgr, "restart"),
        patch.object(mgr, "stop") as stop,
        patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=True),
        patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True),
        patch(
            "codebase_rag.stack.manager.memgraph_accepts_anonymous", return_value=True
        ),
        patch(
            "codebase_rag.stack.manager.qdrant_accepts_anonymous", return_value=False
        ),
    ):
        res = CliRunner().invoke(stack_cli.cli, ["restart"])
    assert res.exit_code == 1
    assert "still accept" in res.output
    stop.assert_called_once_with(cs.SERVICE_MEMGRAPH)

    mgr.ensure_compose_file()
    with (
        patch(
            "codebase_rag.stack.manager.shutil.which", return_value="/usr/bin/docker"
        ),
        patch(
            "codebase_rag.stack.manager.subprocess.run",
            return_value=subprocess.CompletedProcess([], 0),
        ) as run,
    ):
        mgr.stop()
        mgr.stop(cs.SERVICE_MEMGRAPH)
    assert run.call_args_list[0].args[0][-1] == "stop"
    assert run.call_args_list[1].args[0][-2:] == ["stop", cs.SERVICE_MEMGRAPH]

    # `_running_containers` & `_container_ids` error handling.
    monkeypatch.setattr(manager_module, "_container_ids", REAL_CONTAINER_IDS)
    monkeypatch.setattr(settings, "QDRANT_API_KEY", None)
    with patch(
        "codebase_rag.stack.manager.subprocess.run",
        return_value=subprocess.CompletedProcess([], 0, stdout="a1b2\n"),
    ) as run:
        assert _manager(tmp_path)._running_containers() == {cs.SERVICE_MEMGRAPH: "a1b2"}
    assert run.call_args.args[0][-5:] == [
        "ps",
        "--quiet",
        "--status",
        "running",
        cs.SERVICE_MEMGRAPH,
    ]
    for outcome in (
        subprocess.CompletedProcess([], 1, "", "no"),
        subprocess.TimeoutExpired(["docker"], 10),
        FileNotFoundError("docker"),
    ):
        with patch("codebase_rag.stack.manager.subprocess.run", side_effect=[outcome]):
            assert REAL_CONTAINER_IDS(["docker", "compose", "ps"], {}) is None

    # Without credentials, running stack and wait_healthy skip auth probes.
    monkeypatch.setattr(settings, "MEMGRAPH_USERNAME", None)
    monkeypatch.setattr(settings, "MEMGRAPH_PASSWORD", None)
    no_cred = _manager(tmp_path)
    err, mg_p, qd_p, _ = _ensure_running_on_a_healthy_stack(no_cred, True, True)
    assert err is None
    assert mg_p.call_count == 0
    assert qd_p.call_count == 0
    with (
        patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=False),
        patch("codebase_rag.stack.manager.memgraph_rejects_credentials") as rej,
        patch("codebase_rag.stack.manager.memgraph_anonymous_access") as mga,
        patch("codebase_rag.stack.manager.qdrant_anonymous_access") as qda,
        pytest.raises(StackError, match="did not become healthy"),
    ):
        no_cred.wait_healthy(timeout=0)
    assert rej.call_count == 0
    assert mga.call_count == 0
    assert qda.call_count == 0


class TestAppStartOnARunningStack:
    @pytest.fixture
    def _disable_stack_autostart(self) -> None:
        return

    @pytest.mark.usefixtures("credentials")
    def test_maybe_start_stack_enforces_auth_on_running_stack(
        self, tmp_path: Path
    ) -> None:
        from codebase_rag.cli import _maybe_start_stack
        from codebase_rag.cli_runtime import app_context

        mgr = _manager(tmp_path)
        for open_access in (True, False):
            exit_code: int | None = None
            with (
                patch("codebase_rag.cli.StackManager", return_value=mgr),
                patch(
                    "codebase_rag.stack.manager.wait_for_memgraph", return_value=True
                ),
                patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True),
                patch(
                    "codebase_rag.stack.manager.memgraph_accepts_anonymous",
                    return_value=open_access,
                ),
                patch(
                    "codebase_rag.stack.manager.qdrant_accepts_anonymous",
                    return_value=open_access,
                ),
                patch.object(app_context.console, "print") as printed,
                patch.object(mgr, "ensure_running") as ensure_running,
            ):
                try:
                    _maybe_start_stack()
                except typer.Exit as exited:
                    exit_code = exited.exit_code
            shown = " ".join(str(c.args[0]) for c in printed.call_args_list)
            if open_access:
                assert exit_code == 1
                assert "still accept" in shown
                assert cs.SERVICE_MEMGRAPH in shown
                assert cs.SERVICE_QDRANT in shown
            else:
                assert exit_code is None
                assert shown == ""
                ensure_running.assert_not_called()


@pytest.mark.usefixtures("mgclient_in_this_process")
def test_memgraph_and_qdrant_health_probes_and_http_security(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Bolt probes: with login, without login, anonymous, auth failure vs refused connection.
    with patch.object(health.mgclient, "connect") as connect:
        assert health._bolt_reachable("localhost", 7687, ("cgr", "s3cret"))
        connect.assert_called_once_with(
            host="localhost", port=7687, username="cgr", password="s3cret"
        )
    with patch.object(health.mgclient, "connect") as connect:
        assert health._bolt_reachable("localhost", 7687)
        connect.assert_called_once_with(host="localhost", port=7687)
    with patch.object(health.mgclient, "connect") as connect:
        assert health.memgraph_accepts_anonymous("localhost", 7687)
        assert (
            health.memgraph_anonymous_access("localhost", 7687)
            is cs.AnonymousAccess.ALLOWED
        )
        assert not health.memgraph_rejects_credentials(
            "localhost", 7687, ("cgr", "s3cret")
        )
        assert connect.return_value.close.call_count == 3

    for msg, rejected, access in [
        ("Authentication failure", True, cs.AnonymousAccess.REFUSED),
        (
            "couldn't connect to host: Connection refused",
            False,
            cs.AnonymousAccess.NO_ANSWER,
        ),
    ]:
        with patch.object(
            health.mgclient,
            "connect",
            side_effect=health.mgclient.OperationalError(msg),
        ):
            assert (
                health.memgraph_rejects_credentials(
                    "localhost", 7687, ("cgr", "s3cret")
                )
                is rejected
            )
            assert health.memgraph_anonymous_access("localhost", 7687) is access

    # Qdrant probes: data endpoint without header, POST write-probe with api-key, status mapping, IPv6 & host.
    with patch.object(
        health._DIRECT_OPENER, "open", return_value=_ok_response()
    ) as open_url:
        assert health.qdrant_accepts_anonymous(6333)
        req = open_url.call_args.args[0]
        assert req.full_url.endswith(cs.QDRANT_DATA_PROBE_PATH)
        assert not req.has_header(cs.QDRANT_API_KEY_HEADER.capitalize())

        assert health.qdrant_accepts_key(6333, "qdrant-key")
        req = open_url.call_args.args[0]
        assert req.get_method() == "POST"
        assert req.full_url == "http://127.0.0.1:6333/collections/aliases"
        assert json.loads(req.data) == {"actions": []}
        assert req.get_header(cs.QDRANT_API_KEY_HEADER.capitalize()) == "qdrant-key"
        assert req.get_header("Content-type") == "application/json"

        assert health.qdrant_accepts_anonymous(6333, host="::1")
        assert open_url.call_args.args[0].full_url == "http://[::1]:6333/collections"
        assert health.qdrant_anonymous_access(6333) is cs.AnonymousAccess.ALLOWED

    for status, access in [
        (401, cs.AnonymousAccess.REFUSED),
        (403, cs.AnonymousAccess.REFUSED),
        (503, cs.AnonymousAccess.NO_ANSWER),
    ]:
        err = urllib.error.HTTPError(
            "http://127.0.0.1:6333/collections", status, "", Message(), None
        )
        with patch.object(health._DIRECT_OPENER, "open", side_effect=err):
            assert health.qdrant_anonymous_access(6333) is access
            if status in (401, 403):
                assert not health.qdrant_accepts_key(6333, "qdrant-key")
                if status == 401:
                    assert not health.qdrant_accepts_anonymous(6333)

    with patch.object(
        health._DIRECT_OPENER,
        "open",
        side_effect=urllib.error.URLError(ConnectionRefusedError()),
    ):
        assert health.qdrant_anonymous_access(6333) is cs.AnonymousAccess.NO_ANSWER

    with patch.object(health, "_http_reachable", return_value=True) as reachable:
        assert health.wait_for_qdrant(6333, timeout=1, host="192.168.1.5")
    reachable.assert_called_once_with("http://192.168.1.5:6333/readyz")

    # Real loopback servers: bypass HTTP_PROXY and never follow 302 redirects with api-key.
    class _Ok(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()

        def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
            return

    for name in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    with _loopback_server(_Ok) as port:
        assert health.qdrant_accepts_key(port, "qdrant-key")
        assert health.wait_for_qdrant(port, timeout=2, interval=0.1)

    received: list[str | None] = []

    class _Elsewhere(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            received.append(self.headers.get(cs.QDRANT_API_KEY_HEADER))
            self.send_response(200)
            self.end_headers()

        def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
            return

    with _loopback_server(_Elsewhere) as elsewhere_port:

        class _Redirecting(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{elsewhere_port}/")
                self.end_headers()

            def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
                return

        with _loopback_server(_Redirecting) as qdrant_port:
            assert not health.qdrant_accepts_key(qdrant_port, "qdrant-key")
    assert received == []


@pytest.mark.usefixtures("credentials")
def test_qdrant_url_bind_host_and_published_endpoint_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert manager_module._is_local_address("127.0.0.1")
    assert not manager_module._is_local_address("203.0.113.1")

    for url, bind, port, named in [
        ("http://localhost:6333", "127.0.0.1", 6333, True),
        ("http://127.0.0.1:6333", "127.0.0.1", 6333, True),
        ("http://localhost", "127.0.0.1", 6333, True),
        ("http://localhost:16333", "127.0.0.1", 16333, True),
        ("http://localhost:7333", "127.0.0.1", 6333, False),
        ("http://127.0.0.2:6333", "127.0.0.1", 6333, False),
        ("http://127.0.0.1:16333", "0.0.0.0", 16333, True),
        ("http://localhost:16333", "", 16333, True),
        ("https://203.0.113.7:6333", "0.0.0.0", 6333, False),
        ("http://localhost:notaport", "127.0.0.1", 6333, False),
        ("not a url", "127.0.0.1", 6333, False),
        (None, "127.0.0.1", 6333, False),
    ]:
        assert manager_module._names_published_qdrant(url, bind, port) is named

    # Cloud Qdrant key is never forwarded into local container or probed locally.
    monkeypatch.setattr(settings, "QDRANT_URL", "https://203.0.113.7:6333")
    monkeypatch.setattr(settings, "QDRANT_ALLOW_INSECURE_API_KEY", True)
    mgr = _manager(tmp_path)
    assert cs.ENV_QDRANT_API_KEY not in mgr._compose_env()
    err, _, qp, kp = _ensure_running_on_a_healthy_stack(
        mgr, False, True, qdrant_key_accepted=False
    )
    assert err is None
    assert qp.call_count == 0
    assert kp.call_count == 0

    # `status()` does not resolve DNS; bind host resolution follows env > .env > 127.0.0.1.
    with (
        patch.object(manager_module, "_is_local_address") as resolve,
        patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=True),
        patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True),
    ):
        mgr.status()
    resolve.assert_not_called()

    for idx, (env_val, dotenv, expected_bind) in enumerate(
        [
            (None, None, "127.0.0.1"),
            ("192.168.1.5", None, "192.168.1.5"),
            (None, "CGR_STACK_BIND_HOST=0.0.0.0\n", "0.0.0.0"),
            ("192.168.1.5", "CGR_STACK_BIND_HOST=0.0.0.0\n", "192.168.1.5"),
            ("", "CGR_STACK_BIND_HOST=0.0.0.0\n", "127.0.0.1"),
            (None, "CGR_STACK_BIND_HOST=\n", "127.0.0.1"),
        ]
    ):
        d = tmp_path / f"bind_{idx}"
        d.mkdir()
        if env_val is None:
            monkeypatch.delenv(cs.COMPOSE_BIND_HOST_VAR, raising=False)
        else:
            monkeypatch.setenv(cs.COMPOSE_BIND_HOST_VAR, env_val)
        if dotenv is not None:
            (d / cs.COMPOSE_DOTENV_FILENAME).write_text(dotenv)
        assert manager_module._bind_host(d) == expected_bind

    # Stack reaches Qdrant on bind address (and probes from .env).
    for bind, probe_host in [
        (None, "127.0.0.1"),
        ("0.0.0.0", "127.0.0.1"),
        ("::", "127.0.0.1"),
        ("192.168.1.5", "192.168.1.5"),
    ]:
        if bind is None:
            monkeypatch.delenv(cs.COMPOSE_BIND_HOST_VAR, raising=False)
        else:
            monkeypatch.setenv(cs.COMPOSE_BIND_HOST_VAR, bind)
        with (
            patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=True),
            patch(
                "codebase_rag.stack.manager.wait_for_qdrant", return_value=True
            ) as rp,
        ):
            st = _manager(tmp_path).status()
        assert rp.call_args.kwargs["host"] == probe_host
        assert st.qdrant_endpoint == f"{probe_host}:6333"

    # Compose-resolved published Qdrant port drives key forwarding, locate_published_qdrant, and wait_healthy.
    monkeypatch.delenv(cs.COMPOSE_BIND_HOST_VAR, raising=False)
    monkeypatch.setattr(
        manager_module, "_is_local_address", lambda h: h in ("192.168.1.5", "localhost")
    )
    published = {cs.SERVICE_QDRANT: _qdrant_ports("0.0.0.0", "16333")}
    for url, forwarded in [
        ("http://192.168.1.5:16333", True),
        ("http://localhost:16333", True),
        ("http://localhost:6333", False),
        ("http://192.168.1.6:16333", False),
    ]:
        monkeypatch.setattr(settings, "QDRANT_URL", url)
        cfg = _compose_config(
            MATCHING_ENV if forwarded else _without_qdrant_key(MATCHING_ENV), published
        )
        started: list[dict[str, str]] = []

        def _run(
            cmd: list[str],
            *,
            env: dict[str, str],
            _cfg: subprocess.CompletedProcess[str] = cfg,
            **_: object,
        ) -> subprocess.CompletedProcess[str]:
            if cmd[-2:] == ["up", "-d"]:
                started.append(env)
                return subprocess.CompletedProcess(cmd, 0)
            return _cfg

        m = _manager(tmp_path)
        with (
            patch.object(m, "check_docker"),
            patch("codebase_rag.stack.manager.subprocess.run", side_effect=_run),
        ):
            m.up()
        assert (started[0].get(cs.ENV_QDRANT_API_KEY) == "qdrant-key") is forwarded

    # Running stack locates Compose-published Qdrant port; skipped when QDRANT_API_KEY is unset.
    monkeypatch.setattr(settings, "QDRANT_URL", "http://localhost:16333")
    m = _manager(tmp_path)
    m.ensure_compose_file()
    cfg = _compose_config(
        MATCHING_ENV, {cs.SERVICE_QDRANT: _qdrant_ports("127.0.0.1", "16333")}
    )
    with (
        patch(
            "codebase_rag.stack.manager.shutil.which", return_value="/usr/bin/docker"
        ),
        patch("codebase_rag.stack.manager.subprocess.run", return_value=cfg),
        patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=True),
        patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True) as rp,
        patch(
            "codebase_rag.stack.manager.memgraph_accepts_anonymous", return_value=False
        ),
        patch(
            "codebase_rag.stack.manager.qdrant_accepts_anonymous", return_value=True
        ) as qp,
        pytest.raises(StackError, match="still accept"),
    ):
        m.ensure_running()
    assert rp.call_args.args[0] == 16333
    qp.assert_called_once_with(16333, host="127.0.0.1")

    monkeypatch.setattr(settings, "QDRANT_API_KEY", None)
    with (
        patch(
            "codebase_rag.stack.manager.shutil.which", return_value="/usr/bin/docker"
        ),
        patch("codebase_rag.stack.manager.subprocess.run") as run,
    ):
        _manager(tmp_path).locate_published_qdrant()
    run.assert_not_called()

    # `up()` updates probe endpoint from Compose ports (or keeps default when absent).
    for host_ip, pub, expected in [
        ("192.168.1.5", "16333", ("192.168.1.5", 16333)),
        ("0.0.0.0", "6333", ("127.0.0.1", 6333)),
        (None, "16333", ("127.0.0.1", 16333)),
    ]:
        c = _compose_config(
            _without_qdrant_key(MATCHING_ENV),
            {cs.SERVICE_QDRANT: _qdrant_ports(host_ip, pub)},
        )
        m = _manager(tmp_path)
        with (
            patch.object(m, "check_docker"),
            patch(
                "codebase_rag.stack.manager.subprocess.run",
                side_effect=[c, subprocess.CompletedProcess([], 0)],
            ),
        ):
            m.up()
        actual = (m.qdrant_host, m.qdrant_port)
        assert actual == expected

    for ports in (None, [], [{"mode": "ingress", "target": 6334, "published": "6334"}]):
        c = _compose_config(
            _without_qdrant_key(MATCHING_ENV),
            None if ports is None else {cs.SERVICE_QDRANT: ports},
        )
        m = _manager(tmp_path)
        with (
            patch.object(m, "check_docker"),
            patch(
                "codebase_rag.stack.manager.subprocess.run",
                side_effect=[c, subprocess.CompletedProcess([], 0)],
            ),
        ):
            m.up()
        assert (m.qdrant_host, m.qdrant_port) == ("127.0.0.1", 6333)
