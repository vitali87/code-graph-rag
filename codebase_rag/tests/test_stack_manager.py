from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest
import typer
import yaml
from click.testing import CliRunner, Result
from loguru import logger

from codebase_rag.config import settings
from codebase_rag.stack import cli as stack_cli
from codebase_rag.stack import constants as stack_cs
from codebase_rag.stack.manager import StackError, StackManager, StackStatus

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_PATH = REPO_ROOT / "codebase_rag" / "docker-compose.yaml"
PUBLIC_COMPOSE = 'services:\n  memgraph:\n    ports:\n      - "7687:7687"\n'
LOOPBACK_COMPOSE = 'services:\n  memgraph:\n    ports:\n      - "127.0.0.1:7687:7687"\n'


def _fake_subprocess_result(
    returncode: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=[], returncode=returncode, stdout=stdout, stderr=stderr
    )


def _make_compose_source(tmp_path: Path) -> Path:
    src = tmp_path / "src_compose.yaml"
    src.write_text("services: {}\n", encoding="utf-8")
    return src


def _warnings_from(action: Callable[[], object]) -> list[str]:
    messages: list[str] = []
    sink_id = logger.add(messages.append, level="WARNING")
    try:
        action()
    finally:
        logger.remove(sink_id)
    return messages


@pytest.fixture
def stack_home(tmp_path: Path) -> Path:
    home = tmp_path / "cgr-home"
    home.mkdir()
    return home


def test_compose_file_rendering_loopback_and_telemetry_defaults(
    stack_home: Path, tmp_path: Path
) -> None:
    # Copy when missing, preserve existing, error when source missing.
    src = _make_compose_source(tmp_path)
    mgr = StackManager(home=stack_home, package_compose=src)
    target = mgr.ensure_compose_file()
    assert target == stack_home / stack_cs.COMPOSE_FILENAME
    assert target.read_text(encoding="utf-8") == src.read_text(encoding="utf-8")

    target.write_text("custom: yes\n", encoding="utf-8")
    assert mgr.ensure_compose_file().read_text(encoding="utf-8") == "custom: yes\n"

    _target = StackManager(
        home=tmp_path / "missing-home", package_compose=tmp_path / "nope.yaml"
    )
    with pytest.raises(StackError):
        _target.ensure_compose_file()

    # Packaged docker-compose.yaml defaults every port to loopback, covers all services, and disables vendor telemetry.
    rendered = StackManager(
        home=tmp_path / "pkg-home", package_compose=COMPOSE_PATH
    ).ensure_compose_file()
    compose = yaml.safe_load(rendered.read_text(encoding="utf-8"))
    services = compose["services"]
    published = [
        (svc, mapping)
        for svc, spec in services.items()
        for mapping in spec.get("ports", [])
    ]
    assert {"memgraph", "lab", "qdrant"} <= {svc for svc, _ in published}
    for svc, mapping in published:
        assert mapping.count(":") >= 2, f"{svc}: {mapping!r} binds 0.0.0.0"
        assert mapping.startswith(f"${{{stack_cs.COMPOSE_BIND_HOST_VAR}:-127.0.0.1}}:")
    assert {m.rsplit(":", 1)[-1] for _, m in published} == {
        "7687",
        "7444",
        "3000",
        "6333",
        "6334",
    }

    assert "--telemetry-enabled=false" in services[stack_cs.SERVICE_MEMGRAPH]["command"]
    qdrant_env = services[stack_cs.SERVICE_QDRANT]["environment"]
    qdrant_pairs = (
        {str(k): str(v) for k, v in qdrant_env.items()}
        if isinstance(qdrant_env, dict)
        else {str(e).partition("=")[0]: str(e).partition("=")[2] for e in qdrant_env}
    )
    assert qdrant_pairs.get("QDRANT__TELEMETRY_DISABLED") == "true"
    assert qdrant_pairs["QDRANT__SERVICE__API_KEY"] == ""


def test_docker_checks_status_compose_cmd_and_ensure_running(
    stack_home: Path, tmp_path: Path
) -> None:
    src = _make_compose_source(tmp_path)
    mgr = StackManager(home=stack_home, package_compose=src, project_name="cgr-test")

    cmd = mgr._compose_cmd("up", "-d")
    assert cmd[:2] == ["docker", "compose"]
    assert "-p" in cmd
    assert "cgr-test" in cmd
    assert "-f" in cmd
    assert str(mgr.compose_file) in cmd
    assert cmd[-2:] == ["up", "-d"]

    with patch("codebase_rag.stack.manager.shutil.which", return_value=None):
        with pytest.raises(StackError, match="(?i)docker not found"):
            mgr.check_docker()

    with (
        patch(
            "codebase_rag.stack.manager.shutil.which", return_value="/usr/bin/docker"
        ),
        patch(
            "codebase_rag.stack.manager.subprocess.run",
            return_value=_fake_subprocess_result(1, stderr="daemon down"),
        ),
        pytest.raises(StackError, match="(?i)daemon"),
    ):
        mgr.check_docker()

    with (
        patch(
            "codebase_rag.stack.manager.shutil.which", return_value="/usr/bin/docker"
        ),
        patch(
            "codebase_rag.stack.manager.subprocess.run",
            side_effect=lambda c, **_: _fake_subprocess_result(
                0 if c[:2] == ["docker", "info"] else 1
            ),
        ),
        pytest.raises(StackError, match="(?i)compose"),
    ):
        mgr.check_docker()

    for mg, qd, expected in [
        (False, False, stack_cs.StackState.STOPPED),
        (True, True, stack_cs.StackState.RUNNING),
        (True, False, stack_cs.StackState.PARTIAL),
    ]:
        with (
            patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=mg),
            patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=qd),
        ):
            assert mgr.status().state == expected

    # ensure_running skips docker when already up, starts when stopped.
    with (
        patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=True),
        patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True),
        patch.object(mgr, "up") as mock_up,
        patch.object(mgr, "wait_healthy") as mock_wait,
    ):
        assert mgr.ensure_running().state == stack_cs.StackState.RUNNING
    mock_up.assert_not_called()
    mock_wait.assert_not_called()

    state = {"up": False}
    with (
        patch(
            "codebase_rag.stack.manager.wait_for_memgraph",
            side_effect=lambda *_, **__: state["up"],
        ),
        patch(
            "codebase_rag.stack.manager.wait_for_qdrant",
            side_effect=lambda *_, **__: state["up"],
        ),
        patch.object(mgr, "_raise_if_memgraph_runs_elsewhere"),
        patch.object(
            mgr, "up", side_effect=lambda *_, **__: state.__setitem__("up", True)
        ) as mock_up,
        patch.object(mgr, "wait_healthy") as mock_wait,
    ):
        assert mgr.ensure_running().state == stack_cs.StackState.RUNNING
    mock_up.assert_called_once()
    mock_wait.assert_called_once()

    with (
        patch.object(mgr, "check_docker"),
        patch(
            "codebase_rag.stack.manager.subprocess.run",
            return_value=_fake_subprocess_result(1, stderr="boom"),
        ),
        pytest.raises(StackError, match="boom|Failed"),
    ):
        mgr.up()


class TestStopWithoutAComposeFile:
    """The stack was started from another CGR_HOME, or its file is gone."""

    @pytest.fixture
    def docker(self, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
        commands: list[list[str]] = []
        self.replies = {
            "ps": _fake_subprocess_result(stdout="aa\nbb\n"),
            "stop": _fake_subprocess_result(),
        }

        def run(
            command: list[str], **_options: object
        ) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            return self.replies[command[1]]

        monkeypatch.setattr("codebase_rag.stack.manager.subprocess.run", run)
        monkeypatch.setattr(
            "codebase_rag.stack.manager.shutil.which", lambda _name: "docker"
        )
        return commands

    def test_the_containers_docker_lists_for_the_project_are_stopped(
        self, stack_home: Path, docker: list[list[str]]
    ) -> None:
        StackManager(home=stack_home).down()

        listing, stopping = docker
        assert "label=com.docker.compose.project=cgr" in listing
        assert stopping == ["docker", "stop", "aa", "bb"]
        assert not any("compose" in command for command in docker)

    def test_the_cleanup_of_a_failed_start_stops_no_container_by_label(
        self, stack_home: Path, docker: list[list[str]]
    ) -> None:
        StackManager(home=stack_home).stop("qdrant")

        assert docker == []

    def test_a_restart_that_cannot_start_again_stops_nothing(
        self, stack_home: Path, docker: list[list[str]]
    ) -> None:
        self.replies["info"] = _fake_subprocess_result()
        self.replies["compose"] = _fake_subprocess_result(1, stderr="no such plugin")
        manager = StackManager(home=stack_home)

        with pytest.raises(StackError):
            manager.restart()

        assert "stop" not in [command[1] for command in docker]

    def test_nothing_running_is_nothing_to_stop(
        self, stack_home: Path, docker: list[list[str]]
    ) -> None:
        self.replies["ps"] = _fake_subprocess_result()

        StackManager(home=stack_home).down()

        assert [command[1] for command in docker] == ["ps"]

    @pytest.mark.parametrize("failing", ["ps", "stop"])
    def test_a_stack_docker_did_not_stop_is_not_reported_as_stopped(
        self, stack_home: Path, docker: list[list[str]], failing: str
    ) -> None:
        self.replies[failing] = _fake_subprocess_result(1, stderr="no answer")
        manager = StackManager(home=stack_home)

        with pytest.raises(StackError, match="no answer"):
            manager.down()

    def test_without_docker_there_is_no_stack(
        self, stack_home: Path, docker: list[list[str]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "codebase_rag.stack.manager.shutil.which", lambda _name: None
        )

        StackManager(home=stack_home).down()

        assert docker == []


class TestPublicPortWarnings:
    @pytest.fixture
    def _disable_stack_autostart(self) -> None:
        return

    def test_malformed_and_public_port_detection_across_entry_points(
        self, stack_home: Path, tmp_path: Path
    ) -> None:
        from codebase_rag.cli import _maybe_start_stack

        target = stack_home / stack_cs.COMPOSE_FILENAME
        # Malformed YAML / ports / invalid UTF-8 never crash.
        for bad in (
            "services:\n  memgraph:\n    ports: 8080\n",
            'services:\n  memgraph:\n    ports: "8080:8080"\n',
        ):
            target.write_text(bad, encoding="utf-8")
            assert StackManager._public_port_mappings(target) == []
        target.write_bytes(b"services:\n  \xff\xfe broken\n")
        assert StackManager._public_port_mappings(target) == []

        # Public port variants warn; loopback/IPv6-loopback/long-form-loopback stay quiet.
        for idx, (yaml_text, expect_warn, expect_substr) in enumerate(
            [
                (PUBLIC_COMPOSE, True, "ALL interfaces"),
                (COMPOSE_PATH.read_text(encoding="utf-8"), False, ""),
                (LOOPBACK_COMPOSE, False, ""),
                (
                    'services:\n  qdrant:\n    ports:\n      - "0.0.0.0:6333:6333"\n',
                    True,
                    "ALL interfaces",
                ),
                (
                    'services:\n  qdrant:\n    ports:\n      - "[::]:6333:6333"\n',
                    True,
                    "ALL interfaces",
                ),
                (
                    'services:\n  qdrant:\n    ports:\n      - "[::1]:6333:6333"\n',
                    False,
                    "",
                ),
                (
                    'services:\n  qdrant:\n    ports:\n      - target: 6333\n        published: 6333\n        host_ip: "127.0.0.1"\n',
                    False,
                    "",
                ),
                (
                    "services:\n  qdrant:\n    ports:\n      - target: 6333\n        published: 6333\n        host_ip: null\n",
                    True,
                    "ALL interfaces",
                ),
                (
                    'services:\n  memgraph:\n    ports:\n      - "${CGR_STACK_BIND_HOST:-127.0.0.1}:7687:7687"\n'
                    '  qdrant:\n    ports:\n      - "6333:6333"\n',
                    True,
                    "qdrant",
                ),
                (
                    '# CGR_STACK_BIND_HOST comment\nservices:\n  qdrant:\n    ports:\n      - "6333:6333"\n',
                    True,
                    "ALL interfaces",
                ),
            ]
        ):
            home = tmp_path / f"h_{idx}"
            home.mkdir()
            (home / stack_cs.COMPOSE_FILENAME).write_text(yaml_text, encoding="utf-8")
            mgr = StackManager(home=home, package_compose=COMPOSE_PATH)
            msgs = _warnings_from(mgr.ensure_compose_file)
            assert (
                any(expect_substr in m for m in msgs) if expect_warn else msgs == []
            ), (idx, msgs)
            assert mgr.compose_file.read_text(encoding="utf-8") == yaml_text

        # Already-running ensure_running, daemon status, and _maybe_start_stack all warn on public ports & stay quiet on loopback/absent.
        src = _make_compose_source(tmp_path)
        for content, should_warn in [
            (PUBLIC_COMPOSE, True),
            (LOOPBACK_COMPOSE, False),
            (None, False),
        ]:
            home = tmp_path / f"entry_{should_warn}_{content is None}"
            home.mkdir()
            if content is not None:
                (home / stack_cs.COMPOSE_FILENAME).write_text(content, encoding="utf-8")
            mgr = StackManager(home=home, package_compose=src)
            with (
                patch(
                    "codebase_rag.stack.manager.wait_for_memgraph", return_value=True
                ),
                patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True),
                patch("codebase_rag.stack.cli.StackManager", return_value=mgr),
                patch("codebase_rag.cli.StackManager", return_value=mgr),
                patch.object(mgr, "up") as mock_up,
            ):
                m1 = _warnings_from(mgr.ensure_running)
                m2 = _warnings_from(
                    lambda: CliRunner().invoke(stack_cli.status_cmd, [])
                )
                m3 = _warnings_from(_maybe_start_stack)
            mock_up.assert_not_called()
            for msgs in (m1, m2, m3):
                assert any("ALL interfaces" in m for m in msgs) is should_warn, msgs


class TestImplicitStartKeepsRunningMemgraph:
    RUNNING_PORT = 7687
    REQUESTED_PORT = 7690

    @pytest.fixture(autouse=True)
    def _no_credentials(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "MEMGRAPH_USERNAME", None)
        monkeypatch.setattr(settings, "MEMGRAPH_PASSWORD", None)

    @pytest.fixture
    def _disable_stack_autostart(self) -> None:
        return

    def _start(
        self,
        mgr: StackManager,
        running_memgraph: str,
        action: Callable[[], StackStatus | None],
        published: int = REQUESTED_PORT,
    ) -> tuple[list[list[str]], Exception | None]:
        commands: list[list[str]] = []
        config = json.dumps(
            {
                "services": {
                    stack_cs.SERVICE_MEMGRAPH: {
                        "ports": [
                            {
                                "mode": "ingress",
                                "host_ip": stack_cs.LOOPBACK_HOST,
                                "target": stack_cs.MEMGRAPH_CONTAINER_BOLT_PORT,
                                "published": str(published),
                            }
                        ]
                    }
                }
            }
        )

        def compose(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
            commands.append(cmd)
            if "ps" in cmd:
                return _fake_subprocess_result(stdout=running_memgraph)
            if "config" in cmd:
                return _fake_subprocess_result(stdout=config)
            return _fake_subprocess_result()

        error: Exception | None = None
        with (
            patch(
                "codebase_rag.stack.manager.shutil.which",
                return_value="/usr/bin/docker",
            ),
            patch.object(mgr, "check_docker"),
            patch.object(mgr, "wait_healthy"),
            patch("codebase_rag.stack.manager.subprocess.run", side_effect=compose),
            patch("codebase_rag.stack.manager.wait_for_memgraph", return_value=False),
            patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=False),
        ):
            try:
                action()
            except (StackError, typer.Exit) as e:
                error = e
        return [cmd for cmd in commands if "up" in cmd], error

    def test_implicit_start_protects_running_memgraph_port_while_daemon_moves_it(
        self, stack_home: Path, tmp_path: Path
    ) -> None:
        from codebase_rag.cli import _maybe_start_stack

        def _ps(port: int, one_off: bool = False) -> str:
            return json.dumps(
                {
                    "Service": stack_cs.SERVICE_MEMGRAPH,
                    "Labels": f"com.docker.compose.oneoff={one_off},com.docker.compose.project=cgr",
                    "Publishers": [
                        {
                            "URL": stack_cs.LOOPBACK_HOST,
                            "TargetPort": stack_cs.MEMGRAPH_CONTAINER_BOLT_PORT,
                            "PublishedPort": port,
                            "Protocol": "tcp",
                        }
                    ],
                }
            )

        def _mgr(
            port: int = self.REQUESTED_PORT, keep_file: bool = True
        ) -> StackManager:
            if keep_file:
                (stack_home / stack_cs.COMPOSE_FILENAME).write_text(
                    LOOPBACK_COMPOSE, encoding="utf-8"
                )
            elif (stack_home / stack_cs.COMPOSE_FILENAME).exists():
                (stack_home / stack_cs.COMPOSE_FILENAME).unlink()
            return StackManager(
                home=stack_home,
                package_compose=_make_compose_source(tmp_path),
                memgraph_port=port,
            )

        # Refuses moving a Memgraph running on another port (including compose-published drift, missing file, and _maybe_start_stack).
        ups, err = self._start(_mgr(), _ps(self.RUNNING_PORT), _mgr().ensure_running)
        assert ups == []
        assert isinstance(err, StackError)
        assert all(
            tok in str(err)
            for tok in (
                str(self.RUNNING_PORT),
                str(self.REQUESTED_PORT),
                "MEMGRAPH_PORT",
                "cgr daemon restart",
            )
        )

        m_same = _mgr(port=self.RUNNING_PORT)
        ups, err = self._start(
            m_same,
            _ps(self.RUNNING_PORT),
            m_same.ensure_running,
            published=self.REQUESTED_PORT,
        )
        assert ups == []
        assert isinstance(err, StackError)
        assert str(self.REQUESTED_PORT) in str(err)

        m_nofile = _mgr(keep_file=False)
        ups, err = self._start(
            m_nofile, _ps(self.RUNNING_PORT), m_nofile.ensure_running
        )
        assert ups == []
        assert isinstance(err, StackError)

        m_cli = _mgr()
        with patch("codebase_rag.cli.StackManager", return_value=m_cli):
            ups, err = self._start(m_cli, _ps(self.RUNNING_PORT), _maybe_start_stack)
        assert ups == []
        assert isinstance(err, typer.Exit)
        assert err.exit_code == 1

        # Allows starting when one-off container, same port, or no container running.
        for ps_out in (
            _ps(self.RUNNING_PORT, one_off=True),
            _ps(self.REQUESTED_PORT),
            "",
        ):
            m = _mgr()
            ups, err = self._start(m, ps_out, m.ensure_running)
            assert err is None
            assert len(ups) == 1

        # Explicit `cgr daemon up` and `cgr daemon restart` move Memgraph deliberately.
        for command in ("up", "restart"):
            m = _mgr()
            results: list[Result] = []
            with patch.object(stack_cli, "StackManager", return_value=m):
                ups, _ = self._start(
                    m,
                    _ps(self.RUNNING_PORT),
                    lambda cmd=command: results.append(
                        CliRunner().invoke(stack_cli.cli, [cmd])
                    ),
                )
            assert results[0].exit_code == 0
            assert len(ups) == 1
