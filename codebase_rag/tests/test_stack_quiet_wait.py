from __future__ import annotations

import contextlib
import ctypes.util
import errno
import itertools
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import IO
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner
from loguru import logger

from codebase_rag import constants as root_cs
from codebase_rag.stack import cli as stack_cli
from codebase_rag.stack import constants as cs
from codebase_rag.stack import health
from codebase_rag.stack.manager import StackError, StackManager

MGCLIENT_NOISE = "mg_raw_transport"
STDERR_FD = 2
NEVER_READY_TIMEOUT_S = 0.2

_STARTING_MEMGRAPH = """
import socket, struct, sys
listener = socket.create_server(("127.0.0.1", 0))
print(listener.getsockname()[1], flush=True)
while True:
    conn, _ = listener.accept()
    conn.recv(20)
    if sys.argv[1] == "reset":
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    conn.close()
"""


@contextlib.contextmanager
def _starting_memgraph(mode: str) -> Iterator[int]:
    proc = subprocess.Popen(
        [sys.executable, "-c", _STARTING_MEMGRAPH, mode],
        stdout=subprocess.PIPE,
        text=True,
        encoding=root_cs.ENCODING_UTF8,
    )
    try:
        assert proc.stdout is not None
        yield int(proc.stdout.readline())
    finally:
        proc.kill()
        proc.wait()


@pytest.fixture
def debug_records() -> Iterator[list[tuple[str, str]]]:
    records: list[tuple[str, str]] = []
    sink_id = logger.add(
        lambda m: records.append((m.record["level"].name, m.record["message"])),
        level="DEBUG",
    )
    try:
        yield records
    finally:
        logger.remove(sink_id)


def _manager(home: Path, port: int) -> StackManager:
    mgr = StackManager(
        home=home,
        package_compose=Path("/dev/null"),
        memgraph_host=cs.LOOPBACK_HOST,
        memgraph_port=port,
    )
    mgr.memgraph_credentials = None
    return mgr


def _closed_port() -> int:
    with socket.create_server((cs.LOOPBACK_HOST, 0)) as listener:
        return listener.getsockname()[1]


def _noisy_connect(error: Exception) -> Callable[..., MagicMock]:
    def connect(**_: object) -> MagicMock:
        os.write(STDERR_FD, f"{MGCLIENT_NOISE}: Connection reset by peer\n".encode())
        raise error

    return connect


class _SeparateCRuntime:
    def __init__(self, stderr: int | None) -> None:
        self.fds: dict[int, int] = {}
        if stderr is not None:
            self.fds[STDERR_FD] = os.dup(stderr)

    def _add(self, real_fd: int) -> int:
        fd = next(n for n in itertools.count(STDERR_FD) if n not in self.fds)
        self.fds[fd] = real_fd
        return fd

    def dup(self, fd: int) -> int:
        if fd not in self.fds:
            raise OSError(errno.EBADF, os.strerror(errno.EBADF))
        return self._add(os.dup(self.fds[fd]))

    def dup2(self, fd: int, fd2: int) -> None:
        real_fd = os.dup(self.fds[fd])
        if fd2 in self.fds:
            os.close(self.fds[fd2])
        self.fds[fd2] = real_fd

    def close(self, fd: int) -> None:
        os.close(self.fds.pop(fd))

    def open_file(self, file: IO[bytes]) -> int:
        return self._add(os.dup(file.fileno()))

    def perror(self, text: str) -> None:
        os.write(self.fds[STDERR_FD], f"{text}\n".encode())


def test_memgraph_probes_are_silent_log_at_debug_and_preserve_stderr(
    debug_records: list[tuple[str, str]], capfd: pytest.CaptureFixture[str]
) -> None:
    for mode in ("reset", "close"):
        with _starting_memgraph(mode) as port:
            assert not health.wait_for_memgraph(
                cs.LOOPBACK_HOST, port, timeout=0.15, interval=0.01
            )
            assert capfd.readouterr().err == ""

            assert not health._bolt_reachable(cs.LOOPBACK_HOST, port, ("cgr", "s3cret"))
            assert not health.memgraph_rejects_credentials(
                cs.LOOPBACK_HOST, port, ("cgr", "s3cret")
            )
            debug_records.clear()
            assert (
                health.memgraph_anonymous_access(cs.LOOPBACK_HOST, port)
                is cs.AnonymousAccess.NO_ANSWER
            )
            assert capfd.readouterr().err == ""
            assert [lvl for lvl, txt in debug_records if MGCLIENT_NOISE in txt] == [
                "DEBUG"
            ]

            os.write(STDERR_FD, b"before\n")
            health._bolt_reachable(cs.LOOPBACK_HOST, port)
            os.write(STDERR_FD, b"after\n")
            assert capfd.readouterr().err == "before\nafter\n"


def test_daemon_up_silent_wait_succeeds_and_reports_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "codebase_rag.stack.manager.wait_for_memgraph",
        partial(health.wait_for_memgraph, interval=0.01),
    )
    home = tmp_path / "cgr-home"
    home.mkdir()

    with _starting_memgraph("reset") as port:
        mgr = _manager(home, port)
        # The real mgclient prints through msvcrt.dll on Windows, whose fd 2 the
        # in-process probe does not move and a pytest worker has closed. Once
        # capfd's own file is given that handle's number, the message lands there.
        failing_connect = (
            _noisy_connect(health.mgclient.OperationalError("handshake"))
            if sys.platform == "win32"
            else health.mgclient.connect
        )
        closed = _closed_port()
        probes_after = itertools.count()
        started = threading.Event()

        def _memgraph(**kwargs: object) -> MagicMock:
            if not started.is_set():
                return failing_connect(host=cs.LOOPBACK_HOST, port=closed)
            if next(probes_after) < 3:
                return failing_connect(**kwargs)
            return MagicMock()

        with (
            patch.object(health, "_mgclient_own_c_runtime", return_value=None),
            patch.object(stack_cli, "StackManager", return_value=mgr),
            patch.object(mgr, "locate_published_qdrant"),
            patch.object(mgr, "up", side_effect=started.set),
            patch.object(mgr, "_services_accepting_anonymous", return_value=[]),
            patch.object(mgr, "_raise_if_qdrant_rejects_key"),
            patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True),
            patch.object(health.mgclient, "connect", side_effect=_memgraph),
        ):
            res = CliRunner().invoke(stack_cli.cli, ["up"])
        assert res.exit_code == 0
        assert f"state:    {cs.StackState.RUNNING.value}" in res.output
        assert next(probes_after) > 3
        assert capfd.readouterr().err.count(MGCLIENT_NOISE) == 0

        # A Memgraph that never starts still fails wait_healthy and `daemon up` quietly.
        with (
            patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True),
            pytest.raises(StackError, match="did not become healthy"),
        ):
            mgr.wait_healthy(timeout=NEVER_READY_TIMEOUT_S)

        with (
            patch.object(stack_cli, "StackManager", return_value=mgr),
            patch.object(mgr, "locate_published_qdrant"),
            patch.object(mgr, "up"),
            patch.object(
                mgr,
                "wait_healthy",
                side_effect=lambda: StackManager.wait_healthy(
                    mgr, timeout=NEVER_READY_TIMEOUT_S
                ),
            ),
            patch("codebase_rag.stack.manager.wait_for_qdrant", return_value=True),
        ):
            failed = CliRunner().invoke(stack_cli.cli, ["up"])
        assert failed.exit_code == 1
        assert (
            cs.ERR_STACK_NOT_HEALTHY.format(
                service=cs.SERVICE_MEMGRAPH, timeout=NEVER_READY_TIMEOUT_S
            )
            in failed.output
        )
        assert capfd.readouterr().err.count(MGCLIENT_NOISE) == 0


@pytest.mark.usefixtures("mgclient_in_this_process")
def test_stderr_redirection_errors_concurrency_and_unusable_fd2(
    tmp_path: Path,
    debug_records: list[tuple[str, str]],
    capfd: pytest.CaptureFixture[str],
) -> None:
    # Unexpected probe error propagates and restores stderr.
    with (
        patch.object(
            health.mgclient, "connect", side_effect=_noisy_connect(RuntimeError("bug"))
        ),
        pytest.raises(RuntimeError, match="bug"),
    ):
        health._bolt_reachable(cs.LOOPBACK_HOST, 7687)
    os.write(STDERR_FD, b"after\n")
    assert capfd.readouterr().err == "after\n"

    # Concurrent probes serialize stderr redirection cleanly.
    def _slow_noisy(**_: object) -> MagicMock:
        os.write(STDERR_FD, f"{MGCLIENT_NOISE}: connection closed\n".encode())
        time.sleep(0.01)
        raise health.mgclient.OperationalError("failed to receive handshake")

    with patch.object(health.mgclient, "connect", side_effect=_slow_noisy):
        threads = [
            threading.Thread(
                target=health._bolt_reachable, args=(cs.LOOPBACK_HOST, 7687)
            )
            for _ in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    os.write(STDERR_FD, b"after\n")
    assert capfd.readouterr().err == "after\n"

    # Refused login vs connection refused stay distinct and silent; ready Memgraph closes cleanly.
    for msg, access, rejected in [
        ("Authentication failure", cs.AnonymousAccess.REFUSED, True),
        (
            "couldn't connect to host: Connection refused",
            cs.AnonymousAccess.NO_ANSWER,
            False,
        ),
    ]:
        with patch.object(
            health.mgclient,
            "connect",
            side_effect=_noisy_connect(health.mgclient.OperationalError(msg)),
        ):
            assert health.memgraph_anonymous_access(cs.LOOPBACK_HOST, 7687) is access
            assert (
                health.memgraph_rejects_credentials(
                    cs.LOOPBACK_HOST, 7687, ("cgr", "s3cret")
                )
                is rejected
            )
        assert capfd.readouterr().err == ""

    with patch.object(health.mgclient, "connect") as connect:
        assert health.wait_for_memgraph(cs.LOOPBACK_HOST, 7687, timeout=1.0)
        connect.return_value.close.assert_called_once()
    assert capfd.readouterr().err == ""

    # Closed fd 2 and EBADF fd 2 still probe without crashing or leaking fds.
    rt_closed = _SeparateCRuntime(stderr=None)
    debug_records.clear()
    with (
        patch.object(health, "_PYTHON_C_RUNTIME", rt_closed),
        patch.object(health, "_mgclient_own_c_runtime", return_value=None),
        patch.object(
            health.mgclient,
            "connect",
            side_effect=lambda **_: (
                rt_closed.perror(f"{MGCLIENT_NOISE}_recv: connection closed"),
                (_ for _ in ()).throw(health.mgclient.OperationalError("handshake")),
            ),
        ),
    ):
        assert not health._bolt_reachable(cs.LOOPBACK_HOST, 7687)
    assert rt_closed.fds == {}
    assert [lvl for lvl, txt in debug_records if MGCLIENT_NOISE in txt] == ["DEBUG"]

    with (tmp_path / "terminal").open("wb") as f:
        rt_bad = _SeparateCRuntime(f.fileno())
    try:
        with (
            patch.object(health, "_PYTHON_C_RUNTIME", rt_bad),
            patch.object(health, "_mgclient_own_c_runtime", return_value=None),
            patch.object(rt_bad, "dup", side_effect=OSError(errno.EBADF, "gone")),
            patch.object(rt_bad, "dup2", side_effect=OSError(errno.EBADF, "bad")),
            patch.object(
                health.mgclient,
                "connect",
                side_effect=health.mgclient.OperationalError("handshake"),
            ),
        ):
            assert (
                health.memgraph_anonymous_access(cs.LOOPBACK_HOST, 7687)
                is cs.AnonymousAccess.NO_ANSWER
            )
        assert set(rt_bad.fds) == {STDERR_FD}
    finally:
        for fd in rt_bad.fds.values():
            os.close(fd)


def test_probe_child_mode_silence_and_platform_runtime_detection(
    debug_records: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    assert (health._mgclient_own_c_runtime() is not None) == (sys.platform == "win32")
    with patch.object(sys, "platform", "win32"):
        assert health._mgclient_own_c_runtime() == health._CRuntimeLibrary(
            cs.MGCLIENT_WINDOWS_C_RUNTIME
        )

    runtime = health._mgclient_own_c_runtime() or health._CRuntimeLibrary(
        str(ctypes.util.find_library("c"))
    )
    monkeypatch.setattr(health, "_mgclient_own_c_runtime", lambda: runtime)
    with _starting_memgraph("reset") as port:
        debug_records.clear()
        assert (
            health.memgraph_anonymous_access(cs.LOOPBACK_HOST, port)
            is cs.AnonymousAccess.NO_ANSWER
        )
        assert [lvl for lvl, txt in debug_records if MGCLIENT_NOISE in txt] == ["DEBUG"]
        assert not health._bolt_reachable(cs.LOOPBACK_HOST, port, ("cgr", "s3cret"))
        assert not health.memgraph_rejects_credentials(
            cs.LOOPBACK_HOST, port, ("cgr", "s3cret")
        )
        assert capfd.readouterr().err == ""
