"""Memgraph probes on Windows run mgclient in a child process (issue #2356)."""

from __future__ import annotations

import contextlib
import ctypes.util
import gc
import io
import itertools
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, NoReturn
from unittest.mock import PropertyMock, patch

import pytest
from loguru import logger

from codebase_rag import constants as root_cs
from codebase_rag import mgclient_probe
from codebase_rag.stack import constants as cs
from codebase_rag.stack import health
from codebase_rag.stack import manager as manager_module
from codebase_rag.stack.manager import StackError, StackManager
from codebase_rag.types_defs import MgclientProbeReport, MgclientProbeRequest

STDOUT_FD = 1
STDERR_FD = 2
MGCLIENT_NOISE = "mg_raw_transport"
CLOSED_BY_SERVER = "mg_raw_transport_recv: connection closed by server\n"
RECV_FAILED = "mg_raw_transport_recv"
LOOPBACK = cs.LOOPBACK_HOST
LOGIN = ("cgr", "s3cret")
REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(eq=False)
class _Sink:
    is_console: bool = False
    data: bytearray = field(default_factory=bytearray)

    def write(self, data: bytes) -> None:
        self.data += data

    def text(self) -> str:
        return self.data.decode()


class _CaptureFile:
    is_console = False

    def __init__(self, file: IO[bytes]) -> None:
        self._fileno = file.fileno()

    def write(self, data: bytes) -> None:
        os.write(self._fileno, data)


type _KernelObject = _Sink | _CaptureFile


class _Process:
    def __init__(self) -> None:
        self.objects: dict[int, _KernelObject] = {}
        self.runtimes: list[_CRuntimeModel] = []
        self.closed_while_named: list[str] = []
        self._values = itertools.count(4, 4)

    def open(self, obj: _KernelObject) -> int:
        return self.open_at(next(self._values), obj)

    def open_at(self, value: int, obj: _KernelObject) -> int:
        assert value not in self.objects
        self.objects[value] = obj
        return value

    def duplicate(self, value: int) -> int | None:
        obj = self.objects.get(value)
        return None if obj is None else self.open(obj)

    def close(self, value: int, closer: _CRuntimeModel, fd: int) -> None:
        for runtime in self.runtimes:
            for other_fd, other_value in runtime.fds.items():
                if other_value == value and (runtime, other_fd) != (closer, fd):
                    self.closed_while_named.append(
                        f"{closer.name} fd {fd} closed handle {value}, "
                        f"which {runtime.name} fd {other_fd} names"
                    )
        self.objects.pop(value, None)

    def write(self, value: int, data: bytes) -> None:
        if (obj := self.objects.get(value)) is not None:
            obj.write(data)


class _CRuntimeModel:
    def __init__(
        self, process: _Process, name: str, std_handles: tuple[int, int, int]
    ) -> None:
        self.process = process
        self.name = name
        self.fds: dict[int, int] = dict(enumerate(std_handles))
        self.calls: list[str] = []
        process.runtimes.append(self)

    def _new_fd(self, handle: int) -> int:
        fd = next(f for f in itertools.count() if f not in self.fds)
        self.fds[fd] = handle
        return fd

    def _close_handle(self, fd: int) -> None:
        if fd in (STDOUT_FD, STDERR_FD) and self.fds.get(STDOUT_FD) == self.fds.get(
            STDERR_FD
        ):
            return
        self.process.close(self.fds[fd], self, fd)

    def dup(self, fd: int) -> int:
        self.calls.append(f"_dup({fd})")
        handle = self.process.duplicate(self.fds[fd])
        return -1 if handle is None else self._new_fd(handle)

    def dup2(self, fd: int, fd2: int) -> int:
        self.calls.append(f"_dup2({fd}, {fd2})")
        handle = self.process.duplicate(self.fds[fd])
        if handle is None:
            return -1
        if fd2 in self.fds:
            self._close_handle(fd2)
        self.fds[fd2] = handle
        return 0

    def close(self, fd: int) -> int:
        self.calls.append(f"_close({fd})")
        self._close_handle(fd)
        del self.fds[fd]
        return 0

    def open_osfhandle(self, handle: int) -> int:
        self.calls.append("_open_osfhandle")
        return self._new_fd(handle)

    def write(self, fd: int, data: bytes) -> None:
        self.process.write(self.fds[fd], data)

    def leads_to(self, fd: int) -> _KernelObject | None:
        return self.process.objects.get(self.fds[fd])


class _MsvcrtModel(_CRuntimeModel):
    def __init__(
        self, process: _Process, name: str, std_handles: tuple[int, int, int]
    ) -> None:
        super().__init__(process, name, std_handles)
        self._stderr_buffer = bytearray()
        self._stderr_buffered: bool | None = None

    def fprintf_stderr(self, text: str) -> None:
        if self._stderr_buffered is None:
            obj = self.leads_to(STDERR_FD)
            self._stderr_buffered = obj is None or not obj.is_console
        if self._stderr_buffered:
            self._stderr_buffer += text.encode()
        else:
            self.write(STDERR_FD, text.encode())

    def perror(self, prefix: str) -> None:
        self.write(STDERR_FD, f"{prefix}: No error\n".encode())

    def fflush(self, stream: None) -> int:
        self.calls.append("fflush")
        data, self._stderr_buffer = bytes(self._stderr_buffer), bytearray()
        if data:
            self.write(STDERR_FD, data)
        return 0


@dataclass
class _Windows:
    process: _Process
    terminal: _Sink
    ucrt: _CRuntimeModel
    msvcrt: _MsvcrtModel

    def forget_history(self) -> None:
        self.ucrt.calls.clear()
        self.msvcrt.calls.clear()
        self.process.closed_while_named.clear()


def _through_a_venv(stderr: _Sink | None = None) -> _Windows:
    process = _Process()
    terminal = _Sink(is_console=True)
    std = (
        process.open(_Sink()),
        process.open(terminal),
        process.open(stderr or terminal),
    )
    return _Windows(
        process,
        terminal,
        _CRuntimeModel(process, "ucrt", std),
        _MsvcrtModel(process, "msvcrt", std),
    )


def _on_a_console() -> _Windows:
    process = _Process()
    terminal = _Sink(is_console=True)
    out = process.open(terminal)
    std = (process.open(_Sink()), out, out)
    return _Windows(
        process,
        terminal,
        _CRuntimeModel(process, "ucrt", std),
        _MsvcrtModel(process, "msvcrt", std),
    )


def _in_a_test_worker(*, stale_number_reused: bool) -> _Windows:
    windows = _through_a_venv()
    ucrt = windows.ucrt
    nul = ucrt.open_osfhandle(windows.process.open(_Sink()))
    ucrt.dup2(nul, STDOUT_FD)
    ucrt.dup2(nul, STDERR_FD)
    ucrt.close(nul)
    if stale_number_reused:
        stale = windows.msvcrt.fds[STDERR_FD]
        windows.ucrt.open_osfhandle(windows.process.open_at(stale, _Sink()))
    windows.forget_history()
    return windows


class _AsPythonsRuntime:
    def __init__(self, ucrt: _CRuntimeModel) -> None:
        self._ucrt = ucrt

    def dup(self, fd: int) -> int:
        res = self._ucrt.dup(fd)
        if res == -1:
            raise OSError(res, "refused")
        return res

    def dup2(self, fd: int, fd2: int) -> None:
        if self._ucrt.dup2(fd, fd2) == -1:
            raise OSError(-1, "refused")

    def close(self, fd: int) -> None:
        self._ucrt.close(fd)

    def open_file(self, file: IO[bytes]) -> int:
        return self._ucrt.open_osfhandle(self._ucrt.process.open(_CaptureFile(file)))


class _AsMgclientsRuntime(_AsPythonsRuntime):
    def __init__(self, msvcrt: _MsvcrtModel) -> None:
        super().__init__(msvcrt)
        self._msvcrt = msvcrt
        self.name = cs.MGCLIENT_WINDOWS_C_RUNTIME

    def dup2(self, fd: int, fd2: int) -> None:
        self._msvcrt.fflush(None)
        super().dup2(fd, fd2)


type _Printer = Callable[[_MsvcrtModel], Callable[..., NoReturn]]


def _closed_by_server(msvcrt: _MsvcrtModel) -> Callable[..., NoReturn]:
    def connect(**_: object) -> NoReturn:
        msvcrt.fprintf_stderr(CLOSED_BY_SERVER)
        raise health.mgclient.OperationalError("failed to receive handshake response")

    return connect


def _reset_by_server(msvcrt: _MsvcrtModel) -> Callable[..., NoReturn]:
    def connect(**_: object) -> NoReturn:
        msvcrt.perror(RECV_FAILED)
        raise health.mgclient.OperationalError("failed to receive handshake response")

    return connect


@dataclass
class _ChildRun:
    printer: _Printer
    children: list[_Windows] = field(default_factory=list)

    def __call__(
        self, args: list[str], *, input: str, **_: object
    ) -> subprocess.CompletedProcess[str]:
        pipe = _Sink()
        child = _through_a_venv(stderr=pipe)
        self.children.append(child)
        stdout = io.StringIO()
        with (
            patch.object(
                mgclient_probe.mgclient, "connect", self.printer(child.msvcrt)
            ),
            patch.object(
                mgclient_probe.ctypes, "CDLL", side_effect=lambda _: child.msvcrt
            ),
            patch.object(sys, "stdin", io.StringIO(input)),
            patch.object(sys, "stdout", stdout),
        ):
            code = mgclient_probe.main()
        return subprocess.CompletedProcess(args, code, stdout.getvalue(), pipe.text())


@dataclass
class _RecordedRun:
    result: subprocess.CompletedProcess[str] | subprocess.TimeoutExpired
    calls: list[tuple[list[str], dict[str, object]]] = field(default_factory=list)

    def __call__(
        self, args: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append((args, kwargs))
        if isinstance(self.result, subprocess.TimeoutExpired):
            raise self.result
        return self.result


@dataclass
class _HungChild:
    printed: str | bytes | None = None

    def __call__(
        self, args: list[str], **kwargs: float | str | bool
    ) -> subprocess.CompletedProcess[str]:
        assert args == health._mgclient_probe_command()
        raise subprocess.TimeoutExpired(
            args, float(kwargs["timeout"]), stderr=self.printed
        )


def _request(
    *,
    credentials: list[str] | None = None,
    query: str | None = cs.BOLT_PROBE_QUERY,
    c_runtime: str = cs.MGCLIENT_WINDOWS_C_RUNTIME,
) -> MgclientProbeRequest:
    return MgclientProbeRequest(
        host=LOOPBACK,
        port=7687,
        credentials=credentials,
        query=query,
        c_runtime=c_runtime,
    )


def _child_reporting(
    report: MgclientProbeReport, stderr: str = "", code: int = 0
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], code, json.dumps(report), stderr)


def _host_c_runtime() -> str:
    if (runtime := health._mgclient_own_c_runtime()) is not None:
        return runtime.name
    return str(ctypes.util.find_library("c"))


def _closed_port() -> int:
    with socket.create_server((LOOPBACK, 0)) as listener:
        return listener.getsockname()[1]


_REFUSING_MEMGRAPH = r"""
import socket, struct, sys, time
def text(v):
    d = v.encode()
    return (bytes([0x80 | len(d)]) if len(d) < 16 else bytes([0xD0, len(d)])) + d
def read(conn, size):
    data = b""
    while len(data) < size:
        chunk = conn.recv(size - len(data))
        if not chunk:
            raise EOFError
        data += chunk
    return data
FAILURE = bytes([0xB1, 0x7F, 0xA2]) + text("code") + text("Memgraph.ClientError.Security.Unauthenticated") + text("message") + text("Authentication failure")
listener = socket.create_server(("127.0.0.1", 0))
print(listener.getsockname()[1], flush=True)
while True:
    conn, _ = listener.accept()
    try:
        read(conn, 20)
        conn.sendall(bytes([0, 0, 1, 4]))
        while size := struct.unpack(">H", read(conn, 2))[0]:
            read(conn, size)
        time.sleep(float(sys.argv[1]))
        conn.sendall(struct.pack(">H", len(FAILURE)) + FAILURE + b"\x00\x00")
        conn.recv(1024)
    except (EOFError, OSError):
        pass
    conn.close()
"""


@contextlib.contextmanager
def _refusing_memgraph(answer_after_s: float) -> Iterator[int]:
    proc = subprocess.Popen(
        [sys.executable, "-c", _REFUSING_MEMGRAPH, str(answer_after_s)],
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
    gc.collect()
    records: list[tuple[str, str]] = []
    sink_id = logger.add(
        lambda m: records.append((m.record["level"].name, m.record["message"])),
        level="DEBUG",
    )
    try:
        yield records
    finally:
        logger.remove(sink_id)


@pytest.fixture
def probes_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = health._CRuntimeLibrary(cs.MGCLIENT_WINDOWS_C_RUNTIME)
    monkeypatch.setattr(health, "_mgclient_own_c_runtime", lambda: runtime)


@pytest.fixture
def guarded_stack(tmp_path: Path) -> Iterator[StackManager]:
    mgr = StackManager(
        home=tmp_path / "cgr-home",
        package_compose=Path(os.devnull),
        memgraph_host=LOOPBACK,
        memgraph_port=7687,
    )
    mgr.memgraph_credentials = LOGIN
    with patch.object(
        StackManager, "qdrant_api_key", new_callable=PropertyMock, return_value=None
    ):
        yield mgr


def _noise(records: list[tuple[str, str]]) -> list[str]:
    return [level for level, text in records if MGCLIENT_NOISE in text]


def test_windows_two_crt_starts_log_once_and_never_touch_parent_fds(
    debug_records: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    starts = [
        _through_a_venv,
        lambda: _in_a_test_worker(stale_number_reused=False),
        lambda: _in_a_test_worker(stale_number_reused=True),
        _on_a_console,
    ]
    for start in starts:
        for printer in (_closed_by_server, _reset_by_server):
            debug_records.clear()
            windows = start()
            monkeypatch.setattr(
                health, "_PYTHON_C_RUNTIME", _AsPythonsRuntime(windows.ucrt)
            )
            monkeypatch.setattr(
                health,
                "_mgclient_own_c_runtime",
                lambda w=windows: _AsMgclientsRuntime(w.msvcrt),
            )
            monkeypatch.setattr(health.mgclient, "connect", printer(windows.msvcrt))
            monkeypatch.setattr(subprocess, "run", _ChildRun(printer))
            assert (
                health.memgraph_anonymous_access(LOOPBACK, 7687)
                is cs.AnonymousAccess.NO_ANSWER
            )
            assert _noise(debug_records) == ["DEBUG"]
            assert windows.process.closed_while_named == []
            assert windows.ucrt.calls == []
            assert windows.msvcrt.calls == []

    # Terminal still receives writes from both runtimes after a probe.
    for start in (_through_a_venv, _on_a_console):
        windows = start()
        monkeypatch.setattr(
            health, "_PYTHON_C_RUNTIME", _AsPythonsRuntime(windows.ucrt)
        )
        monkeypatch.setattr(
            health,
            "_mgclient_own_c_runtime",
            lambda w=windows: _AsMgclientsRuntime(w.msvcrt),
        )
        monkeypatch.setattr(
            health.mgclient, "connect", _closed_by_server(windows.msvcrt)
        )
        monkeypatch.setattr(subprocess, "run", _ChildRun(_closed_by_server))
        health.memgraph_anonymous_access(LOOPBACK, 7687)
        windows.msvcrt.perror("later")
        windows.ucrt.write(STDERR_FD, b"python\n")
        assert windows.terminal.text() == "later: No error\npython\n"


def test_probe_child_session_flushing_and_error_reporting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for printer in (_closed_by_server, _reset_by_server):
        child_run = _ChildRun(printer)
        res = child_run(["probe"], input=json.dumps(_request()))
        assert MGCLIENT_NOISE in res.stderr
        assert json.loads(res.stdout) == MgclientProbeReport(
            succeeded=False, connect_error="failed to receive handshake response"
        )
        assert child_run.children[0].msvcrt.calls == ["fflush"]

    # Flushes even when session raises an unexpected error.
    pipe = _Sink()
    child = _through_a_venv(stderr=pipe)

    def _boom(**_: object) -> NoReturn:
        child.msvcrt.fprintf_stderr(CLOSED_BY_SERVER)
        raise RuntimeError("bug")

    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(_request())))
    monkeypatch.setattr(mgclient_probe.mgclient, "connect", _boom)
    monkeypatch.setattr(mgclient_probe.ctypes, "CDLL", lambda _: child.msvcrt)
    with pytest.raises(RuntimeError, match="bug"):
        mgclient_probe.main()
    assert pipe.text() == CLOSED_BY_SERVER

    # `mgclient_probe.run`: credentials/query/failure mapping.
    for creds, expected_kw in [
        (None, {"host": LOOPBACK, "port": 7687}),
        (
            list(LOGIN),
            {"host": LOOPBACK, "port": 7687, "username": "cgr", "password": "s3cret"},
        ),
    ]:
        with patch.object(mgclient_probe.mgclient, "connect") as connect:
            assert mgclient_probe.run(
                _request(credentials=creds)
            ) == MgclientProbeReport(succeeded=True, connect_error=None)
        connect.assert_called_once_with(**expected_kw)
        connect.return_value.cursor.return_value.execute.assert_called_once_with(
            cs.BOLT_PROBE_QUERY
        )
        connect.return_value.close.assert_called_once_with()

    with patch.object(mgclient_probe.mgclient, "connect") as connect:
        assert mgclient_probe.run(
            _request(credentials=list(LOGIN), query=None)
        ) == MgclientProbeReport(succeeded=True, connect_error=None)
        connect.return_value.cursor.assert_not_called()
        connect.return_value.close.assert_called_once_with()

    for failure, expected_err in [
        (
            health.mgclient.OperationalError("Authentication failure"),
            "Authentication failure",
        ),
        (OSError("unreachable"), None),
    ]:
        with patch.object(mgclient_probe.mgclient, "connect", side_effect=failure):
            assert mgclient_probe.run(_request()) == MgclientProbeReport(
                succeeded=False, connect_error=expected_err
            )

    with patch.object(mgclient_probe.mgclient, "connect") as connect:
        connect.return_value.cursor.return_value.execute.side_effect = (
            health.mgclient.DatabaseError("Authentication failure")
        )
        assert mgclient_probe.run(_request()) == MgclientProbeReport(
            succeeded=False, connect_error=None
        )
        connect.return_value.close.assert_called_once_with()


@pytest.mark.usefixtures("probes_on_windows")
def test_parent_child_protocol_reports_and_commands(
    debug_records: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Credentials travel on stdin, never argv.
    ok_report = MgclientProbeReport(succeeded=True, connect_error=None)
    run = _RecordedRun(_child_reporting(ok_report))
    with patch.object(subprocess, "run", run):
        assert health._bolt_reachable(LOOPBACK, 7687, LOGIN)
    [(args, kwargs)] = run.calls
    assert not any(secret in arg for arg in args for secret in LOGIN)
    assert json.loads(str(kwargs["input"])) == _request(credentials=list(LOGIN))
    assert kwargs["encoding"] == root_cs.ENCODING_UTF8

    for probe_fn, creds, query in [
        (
            lambda: health.memgraph_anonymous_access(LOOPBACK, 7687),
            None,
            cs.BOLT_PROBE_QUERY,
        ),
        (
            lambda: health.memgraph_rejects_credentials(LOOPBACK, 7687, LOGIN),
            list(LOGIN),
            None,
        ),
    ]:
        rec = _RecordedRun(_child_reporting(ok_report))
        with patch.object(subprocess, "run", rec):
            probe_fn()
        assert json.loads(str(rec.calls[0][1]["input"])) == _request(
            credentials=creds, query=query
        )

    # Child report translation matches in-process semantics across all outcomes.
    for report, reachable, access, rejected in [
        (ok_report, True, cs.AnonymousAccess.ALLOWED, False),
        (
            MgclientProbeReport(
                succeeded=False, connect_error="Authentication failure"
            ),
            False,
            cs.AnonymousAccess.REFUSED,
            True,
        ),
        (
            MgclientProbeReport(
                succeeded=False,
                connect_error="couldn't connect to host: Connection refused",
            ),
            False,
            cs.AnonymousAccess.NO_ANSWER,
            False,
        ),
        (
            MgclientProbeReport(succeeded=False, connect_error=None),
            False,
            cs.AnonymousAccess.NO_ANSWER,
            False,
        ),
    ]:
        with patch.object(subprocess, "run", _RecordedRun(_child_reporting(report))):
            assert health._bolt_reachable(LOOPBACK, 7687, LOGIN) is reachable
            assert health.memgraph_anonymous_access(LOOPBACK, 7687) is access
            assert (
                health.memgraph_rejects_credentials(LOOPBACK, 7687, LOGIN) is rejected
            )

    # Crashed child raises ChildProcessError; timed-out reachability probe logs debug & retries.
    crashed = subprocess.CompletedProcess([], 1, "", "Traceback: ImportError\n")
    with (
        patch.object(subprocess, "run", _RecordedRun(crashed)),
        pytest.raises(ChildProcessError, match="exit code 1: Traceback: ImportError"),
    ):
        health.memgraph_anonymous_access(LOOPBACK, 7687)

    hung = subprocess.TimeoutExpired([], cs.MGCLIENT_PROBE_TIMEOUT_S)
    rec = _RecordedRun(hung)
    with patch.object(subprocess, "run", rec):
        assert not health._bolt_reachable(LOOPBACK, 7687, LOGIN)
    assert rec.calls[0][1]["timeout"] == cs.MGCLIENT_PROBE_TIMEOUT_S
    assert debug_records == [
        (
            "DEBUG",
            cs.MSG_MEMGRAPH_PROBE_TIMED_OUT.format(timeout=cs.MGCLIENT_PROBE_TIMEOUT_S),
        )
    ]

    # Module vs frozen command.
    monkeypatch.delattr(sys, cs.FROZEN_APP_ATTR, raising=False)
    assert health._mgclient_probe_command() == [
        sys.executable,
        "-P",
        "-m",
        "codebase_rag.mgclient_probe",
    ]
    monkeypatch.setattr(sys, cs.FROZEN_APP_ATTR, True, raising=False)
    assert health._mgclient_probe_command() == [
        sys.executable,
        root_cs.MGCLIENT_PROBE_CHILD_ARG,
    ]


@pytest.mark.usefixtures("probes_on_windows")
def test_unanswered_or_hung_child_blocks_auth_check_and_reaps_process(
    guarded_stack: StackManager,
    debug_records: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Timed-out anonymous probes raise; login check returns False; partial stderr (bytes or str) reaches debug log.
    for printed in (
        b"mg_raw_transport_recv: partial\n",
        "mg_raw_transport_recv: partial\n",
    ):
        debug_records.clear()
        with patch.object(subprocess, "run", _HungChild(printed=printed)):
            assert not health._bolt_reachable(LOOPBACK, 7687, LOGIN)
            assert _noise(debug_records) == ["DEBUG"]
            assert not health.memgraph_rejects_credentials(LOOPBACK, 7687, LOGIN)
            with pytest.raises(ChildProcessError, match="no answer within"):
                health.memgraph_anonymous_access(LOOPBACK, 7687)
            with pytest.raises(ChildProcessError, match="no answer within"):
                health.memgraph_accepts_anonymous(LOOPBACK, 7687)

    # Both hung and crashed child refuse running stack and stop Memgraph started by wait_healthy.
    for runner in (
        _HungChild(),
        _RecordedRun(subprocess.CompletedProcess([], 1, "", "ImportError\n")),
    ):
        with patch.object(subprocess, "run", runner):
            warnings: list[str] = []
            sink = logger.add(warnings.append, level="WARNING")
            try:
                with pytest.raises(StackError, match="still accept") as exc:
                    guarded_stack.raise_if_auth_not_enforced()
            finally:
                logger.remove(sink)
            assert cs.SERVICE_MEMGRAPH in str(exc.value)
            assert any("Could not check whether Memgraph" in w for w in warnings)

            with (
                patch.object(manager_module, "wait_for_memgraph", return_value=True),
                patch.object(manager_module, "wait_for_qdrant", return_value=True),
                patch.object(guarded_stack, "stop") as stop,
                pytest.raises(StackError, match="still accept"),
            ):
                guarded_stack.wait_healthy(0)
            stop.assert_called_once_with(cs.SERVICE_MEMGRAPH)

            with (
                patch.object(manager_module, "wait_for_memgraph", return_value=True),
                patch.object(manager_module, "wait_for_qdrant", return_value=False),
                patch.object(guarded_stack, "stop") as stop,
                pytest.raises(StackError, match="did not become healthy"),
            ):
                guarded_stack.wait_healthy(0)
            stop.assert_called_once_with(cs.SERVICE_MEMGRAPH)

    # Crashed probe child during wait_healthy stops what it started.
    with (
        patch.object(
            subprocess,
            "run",
            _RecordedRun(subprocess.CompletedProcess([], 1, "", "ImportError\n")),
        ),
        patch.object(guarded_stack, "stop") as stop,
        pytest.raises(ChildProcessError, match="ImportError"),
    ):
        guarded_stack.wait_healthy(0.1)
    stop.assert_called_once_with(cs.SERVICE_MEMGRAPH)

    # Reachability wait retries after a timeout.
    answers: list[subprocess.CompletedProcess[str] | subprocess.TimeoutExpired] = [
        subprocess.TimeoutExpired([], cs.MGCLIENT_PROBE_TIMEOUT_S),
        _child_reporting(MgclientProbeReport(succeeded=True, connect_error=None)),
    ]

    def _retry(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        ans = answers.pop(0)
        if isinstance(ans, subprocess.TimeoutExpired):
            raise ans
        return ans

    with patch.object(subprocess, "run", _retry):
        assert health.wait_for_memgraph(LOOPBACK, 7687, timeout=30, interval=0)
    assert answers == []

    # Real hanging child process is killed, reaped, and its stderr reaches debug log.
    # Wait for the child to flush stderr before subprocess.run starts its 1.0s
    # timeout clock so slow Python startup under CI load cannot kill it first.
    debug_records.clear()
    ready = tmp_path / "probe_ready"
    hangs = (
        "import pathlib, sys, time\n"
        "sys.stderr.write('mg_raw_transport_recv: partial\\n')\n"
        "sys.stderr.flush()\n"
        f"pathlib.Path({str(ready)!r}).write_text('1', encoding='utf-8')\n"
        "time.sleep(60)"
    )
    monkeypatch.setattr(
        health, "_mgclient_probe_command", lambda: [sys.executable, "-c", hangs]
    )
    monkeypatch.setattr(cs, "MGCLIENT_PROBE_TIMEOUT_S", 1.0)
    started: list[subprocess.Popen[str]] = []
    real_popen = subprocess.Popen

    def _track_popen(*args: list[str], **kwargs: object) -> subprocess.Popen[str]:
        proc = real_popen(*args, **kwargs)
        started.append(proc)
        deadline = time.monotonic() + 30.0
        while (
            not ready.exists() and proc.poll() is None and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        return proc

    monkeypatch.setattr(subprocess, "Popen", _track_popen)
    assert not health._bolt_reachable(LOOPBACK, 7687, LOGIN)
    assert ready.exists()
    assert len(started) == 1
    assert started[0].returncode not in (None, 0)
    assert _noise(debug_records) == ["DEBUG"]


def test_real_probe_child_frozen_entrypoint_and_refusing_memgraph(
    guarded_stack: StackManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Frozen main.py entry point answers probe arg against closed port.
    host_rt = _host_c_runtime()
    closed = _closed_port()
    req = _request(c_runtime=host_rt) | {"port": closed}
    child = subprocess.run(
        [sys.executable, str(REPO_ROOT / "main.py"), root_cs.MGCLIENT_PROBE_CHILD_ARG],
        input=json.dumps(req),
        capture_output=True,
        encoding=root_cs.ENCODING_UTF8,
        timeout=cs.MGCLIENT_PROBE_TIMEOUT_S,
        check=False,
        cwd=REPO_ROOT,
    )
    assert child.returncode == 0, child.stderr
    report = json.loads(child.stdout)
    assert report["succeeded"] is False
    assert "couldn't connect to host" in report["connect_error"]

    # Refused login is told apart from no-answer both in-process and in a real child.
    child_rt = health._CRuntimeLibrary(host_rt)
    with _refusing_memgraph(answer_after_s=0) as port:
        for runtime in (None, child_rt):
            monkeypatch.setattr(health, "_mgclient_own_c_runtime", lambda r=runtime: r)
            assert (
                health.memgraph_anonymous_access(LOOPBACK, port)
                is cs.AnonymousAccess.REFUSED
            )
            assert health.memgraph_rejects_credentials(LOOPBACK, port, LOGIN)
            assert not health._bolt_reachable(LOOPBACK, port, LOGIN)

    # Slow refusal and closed port in a real child with StackManager guard.
    monkeypatch.setattr(health, "_mgclient_own_c_runtime", lambda: child_rt)
    monkeypatch.setattr(cs, "MGCLIENT_PROBE_TIMEOUT_S", 20.0)
    with _refusing_memgraph(answer_after_s=0.3) as slow_port:
        assert (
            health.memgraph_anonymous_access(LOOPBACK, slow_port)
            is cs.AnonymousAccess.REFUSED
        )
        guarded_stack.memgraph_port = slow_port
        with patch.object(guarded_stack, "stop") as stop:
            guarded_stack.raise_if_auth_not_enforced()
        stop.assert_not_called()

    guarded_stack.memgraph_port = closed
    assert (
        health.memgraph_anonymous_access(LOOPBACK, closed)
        is cs.AnonymousAccess.NO_ANSWER
    )
    guarded_stack.raise_if_auth_not_enforced()
