"""Whether a recorded pid's process has provably exited (follow-up to #2441).

A sync refused right after its holder was killed retries the lock while the
holder the lock file names has exited, so the probe must tell an exited
process from a running one on every platform, and must never signal the
process it asks about: on Windows `os.kill` terminates it.
"""

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.sync_guard import StrandedRun, run_owner, stranded_runs
from codebase_rag.types_defs import ResultRow
from codebase_rag.utils import process_owner
from codebase_rag.utils.process_owner import (
    pid_has_exited,
    process_host,
    process_table_identified,
)


def _gone_pid() -> int:
    """The pid of a process that has exited and been reaped."""
    child = subprocess.Popen([sys.executable, "-c", ""])
    child.wait(timeout=60)
    return child.pid


@pytest.fixture
def running_pid() -> Iterator[int]:
    """The pid of a child process that runs until the test is done."""
    child = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"],
        stdin=subprocess.PIPE,
    )
    assert child.stdin is not None
    try:
        yield child.pid
    finally:
        child.stdin.close()
        child.wait(timeout=60)


def test_a_reaped_child_has_exited() -> None:
    assert pid_has_exited(_gone_pid())


def test_this_process_has_not_exited() -> None:
    # Negative.
    assert not pid_has_exited(os.getpid())


def test_a_running_child_has_not_exited(running_pid: int) -> None:
    # Negative.
    assert not pid_has_exited(running_pid)


@pytest.mark.parametrize(
    "pid",
    [0, -1, 2**40],
    ids=["zero", "negative", "past-the-pid-range"],
)
def test_a_pid_naming_no_single_process_has_not_exited(pid: int) -> None:
    # Negative: 0 and below name process groups on POSIX (and 0 Windows'
    # idle process), and a pid past the platform's range cannot be probed,
    # so none of them proves anything gone.
    assert not pid_has_exited(pid)


@pytest.mark.skipif(
    sys.platform != cs.PLATFORM_WINDOWS,
    reason="only Windows' os.kill terminates the process instead of probing it",
)
def test_windows_never_signals_the_process_it_asks_about(running_pid: int) -> None:
    with patch(
        "codebase_rag.utils.process_owner.os.kill",
        side_effect=AssertionError("os.kill terminates the process on Windows"),
    ):
        assert not pid_has_exited(running_pid)
        assert not pid_has_exited(os.getpid())
        assert pid_has_exited(_gone_pid())


# Review of PR #3496: a full sync retires another run's marker once that
# run's pid has exited here, which says something only when the host's name
# cannot also be another machine's or another pid namespace's.


@pytest.fixture
def fresh_identity() -> Iterator[None]:
    process_host.cache_clear()
    process_table_identified.cache_clear()
    yield
    process_host.cache_clear()
    process_table_identified.cache_clear()


@pytest.fixture
def no_boot_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """A host that is not macOS, or one whose boot session cannot be read."""
    monkeypatch.setattr(process_owner, "_macos_boot_session", lambda: "")


@pytest.mark.usefixtures("fresh_identity", "no_boot_session")
@pytest.mark.parametrize("missing", ["boot-id", "pid-namespace"])
def test_a_host_name_without_both_parts_identifies_no_process_table(
    missing: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Negative: the hostname alone, or a container hiding its pid namespace.
    boot_id = tmp_path / "boot_id"
    boot_id.write_text("6b1c2f0e\n", encoding="utf-8")
    absent = str(tmp_path / "absent")
    monkeypatch.setattr(
        cs, "PROCESS_BOOT_ID_PATH", absent if missing == "boot-id" else str(boot_id)
    )
    if missing == "pid-namespace":
        monkeypatch.setattr(cs, "PROCESS_PID_NAMESPACE_PATH", absent)

    assert not process_table_identified()


@pytest.mark.usefixtures("fresh_identity", "no_boot_session")
@pytest.mark.skipif(
    sys.platform == cs.PLATFORM_WINDOWS,
    reason="creating a symbolic link takes a privilege on Windows",
)
def test_a_boot_id_and_a_pid_namespace_identify_the_process_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Controlled paths, as Linux lays them out: a container that hides the
    # real ones is not identified, and must not fail this test.
    boot_id = tmp_path / "boot_id"
    boot_id.write_text("6b1c2f0e\n", encoding="utf-8")
    namespace = tmp_path / "pid"
    namespace.symlink_to("pid:[4026531836]")
    monkeypatch.setattr(cs, "PROCESS_BOOT_ID_PATH", str(boot_id))
    monkeypatch.setattr(cs, "PROCESS_PID_NAMESPACE_PATH", str(namespace))

    assert process_table_identified()


# macOS has neither Linux file, so no pid recorded there ever counted as
# exited, and an MCP index killed after its first write left its project
# refused by every query for good. Its kernel names each boot instead, and
# has no pid namespaces, so the boot alone names the process table.

on_macos = pytest.mark.skipif(
    sys.platform != cs.PLATFORM_MACOS, reason="reads the macOS kernel's boot session"
)


def _boot_session(
    monkeypatch: pytest.MonkeyPatch, session: str, machine: str = ""
) -> None:
    """Make this host a Mac in the given boot session, whatever it really is."""
    # A path under a file cannot exist, so Linux's own identity stays unread.
    absent = f"{__file__}/absent"
    monkeypatch.setattr(cs, "PROCESS_BOOT_ID_PATH", absent)
    monkeypatch.setattr(cs, "PROCESS_PID_NAMESPACE_PATH", absent)
    monkeypatch.setattr(process_owner, "_macos_boot_session", lambda: session)
    monkeypatch.setattr(process_owner, "_macos_machine", lambda: machine)
    process_host.cache_clear()
    process_table_identified.cache_clear()


def _marker(run_id: str, owner: dict[str, str | int]) -> ResultRow:
    return {cs.KEY_RUN_ID: run_id, **owner}


@on_macos
@pytest.mark.usefixtures("fresh_identity")
def test_macos_identifies_its_process_table() -> None:
    assert process_table_identified()


@on_macos
@pytest.mark.usefixtures("fresh_identity")
def test_macos_retires_a_dead_run_and_keeps_a_live_one(running_pid: int) -> None:
    host = process_host()
    gone = _gone_pid()
    store = MagicMock()
    store.fetch_all.return_value = [
        _marker("dead", {cs.KEY_OWNER_HOST: host, cs.KEY_OWNER_PID: gone}),
        _marker("live", {cs.KEY_OWNER_HOST: host, cs.KEY_OWNER_PID: running_pid}),
    ]

    assert run_owner()[cs.KEY_OWNER_HOST] == host
    assert stranded_runs(store, "proj", "own") == [StrandedRun("dead", host, gone)]


@pytest.mark.usefixtures("fresh_identity")
def test_a_marker_from_another_boot_session_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Negative: two Macs can share a hostname, and the pid is gone only here.
    _boot_session(monkeypatch, "SESSION-A")
    other = process_host()
    _boot_session(monkeypatch, "SESSION-B")
    store = MagicMock()
    store.fetch_all.return_value = [
        _marker("elsewhere", {cs.KEY_OWNER_HOST: other, cs.KEY_OWNER_PID: _gone_pid()})
    ]

    assert process_table_identified()
    assert other != process_host()
    assert stranded_runs(store, "proj", "own") == []


@pytest.mark.usefixtures("fresh_identity")
def test_a_host_without_a_boot_session_keeps_every_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Negative: the hostname alone may be another machine's.
    _boot_session(monkeypatch, "")
    store = MagicMock()
    store.fetch_all.return_value = [
        _marker(
            "dead", {cs.KEY_OWNER_HOST: process_host(), cs.KEY_OWNER_PID: _gone_pid()}
        )
    ]

    assert not process_table_identified()
    assert stranded_runs(store, "proj", "own") == []


@on_macos
def test_an_unknown_sysctl_reads_as_no_boot_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Negative: a kernel that does not name its boot must not raise.
    monkeypatch.setattr(cs, "MACOS_BOOT_SESSION_SYSCTL", "kern.no_such_name")

    assert process_owner._macos_boot_session() == ""


# A restart ends every process of the boot before it, but gives the machine a
# new boot session, so only the hardware's own id says whose boot that was.


def _stranded_from(host: str, pid: int) -> list[StrandedRun]:
    store = MagicMock()
    store.fetch_all.return_value = [
        _marker("earlier", {cs.KEY_OWNER_HOST: host, cs.KEY_OWNER_PID: pid})
    ]
    return stranded_runs(store, "proj", "own")


@pytest.mark.usefixtures("fresh_identity")
def test_a_run_from_an_earlier_boot_of_this_machine_is_stranded(
    running_pid: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its pid may since have been given to another process, so it proves nothing.
    _boot_session(monkeypatch, "BOOT-1", machine="mac-a")
    before = process_host()
    _boot_session(monkeypatch, "BOOT-2", machine="mac-a")

    for pid in (running_pid, os.getpid()):
        assert _stranded_from(before, pid) == [StrandedRun("earlier", before, pid)]


@pytest.mark.usefixtures("fresh_identity")
@pytest.mark.parametrize(
    ("theirs", "ours"),
    [("mac-a", "mac-b"), ("", "mac-a"), ("mac-a", ""), ("", "")],
    ids=["another-machine", "theirs-unknown", "ours-unknown", "both-unknown"],
)
def test_a_run_of_another_boot_is_kept_unless_the_machine_is_this_one(
    theirs: str, ours: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Negative: the run may be alive on the machine that wrote its marker.
    _boot_session(monkeypatch, "BOOT-1", machine=theirs)
    before = process_host()
    _boot_session(monkeypatch, "BOOT-2", machine=ours)

    assert _stranded_from(before, _gone_pid()) == []


@pytest.mark.usefixtures("fresh_identity")
@pytest.mark.parametrize(
    ("theirs", "ours"), [("", "BOOT-2"), ("BOOT-1", "")], ids=["theirs", "ours"]
)
def test_an_unread_boot_session_is_no_proof_of_a_restart(
    theirs: str, ours: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Negative: the two differ only because one of them could not be read.
    _boot_session(monkeypatch, theirs, machine="mac-a")
    before = process_host()
    _boot_session(monkeypatch, ours, machine="mac-a")

    assert _stranded_from(before, _gone_pid()) == []


@pytest.mark.usefixtures("fresh_identity")
def test_a_live_run_of_this_boot_is_kept_where_the_machine_is_known(
    running_pid: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Negative.
    _boot_session(monkeypatch, "BOOT-1", machine="mac-a")

    assert _stranded_from(process_host(), running_pid) == []


@pytest.mark.usefixtures("fresh_identity")
def test_renaming_the_machine_does_not_change_its_process_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # macOS takes its hostname from the network it joins.
    _boot_session(monkeypatch, "BOOT-1", machine="mac-a")
    before = process_host()
    monkeypatch.setattr(process_owner.socket, "gethostname", lambda: "renamed.local")
    process_host.cache_clear()

    assert process_host() == before
    gone = _gone_pid()
    assert _stranded_from(before, gone) == [StrandedRun("earlier", before, gone)]


@on_macos
def test_a_virtual_machine_has_no_machine_id(monkeypatch: pytest.MonkeyPatch) -> None:
    # Negative: a cloned one carries the id of the machine it was copied from.
    monkeypatch.setattr(process_owner, "_macos_is_virtual", lambda: True)

    assert process_owner._macos_machine() == ""


@on_macos
def test_the_machine_id_is_stable_and_not_the_raw_hardware_uuid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(process_owner, "_macos_is_virtual", lambda: False)
    machine = process_owner._macos_machine()

    assert machine
    assert machine == process_owner._macos_machine()
    assert "-" not in machine
    assert "|" not in machine


@pytest.mark.usefixtures("fresh_identity")
@pytest.mark.parametrize(
    "spoofed_host",
    [
        "mac-a|BOOT-1|pid:[4026531836]",
        "mac-a|BOOT-1|",
    ],
    ids=["linux-pid-namespace", "hostname-fallback"],
)
def test_cross_boot_recovery_rejects_non_hardware_mac_records(
    spoofed_host: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _boot_session(monkeypatch, "BOOT-2", machine="mac-a")

    assert _stranded_from(spoofed_host, _gone_pid()) == []


@pytest.mark.usefixtures("fresh_identity")
def test_retire_stranded_runs_matches_owner_token_for_cli_markers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from codebase_rag import cypher_queries as cq
    from codebase_rag.sync_guard import retire_stranded_runs

    _boot_session(monkeypatch, "BOOT-1", machine="mac-a")
    host = process_host()
    gone = _gone_pid()
    store = MagicMock()
    store.fetch_all.return_value = [
        {
            cs.KEY_RUN_ID: cs.CLI_SYNC_RUN_ID,
            cs.KEY_OWNER_HOST: host,
            cs.KEY_OWNER_PID: gone,
            cs.KEY_OWNER_TOKEN: "old-token",
        }
    ]
    found = stranded_runs(store, "proj", "mcp-own")
    assert found == [StrandedRun(cs.CLI_SYNC_RUN_ID, host, gone, "old-token")]

    retire_stranded_runs(store, "proj", found)
    store.execute_write.assert_called_once_with(
        cq.CYPHER_RETIRE_STRANDED_RUN_WITH_TOKEN,
        {
            cs.KEY_PROJECT_NAME: "proj",
            cs.KEY_RUN_ID: cs.CLI_SYNC_RUN_ID,
            cs.KEY_OWNER_HOST: host,
            cs.KEY_OWNER_PID: gone,
            cs.KEY_OWNER_TOKEN: "old-token",
        },
    )


@pytest.mark.usefixtures("fresh_identity")
def test_macos_stopped_sync_token_clears_earlier_boot_and_keeps_legacy_hostname(
    running_pid: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag import cli

    monkeypatch.setattr(cli.sys, "platform", cs.PLATFORM_MACOS)
    monkeypatch.setattr(process_owner.socket, "gethostname", lambda: "my-mac.local")
    _boot_session(monkeypatch, "BOOT-1", machine="mac-a")
    earlier = process_host()
    _boot_session(monkeypatch, "BOOT-2", machine="mac-a")
    current = process_host()
    gone = _gone_pid()
    monkeypatch.setattr(cli, "pid_may_be_running", lambda pid: pid == running_pid)

    # Pre-upgrade hostname-only marker lacks machine identity and is kept.
    legacy = cs.PROCESS_HOST_SEPARATOR.join(("my-mac.local", "", ""))
    assert (
        cli._stopped_sync_token(
            {
                cs.KEY_OWNER_HOST: legacy,
                cs.KEY_OWNER_PID: gone,
                cs.KEY_OWNER_TOKEN: "tok-legacy",
            }
        )
        is None
    )
    # Current-boot marker on this Mac clears when its PID exited, stays while live.
    assert (
        cli._stopped_sync_token(
            {
                cs.KEY_OWNER_HOST: current,
                cs.KEY_OWNER_PID: gone,
                cs.KEY_OWNER_TOKEN: "tok-current-gone",
            }
        )
        == "tok-current-gone"
    )
    assert (
        cli._stopped_sync_token(
            {
                cs.KEY_OWNER_HOST: current,
                cs.KEY_OWNER_PID: running_pid,
                cs.KEY_OWNER_TOKEN: "tok-current-live",
            }
        )
        is None
    )
    # Earlier-boot marker on the same physical Mac clears even if its PID was reused.
    assert (
        cli._stopped_sync_token(
            {
                cs.KEY_OWNER_HOST: earlier,
                cs.KEY_OWNER_PID: running_pid,
                cs.KEY_OWNER_TOKEN: "tok-earlier",
            }
        )
        == "tok-earlier"
    )


@pytest.mark.usefixtures("fresh_identity", "no_boot_session")
def test_stopped_sync_token_keeps_unidentified_host_markers_except_own_finished(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from codebase_rag import cli
    from codebase_rag.sync_guard import sync_owner

    monkeypatch.setattr(process_owner, "_read_text", lambda _path: "")
    monkeypatch.setattr(process_owner, "_read_link", lambda _path: "")
    monkeypatch.setattr(cli, "pid_may_be_running", lambda _pid: False)
    assert not process_table_identified()

    host = process_host()
    gone = _gone_pid()
    # Foreign PID or foreign token at our PID on an unidentified host stays kept.
    assert (
        cli._stopped_sync_token(
            {
                cs.KEY_OWNER_HOST: host,
                cs.KEY_OWNER_PID: gone,
                cs.KEY_OWNER_TOKEN: "foreign-tok",
            }
        )
        is None
    )
    assert (
        cli._stopped_sync_token(
            {
                cs.KEY_OWNER_HOST: host,
                cs.KEY_OWNER_PID: os.getpid(),
                cs.KEY_OWNER_TOKEN: "foreign-same-pid-tok",
            }
        )
        is None
    )
    # A sync minted by this process stays kept while running and clears once exited.
    with sync_owner() as own:
        assert cli._stopped_sync_token(own) is None
    assert cli._stopped_sync_token(own) == own[cs.KEY_OWNER_TOKEN]


def test_macos_sysctl_reads_value_and_handles_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes
    import hashlib

    monkeypatch.setattr(process_owner.sys, "platform", "linux")
    assert process_owner._macos_sysctl(cs.MACOS_BOOT_SESSION_SYSCTL) == b""
    assert process_owner._macos_machine() == ""

    monkeypatch.setattr(process_owner.sys, "platform", cs.PLATFORM_MACOS)

    responses: dict[bytes, tuple[int, bytes]] = {
        cs.MACOS_BOOT_SESSION_SYSCTL.encode(): (0, b"BOOT-UUID-123\x00"),
        cs.MACOS_VIRTUAL_MACHINE_SYSCTL.encode(): (0, b"\x00\x00\x00\x00"),
        b"kern.missing": (-1, b""),
    }
    host_uuid_result: list[tuple[int, bytes]] = [(0, bytes(range(1, 17)))]

    class _FakeLibc:
        def sysctlbyname(
            self,
            name: bytes,
            value: ctypes.Array[ctypes.c_char],
            size_ptr: object,
            _newp: object,
            _newlen: object,
        ) -> int:
            rc, payload = responses[name]
            if rc == 0:
                ctypes.memmove(value, payload, len(payload))
                ctypes.cast(
                    size_ptr, ctypes.POINTER(ctypes.c_size_t)
                ).contents.value = len(payload)
            return rc

        def gethostuuid(
            self,
            uuid_buf: ctypes.Array[ctypes.c_ubyte],
            wait: ctypes.Array[ctypes.c_long],
        ) -> int:
            # macOS waits for ever when it is given no time at all.
            assert 0 < wait[0] <= 5
            rc, payload = host_uuid_result[0]
            if rc == 0:
                ctypes.memmove(uuid_buf, payload, len(payload))
            return rc

    monkeypatch.setattr(process_owner.ctypes, "CDLL", lambda _name: _FakeLibc())

    assert process_owner._macos_boot_session() == "BOOT-UUID-123"
    assert process_owner._macos_sysctl("kern.missing") == b""
    assert not process_owner._macos_is_virtual()
    assert (
        process_owner._macos_machine()
        == hashlib.sha256(bytes(range(1, 17))).hexdigest()
    )

    # All-zero UUID or failing gethostuuid yields no machine identity.
    host_uuid_result[0] = (0, bytes(16))
    assert process_owner._macos_machine() == ""
    host_uuid_result[0] = (-1, bytes(range(1, 17)))
    assert process_owner._macos_machine() == ""

    # Virtual machine reports true and suppresses hardware machine id.
    responses[cs.MACOS_VIRTUAL_MACHINE_SYSCTL.encode()] = (0, b"\x01\x00\x00\x00")
    assert process_owner._macos_is_virtual()
    assert process_owner._macos_machine() == ""

    # Missing/failing libc symbols fall back cleanly without raising.
    def _broken_cdll(_name: object) -> object:
        raise OSError("libc unavailable")

    monkeypatch.setattr(process_owner.ctypes, "CDLL", _broken_cdll)
    assert process_owner._macos_sysctl(cs.MACOS_BOOT_SESSION_SYSCTL) == b""
    assert process_owner._macos_is_virtual()

    monkeypatch.setattr(process_owner, "_macos_is_virtual", lambda: False)
    assert process_owner._macos_machine() == ""
