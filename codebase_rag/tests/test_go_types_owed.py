# The record of the Go modules owed a type check (go_types_owed.py): what a
# run reads of it, whatever the file holds, and how it is written. The
# graph-level behaviour it carries is in test_go_frontend_degradation_visible.py.
from __future__ import annotations

import errno
import json
import os
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import go_types_owed
from codebase_rag import logs as ls
from codebase_rag.go_types_owed import GoTypesOwed, GoTypesOwedState
from codebase_rag.graph_updater import _go_manifest_removed
from codebase_rag.tests.test_engine_merge import _warnings

_OWED = GoTypesOwed(frozenset({".", "sub"}), frozenset({"tools"}))


def _record(tmp_path: Path) -> Path:
    return tmp_path / "state" / cs.GO_TYPES_OWED_STATE


def _read(path: Path) -> tuple[GoTypesOwedState, list[str]]:
    read: list[GoTypesOwedState] = []
    warned = _warnings(lambda: read.append(GoTypesOwedState.read(path)))
    return read[0], warned


def _unreadable_warned(warned: list[str]) -> bool:
    opening = ls.GO_TYPES_OWED_UNREADABLE.split("{", 1)[0]
    return any(opening in line for line in warned)


class TestTheDebt:
    def test_a_module_owed_both_is_owed_the_retry(self) -> None:
        owed = GoTypesOwed(unchecked=frozenset({".", "sub"})).owing({"."}, {"tools"})

        assert owed == GoTypesOwed(frozenset({"."}), frozenset({"sub", "tools"}))
        assert owed.modules == {".", "sub", "tools"}

    def test_a_checked_module_is_paid_whichever_it_owed(self) -> None:
        assert _OWED.paid({"sub", "tools"}) == GoTypesOwed(frozenset({"."}))
        assert not _OWED.paid(_OWED.modules).modules


class TestReading:
    def test_a_missing_record_owes_nothing_and_is_not_warned_of(
        self, tmp_path: Path
    ) -> None:
        state, warned = _read(_record(tmp_path))

        assert state == GoTypesOwedState()
        assert warned == []

    def test_a_written_record_reads_back(self, tmp_path: Path) -> None:
        path = _record(tmp_path)
        GoTypesOwedState().write(path, _OWED)

        state, warned = _read(path)

        assert state == GoTypesOwedState(_OWED)
        assert warned == []
        assert json.loads(path.read_text(encoding=cs.ENCODING_UTF8)) == {
            cs.GoTypesOwedKey.VERSION: cs.GO_TYPES_OWED_VERSION,
            cs.GoTypesOwedKey.RETRY: [".", "sub"],
            cs.GoTypesOwedKey.UNCHECKED: ["tools"],
        }

    @pytest.mark.parametrize(
        "content",
        [
            pytest.param(b"{not json", id="not-json"),
            pytest.param(b"\xff\xfe", id="not-utf8"),
            pytest.param(b"[1, 2]", id="not-an-object"),
            pytest.param(b'{"retry": ["."], "unchecked": []}', id="no-version"),
            pytest.param(
                b'{"version": 2, "retry": ["."], "unchecked": []}', id="newer-version"
            ),
            pytest.param(
                b'{"version": 1, "retry": ".", "unchecked": []}', id="a-string"
            ),
            pytest.param(
                b'{"version": 1, "retry": [1], "unchecked": []}', id="a-number"
            ),
            pytest.param(b'{"version": 1, "retry": []}', id="a-list-missing"),
            pytest.param(
                b'{"retry": ' + b"[" * 100_000 + b"]" * 100_000 + b"}", id="deep"
            ),
        ],
    )
    def test_an_unusable_record_owes_nothing_and_is_warned_of(
        self, tmp_path: Path, content: bytes
    ) -> None:
        """Read as owing nothing, and stale, so the next write replaces it
        even when it owes nothing too."""
        path = _record(tmp_path)
        path.parent.mkdir(parents=True)
        path.write_bytes(content)

        state, warned = _read(path)

        assert state == GoTypesOwedState(stale=True)
        assert _unreadable_warned(warned), warned
        state.write(path, GoTypesOwed())
        assert not path.exists()

    def test_a_record_that_cannot_be_opened_is_warned_of(self, tmp_path: Path) -> None:
        path = _record(tmp_path)
        path.mkdir(parents=True)

        state, warned = _read(path)

        assert state == GoTypesOwedState(stale=True)
        assert _unreadable_warned(warned), warned


class TestWriting:
    def test_a_record_that_owes_nothing_is_removed(self, tmp_path: Path) -> None:
        path = _record(tmp_path)
        state = GoTypesOwedState()
        state.write(path, _OWED)

        state.write(path, GoTypesOwed())

        assert not path.exists()
        assert state == GoTypesOwedState()

    def test_a_record_that_says_so_already_is_left_alone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _record(tmp_path)
        state = GoTypesOwedState()
        state.write(path, _OWED)
        saved: list[GoTypesOwed] = []

        def save(_path: Path, owed: GoTypesOwed) -> bool:
            saved.append(owed)
            return True

        monkeypatch.setattr(go_types_owed, "_save", save)

        state.write(path, GoTypesOwed(frozenset({"sub", "."}), frozenset({"tools"})))

        assert saved == []

    def test_a_write_leaves_only_the_record(self, tmp_path: Path) -> None:
        path = _record(tmp_path)
        GoTypesOwedState().write(path, _OWED)
        GoTypesOwedState(_OWED).write(path, _OWED.paid({"tools"}))

        assert sorted(child.name for child in path.parent.iterdir()) == [path.name]

    def test_a_write_that_fails_is_warned_of_and_tried_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The previous record stays whole, with no temporary left beside
        it, and the debt is held for the next write, which tries again."""
        path = _record(tmp_path)
        GoTypesOwedState().write(path, _OWED)
        before = path.read_bytes()
        real_replace = os.replace

        def refused(src: str | Path, dst: str | Path) -> None:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(dst))

        monkeypatch.setattr(os, "replace", refused)
        state = GoTypesOwedState(_OWED)
        owed = _OWED.paid({"."})

        warned = _warnings(lambda: state.write(path, owed))

        opening = ls.GO_TYPES_OWED_SAVE_FAILED.split("{", 1)[0]
        assert any(opening in line for line in warned), warned
        assert path.read_bytes() == before
        assert sorted(child.name for child in path.parent.iterdir()) == [path.name]
        assert state == GoTypesOwedState(owed, stale=True)
        monkeypatch.setattr(os, "replace", real_replace)
        state.write(path, owed)
        assert _read(path)[0] == GoTypesOwedState(owed)


class TestAModulesManifest:
    @pytest.mark.parametrize("target", ["absent.mod", cs.DEP_FILE_GOMOD])
    def test_a_link_to_nothing_or_to_itself_is_removed(
        self, tmp_path: Path, target: str
    ) -> None:
        """No run checks such a module, so its debt must not stay."""
        manifest = tmp_path / "sub" / cs.DEP_FILE_GOMOD
        manifest.parent.mkdir()
        try:
            manifest.symlink_to(target)
        except OSError:
            pytest.skip("symlinks unavailable on this platform")

        assert _go_manifest_removed(tmp_path, "sub")

    def test_a_manifest_that_is_there_is_not_removed(self, tmp_path: Path) -> None:
        (tmp_path / cs.DEP_FILE_GOMOD).write_text("module demo\n", encoding="utf-8")

        assert not _go_manifest_removed(tmp_path, ".")
