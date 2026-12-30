"""What whole JavaScript and TypeScript files write of their calls
(`js_ts_engine.js_ts_file_edges`), asked for as a run asks (docs/reports/
PHASE4_JSTS.md, step 7).

What the rows say is held by the recorded answers (`js_ts_recorded.py`). These
tests hold that they are the same on one thread, two and every core, that a
file is read from the bytes the run holds of it, else from the disk, and that
one that can not be read writes nothing.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from codebase_rag import engine_frame
from codebase_rag import exceptions as ex
from codebase_rag.engine_frame import JsTsLinkedHandle
from codebase_rag.tests.js_ts_calls_harness import (
    PROJECT,
    Folded,
    JsTsRunEdges,
    linked_of,
    run_edges,
    written_repo,
)
from codebase_rag.tests.js_ts_files_corners import generated_files

_SEED = 7
_GENERATED = 40


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Folded:
    root = tmp_path_factory.mktemp("read")
    return Folded(written_repo(root / "repo", generated_files(_SEED, _GENERATED)), root)


def _modules(folded: Folded) -> list[str]:
    return [file.module_qn for file in folded.parts.files]


class TestTheEngineIsAsked:
    def test_on_one_thread_two_and_every_core(self, generated: Folded) -> None:
        def on(threads: int) -> JsTsRunEdges:
            linked = linked_of(generated.again(threads))
            made = engine_frame.new_engine(threads)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(engine_frame, "engine", lambda: made)
                return run_edges(linked, _modules(generated))

        one = on(1)

        assert sum(len(edges.rows) for edges in one.files.values()) > 500
        assert one.followed
        for many in (on(0), on(2)):
            assert (many.files, many.followed) == (one.files, one.followed)

    def test_a_file_it_cannot_read_writes_nothing(self, tmp_path: Path) -> None:
        source = "function go() {}\ngo();\n"
        files = {"a.js": source, "b.js": source, "c.py": "def f(): f()\n"}
        folded = Folded(written_repo(tmp_path / "repo", files), tmp_path)
        disk = linked_of(folded.again())
        (folded.repo / "a.js").unlink()
        asked = [f"{PROJECT}.{name}" for name in ("a", "b", "c", "gone")]

        def rows(linked: JsTsLinkedHandle) -> list[int]:
            found = run_edges(linked, asked).files
            return [len(found[module_qn].rows) for module_qn in asked]

        assert rows(disk) == [0, 1, 0, 0]
        # One whose bytes the run holds is read from them.
        assert rows(linked_of(folded.parts)) == [1, 1, 0, 0]

    def test_an_extension_without_it_is_named(
        self, generated: Folded, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", object)

        with pytest.raises(RuntimeError, match=re.escape(ex.JS_TS_ENGINE_MISSING)):
            run_edges(linked_of(generated.parts), [])
