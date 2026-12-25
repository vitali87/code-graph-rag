"""Guards that unit tests can never reach a developer's live vector store.

A developer .env typically sets QDRANT_URL to the local daemon stack; if that
leaks into the unit suite, every --clean code path purges the real collections
and concurrent xdist workers race on the live server (issue #905).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.config import settings


def test_qdrant_url_is_neutralised_for_unit_tests(tmp_path: Path) -> None:
    # URL mode bypasses QDRANT_DB_PATH entirely, so isolation must force the
    # embedded per-test store even when the environment points at a live
    # server. On a box with no .env this holds by default; the subprocess
    # guard below is what gives it teeth.
    assert settings.QDRANT_URL is None
    # Config-value checks alone would still pass if the fixture pointed the
    # embedded store at a developer path; the effective location must live
    # under pytest's own temp area.
    assert Path(settings.QDRANT_DB_PATH).is_relative_to(tmp_path.parent)


def test_isolation_fixture_neutralises_env_qdrant_url() -> None:
    # In CI the shipped QDRANT_URL default is already None, so the assertion
    # above cannot catch the isolation fixture being deleted. Re-run it in a
    # subprocess with the environment a developer .env would produce; only
    # the conftest fixture can make it pass there.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            f"{__file__}::test_qdrant_url_is_neutralised_for_unit_tests",
        ],
        env=os.environ | {"QDRANT_URL": "http://127.0.0.1:9"},
        check=False,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        cwd=Path(__file__).resolve().parents[2],
        # A fresh Python and pytest import can exceed two minutes on a
        # Windows runner sharing disk and CPU with the other shards.
        timeout=300 if sys.platform == "win32" else 120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_milvus_uri_is_isolated_for_unit_tests(tmp_path: Path) -> None:
    # The shipped default is a CWD-relative file, which in a checkout is the
    # developer's real embeddings database; the isolated file must live under
    # pytest's own temp area, not merely be absolute.
    assert Path(settings.MILVUS_URI).is_relative_to(tmp_path.parent)


def test_sqlite_vector_path_is_isolated_for_unit_tests(tmp_path: Path) -> None:
    assert settings.vector_db_file.is_relative_to(tmp_path.parent)
