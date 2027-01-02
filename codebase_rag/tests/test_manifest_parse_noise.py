"""Empty or invalid dependency manifests are not run errors (issue #2568).

Test suites for package managers, bundlers and linters commit fixture
manifests that are empty or broken on purpose. Each one logged an ERROR on
every full index, the level users and CI log scanners read as "the run
failed", although the run succeeded and the file declares nothing. A manifest
whose content cannot be read now logs at DEBUG per file and the run names
them in one WARNING; an empty one stays at DEBUG, since nothing is lost.
"""

from __future__ import annotations

import gc
from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from loguru import logger

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.models import Dependency
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import dependency_parser
from codebase_rag.parsers.dependency_parser import parse_dependencies
from codebase_rag.tests.conftest import create_and_run_updater
from codebase_rag.tests.engine_modes import not_compared
from evals.cgr_graph import _StatefulIngestor

_NVM_FIXTURE_DIRS = (
    "nested-both",
    "nested-pkg",
    "no-nesting-both",
    "no-nesting-pkg",
)
_NVM_FIXTURE_ROOT = "test/fast/Unit tests/mocks/project_dirs"

_ROOT_PACKAGE_JSON = '{"name": "app", "dependencies": {"left-pad": "^1.3.0"}}\n'

# One broken document per manifest format. The line-based formats (go.mod,
# requirements.txt, Gemfile, pubspec.yaml) accept any text, so the only way
# their content fails is bytes that are not UTF-8.
_NOT_UTF8 = b"\xff\xfe\x00broken\n"
_INVALID_CASES: tuple[tuple[str, bytes], ...] = (
    ("package.json", b'{"dependencies": {"a": "1"'),
    ("composer.json", b"not json {{{"),
    ("pyproject.toml", b"this is not valid toml [[["),
    ("Cargo.toml", b"[dependencies\nserde = 1"),
    ("App.csproj", b"<Project><ItemGroup></Project>"),
    ("go.mod", _NOT_UTF8),
    ("requirements.txt", _NOT_UTF8),
    ("Gemfile", _NOT_UTF8),
    ("pubspec.yaml", _NOT_UTF8),
)
_EMPTY_CASES: tuple[tuple[str, bytes], ...] = (
    ("package.json", b""),
    ("package.json", b"  \n\n"),
    ("composer.json", b""),
    ("App.csproj", b""),
)


@pytest.fixture
def records() -> Generator[list[tuple[str, str]], None, None]:
    gc.collect()
    captured: list[tuple[str, str]] = []
    sink_id = logger.add(
        lambda message: captured.append(
            (message.record["level"].name, message.record["message"])
        ),
        level="DEBUG",
    )
    yield captured
    logger.remove(sink_id)


def _at_least_warning(records: list[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(lvl, msg) for lvl, msg in records if lvl in ("WARNING", "ERROR")]


_MANIFEST_MARKERS = ("manifest", "Error parsing ", "package.json", "Cargo.toml")


def _loud_about_manifests(
    records: list[tuple[str, str]], repo: Path
) -> list[tuple[str, str]]:
    return [
        (lvl, msg)
        for lvl, msg in _at_least_warning(records)
        if str(repo) in msg or any(marker in msg for marker in _MANIFEST_MARKERS)
    ]


def _write(path: Path, content: bytes | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, str):
        path.write_text(content, encoding="utf-8")
    else:
        path.write_bytes(content)
    return path


def _depends_on(mock_ingestor: MagicMock) -> set[str]:
    return {
        c.args[2][2]
        for c in mock_ingestor.ensure_relationship_batch.call_args_list
        if c.args[1] == "DEPENDS_ON_EXTERNAL"
    }


def test_empty_and_invalid_manifests_log_at_debug_only(
    tmp_path: Path, records: list[tuple[str, str]]
) -> None:
    for idx, (name, content) in enumerate((*_EMPTY_CASES, *_INVALID_CASES)):
        records.clear()
        manifest = _write(tmp_path / f"case_{idx}" / name, content)
        assert parse_dependencies(manifest) == []
        assert _at_least_warning(records) == [], name
        assert any(lvl == "DEBUG" and str(manifest) in msg for lvl, msg in records), (
            name
        )


@not_compared()
def test_index_run_and_reingest_summarize_manifests_without_error(
    tmp_path: Path, records: list[tuple[str, str]]
) -> None:
    # Empty fixtures beside valid root: quiet above DEBUG, valid deps kept.
    empty_repo = tmp_path / "empty_repo"
    _write(empty_repo / "package.json", _ROOT_PACKAGE_JSON)
    for fixture in _NVM_FIXTURE_DIRS:
        _write(empty_repo / _NVM_FIXTURE_ROOT / fixture / "package.json", b"")
    ing1 = MagicMock()
    records.clear()
    create_and_run_updater(empty_repo, ing1)
    assert _loud_about_manifests(records, empty_repo) == []
    assert _depends_on(ing1) == {"left-pad"}

    # Invalid fixtures + empty fixtures: 1 WARNING counting only broken, DEBUG per file.
    broken_repo = tmp_path / "broken_repo"
    _write(broken_repo / "package.json", _ROOT_PACKAGE_JSON)
    for fixture in _NVM_FIXTURE_DIRS:
        _write(broken_repo / _NVM_FIXTURE_ROOT / fixture / "package.json", b"")
    broken_json = _write(
        broken_repo / "test/fixtures/broken/package.json", b'{"name": '
    )
    broken_toml = _write(
        broken_repo / "test/fixtures/broken/Cargo.toml", b"[dependencies\n"
    )
    ing2 = MagicMock()
    records.clear()
    create_and_run_updater(broken_repo, ing2)
    loud = _loud_about_manifests(records, broken_repo)
    assert [lvl for lvl, _ in loud] == ["WARNING"]
    assert loud[0][1].startswith("2 ")
    assert "test/fixtures/broken/" in loud[0][1]
    debug = [msg for lvl, msg in records if lvl == "DEBUG"]
    for manifest in (broken_json, broken_toml):
        assert any(str(manifest) in msg for msg in debug)
    assert _depends_on(ing2) == {"left-pad"}

    # Broken root manifest is named first ahead of alphabetically earlier fixtures.
    root_broken = tmp_path / "root_broken"
    root = _write(root_broken / "package.json", b'{"dependencies": ')
    _write(root_broken / "a-fixtures/one/package.json", b"{")
    _write(root_broken / "a-fixtures/two/package.json", b"[")
    records.clear()
    create_and_run_updater(root_broken, MagicMock())
    loud_root = _loud_about_manifests(records, root_broken)
    assert any(
        str(root) in msg or "first: package.json:" in msg for _, msg in loud_root
    )

    # Clean multi-manifest repo logs no warnings/errors and indexes all deps.
    clean_repo = tmp_path / "clean_repo"
    _write(clean_repo / "package.json", _ROOT_PACKAGE_JSON)
    _write(
        clean_repo / "pyproject.toml",
        '[project]\nname = "p"\nversion = "0"\ndependencies = ["requests>=2"]\n',
    )
    _write(clean_repo / "Cargo.toml", '[dependencies]\nserde = "1"\n')
    _write(clean_repo / "m.py", "def f():\n    return 1\n")
    ing3 = MagicMock()
    records.clear()
    create_and_run_updater(clean_repo, ing3)
    assert _loud_about_manifests(records, clean_repo) == []
    assert not [m for _, m in records if "could not be parsed" in m or " is empty" in m]
    assert _depends_on(ing3) == {"left-pad", "requests", "serde"}

    # Reingest summarizes broken manifests in 1 WARNING too.
    reingest_repo = tmp_path / "reingest_repo"
    _write(reingest_repo / "package.json", _ROOT_PACKAGE_JSON)
    _write(reingest_repo / "m.py", "def f():\n    return 1\n")
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=_StatefulIngestor(),
        repo_path=reingest_repo,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    )
    updater.run(force=True)
    changed = ["test/fixtures/a/package.json", "test/fixtures/b/package.json"]
    for rel in changed:
        _write(reingest_repo / rel, b"{")
    records.clear()
    updater.reingest(changed)
    loud_re = _loud_about_manifests(records, reingest_repo)
    assert [lvl for lvl, _ in loud_re] == ["WARNING"]
    assert loud_re[0][1].startswith("2 ")


def test_valid_manifest_and_parser_bug_error_handling(
    tmp_path: Path, records: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _write(tmp_path / "package.json", _ROOT_PACKAGE_JSON)
    assert parse_dependencies(manifest) == [Dependency("left-pad", "^1.3.0")]
    assert records == []

    # Internal parser faults still log ERROR.
    def _boom(_path: Path) -> dict:
        raise RuntimeError("parser bug")

    monkeypatch.setattr(dependency_parser, "_load_toml", _boom)
    pyproject = _write(tmp_path / "pyproject.toml", "[project]\n")
    assert parse_dependencies(pyproject) == []
    errors = [msg for lvl, msg in records if lvl == "ERROR"]
    assert len(errors) == 1
    assert errors[0].startswith("Error parsing pyproject.toml ")
    assert "parser bug" in errors[0]


def test_partial_manifest_survival_and_unparsable_load(
    tmp_path: Path, records: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Valid Cargo.toml reads cleanly with no errors.
    good = _write(
        tmp_path / "good" / "Cargo.toml",
        '[dependencies]\nserde = "1.0"\n\n[dev-dependencies]\ntokio = { version = "1.38" }\n',
    )
    parsed_good = dependency_parser.read_manifest(good)
    assert parsed_good.dependencies == [
        Dependency("serde", "1.0"),
        Dependency("tokio", "1.38"),
    ]
    assert parsed_good.unparsable is None
    assert records == []

    # Invalid Cargo.toml fails to load cleanly.
    bad = _write(tmp_path / "bad" / "Cargo.toml", b"[dependencies\nserde = 1")
    parsed_bad = dependency_parser.read_manifest(bad)
    assert parsed_bad.dependencies == []
    assert parsed_bad.unparsable is not None

    # Lines before non-UTF-8 bytes in requirements.txt survive while marked unparsable.
    records.clear()
    req = _write(
        tmp_path / "requirements.txt",
        b"requests==2.31.0\n" + b"x" * 70000 + b"\n\xff\xfe\n",
    )
    parsed_req = dependency_parser.read_manifest(req)
    assert parsed_req.dependencies[:1] == [Dependency("requests", "==2.31.0")]
    assert parsed_req.unparsable is not None
    assert _at_least_warning(records) == []

    # Mid-parse fault in Cargo.toml preserves prior dependencies and logs ERROR.
    real_version = dependency_parser._version

    def _faults_on_a_number(value: object) -> str:
        if not isinstance(value, str):
            raise TypeError(f"not a version: {value!r}")
        return real_version(value)

    monkeypatch.setattr(dependency_parser, "_version", _faults_on_a_number)
    partial = _write(
        tmp_path / "partial" / "Cargo.toml",
        '[dependencies]\nserde = "1.0"\n\n[dev-dependencies]\nbroken = 1\n',
    )
    records.clear()
    assert parse_dependencies(partial) == [Dependency("serde", "1.0")]
    errors = [msg for lvl, msg in records if lvl == "ERROR"]
    assert len(errors) == 1
    assert errors[0].startswith("Error parsing Cargo.toml ")
