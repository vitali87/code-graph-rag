"""`CGR_INDEX_ENGINE`: which engine indexes each language."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from loguru import logger
from pydantic import ValidationError

from codebase_rag import config, index_engine
from codebase_rag import constants as cs
from codebase_rag.index_engine import (
    IndexEngineSelection,
    default_index_engine,
    parse_index_engine,
    resolve_index_engines,
    rust_engine_languages,
)

L = cs.SupportedLanguage
E = cs.IndexEngine
_JS_FAMILY = frozenset((L.JS, L.TS, L.TSX))
_C_FAMILY = frozenset((L.C, L.CPP))
_ENGINES = "auto, python, rust"
_LANGUAGES = ", ".join(L)


def _selection(
    default: cs.IndexEngine, **languages: cs.IndexEngine
) -> IndexEngineSelection:
    return IndexEngineSelection(
        default=default,
        languages={L(name): engine for name, engine in languages.items()},
    )


def _refusal(spec: str) -> str:
    with pytest.raises(ValueError) as caught:
        parse_index_engine(spec)
    return str(caught.value)


@pytest.fixture
def records(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[str, str]]]:
    monkeypatch.setattr(index_engine, "_warned", set())
    seen: list[tuple[str, str]] = []
    sink = logger.add(
        lambda msg: seen.append((msg.record["level"].name, msg.record["message"])),
        level="DEBUG",
        filter=lambda record: record["name"] == index_engine.__name__,
    )
    yield seen
    logger.remove(sink)


def test_parse_value_forms_separators_case_and_all_languages() -> None:
    assert config.AppConfig.model_fields["INDEX_ENGINE"].default == "auto"
    for engine in E:
        assert parse_index_engine(engine) == _selection(engine)
    for empty in ("", " ", ",;"):
        assert parse_index_engine(empty) == _selection(E.AUTO)

    assert parse_index_engine("go=rust") == _selection(E.AUTO, go=E.RUST)
    assert parse_index_engine("python,go=rust") == _selection(E.PYTHON, go=E.RUST)
    assert parse_index_engine("go=rust,python") == parse_index_engine("python,go=rust")
    assert parse_index_engine("rust,c=python,cpp=python") == _selection(
        E.RUST, c=E.PYTHON, cpp=E.PYTHON
    )
    assert parse_index_engine("python,go=auto") == _selection(E.PYTHON, go=E.AUTO)
    assert parse_index_engine("python=rust,rust=python") == _selection(
        E.AUTO, python=E.RUST, rust=E.PYTHON
    )
    assert parse_index_engine("PYTHON,Go=Rust") == _selection(E.PYTHON, go=E.RUST)

    for spec in (
        "python,go=rust,java=rust",
        "python;go=rust;java=rust",
        "python go=rust java=rust",
        " python ;go=rust,, java=rust ",
    ):
        assert parse_index_engine(spec) == _selection(E.PYTHON, go=E.RUST, java=E.RUST)

    for unit in sorted(cs.INDEX_ENGINE_DEFAULTS, key=sorted):
        spec = ",".join(f"{lang}=rust" for lang in sorted(unit))
        assert parse_index_engine(spec).languages == dict.fromkeys(unit, E.RUST)


def test_parse_refusals_and_error_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    assert (
        _refusal("fortran=rust")
        == f"'fortran' is not a language; use one of {_LANGUAGES}."
    )
    assert (
        _refusal("go=fortran") == f"'fortran' is not an engine; use one of {_ENGINES}."
    )
    assert _refusal("python,fast") == f"'fast' is not an engine; use one of {_ENGINES}."
    assert _refusal("go") == f"'go' is not an engine; use one of {_ENGINES}."
    assert (
        _refusal("go=rust,go=python") == "'go' is named twice; name each language once."
    )
    assert (
        _refusal("go=rust GO=rust") == "'go' is named twice; name each language once."
    )
    assert (
        _refusal("python,rust")
        == "'python' and 'rust' are both engines on their own; give at most one."
    )
    assert (
        _refusal("auto;Auto")
        == "'auto' and 'auto' are both engines on their own; give at most one."
    )
    assert (
        _refusal("python,go=")
        == f"'go=' names no engine after '='; use one of {_ENGINES}."
    )
    assert _refusal("=rust") == f"'' is not a language; use one of {_LANGUAGES}."

    assert index_engine.index_engine_error("python,go=rust") is None
    assert index_engine.index_engine_error("go=fortran") is not None

    monkeypatch.delenv("CGR_INDEX_ENGINE", raising=False)
    with pytest.raises(ValidationError, match="CGR_INDEX_ENGINE"):
        config.AppConfig(CGR_INDEX_ENGINE="go=fortran")


def test_family_rule_and_defaults_table_invariants() -> None:
    assert "javascript, typescript, tsx take one engine together" in _refusal(
        "javascript=rust"
    )
    assert "c, cpp take one engine together" in _refusal("rust,c=python")
    assert "typescript=python" in _refusal("python,javascript=auto,tsx=auto")

    for ok in (
        "javascript=rust,typescript=rust,tsx=rust",
        "rust,c=python,cpp=python",
        "python,typescript=python",
        "javascript=auto",
        "rust,tsx=rust",
    ):
        parse_index_engine(ok)

    units = list(cs.INDEX_ENGINE_DEFAULTS)
    assert [u for u in units if len(u) > 1] == [_JS_FAMILY, _C_FAMILY]
    assert sorted(lang for unit in units for lang in unit) == sorted(L)
    available = rust_engine_languages()
    for unit in units:
        assert unit <= available or not (unit & available)

    # Phase 3's step 12 moved Go's default to Rust and phase 4's the
    # JavaScript family's; every other language's is still Python's.
    assert {
        lang
        for unit, engine in cs.INDEX_ENGINE_DEFAULTS.items()
        for lang in unit
        if engine == E.RUST
    } == {L.GO} | _JS_FAMILY


@pytest.mark.usefixtures("no_engine_preview")
def test_go_js_ts_and_python_can_run_on_rust_in_this_build() -> None:
    # Phase 3's step 10 listed Go (docs/reports/PHASE3_GO.md), and phase 4's
    # the family (docs/reports/PHASE4_JSTS.md) and Python
    # (docs/reports/PHASE4_PYTHON.md).
    assert rust_engine_languages() == _JS_FAMILY | {L.GO, L.PYTHON}


@pytest.mark.usefixtures("no_engine_preview", "engine_lists_nothing")
def test_resolution_fallbacks_and_warnings(
    records: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert rust_engine_languages() == frozenset()

    # Python no longer indexes Go or the JS/TS family, so they run on Rust
    # whatever is listed.
    moved = dict.fromkeys(_JS_FAMILY | {L.GO}, E.RUST)
    moved_alone = {**dict.fromkeys(L, E.PYTHON), **moved}
    for spec in ("auto", "python", "rust"):
        records.clear()
        engines = resolve_index_engines(parse_index_engine(spec))
        assert engines == moved_alone
        assert [m for lvl, m in records if lvl == "WARNING"] == []
    assert [lvl for lvl, _ in records] == ["DEBUG"]

    # Explicit language on unavailable Rust warns once per language.
    records.clear()
    resolve_index_engines(parse_index_engine("php=rust"))
    resolve_index_engines(parse_index_engine("php=rust,java=rust"))
    warnings = [m for lvl, m in records if lvl == "WARNING"]
    assert len(warnings) == 2
    assert re.search(r"\bphp\b", warnings[0])
    assert re.search(r"\bjava\b", warnings[1])

    # Default unavailable Rust falls back quietly.
    records.clear()
    monkeypatch.setitem(cs.INDEX_ENGINE_DEFAULTS, frozenset({L.PHP}), E.RUST)
    assert resolve_index_engines(parse_index_engine("php=auto"))[L.PHP] == E.PYTHON
    assert [m for lvl, m in records if lvl == "WARNING"] == []

    # When build supports PHP on Rust, explicit, bare rust, and auto defaults select it.
    monkeypatch.setattr(
        index_engine, "rust_engine_languages", lambda: frozenset({L.GO, L.PHP})
    )
    assert resolve_index_engines(parse_index_engine("python,php=rust"))[L.PHP] == E.RUST
    assert {
        lang
        for lang, e in resolve_index_engines(parse_index_engine("rust")).items()
        if e == E.RUST
    } == {L.GO, L.PHP} | _JS_FAMILY
    assert resolve_index_engines(parse_index_engine("auto"))[L.PHP] == E.RUST
    assert resolve_index_engines(parse_index_engine("php=python"))[L.PHP] == E.PYTHON


def test_go_on_python_is_warned_about_once_and_runs_on_rust(
    records: list[tuple[str, str]],
) -> None:
    # Python's Go code is gone; a value that kept Go on it goes on working.
    for spec in ("go=python", "auto,go=python", "python"):
        engines = resolve_index_engines(parse_index_engine(spec))
        assert engines[L.GO] == E.RUST, spec
    warnings = [message for level, message in records if level == "WARNING"]
    assert warnings == [
        "CGR_INDEX_ENGINE asks for go on Python, which no longer indexes it; "
        "go indexes on Rust"
    ]


@pytest.mark.usefixtures("no_engine_preview")
def test_js_ts_on_python_is_warned_about_once_and_runs_on_rust(
    records: list[tuple[str, str]],
) -> None:
    family = ",".join(f"{language}=python" for language in sorted(_JS_FAMILY))
    for spec in (family, f"auto,{family}", "python"):
        engines = resolve_index_engines(parse_index_engine(spec))
        assert {engines[language] for language in _JS_FAMILY} == {E.RUST}, spec
    warnings = [message for level, message in records if level == "WARNING"]
    asked = [message for message in warnings if "asks for go" not in message]
    assert sorted(asked) == [
        f"CGR_INDEX_ENGINE asks for {language} on Python, which no longer "
        f"indexes it; {language} indexes on Rust"
        for language in sorted(_JS_FAMILY)
    ]


def test_default_selection_and_startup_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.settings, "INDEX_ENGINE", "python,go=rust")
    assert default_index_engine() == _selection(E.PYTHON, go=E.RUST)
    monkeypatch.setattr(config.settings, "INDEX_ENGINE", "rust")
    assert default_index_engine() == _selection(E.RUST)

    monkeypatch.delenv("CGR_INDEX_ENGINE", raising=False)
    monkeypatch.chdir(tmp_path)
    loaded, errors = config.load_settings(frozenset(os.environ))
    assert errors == ()
    assert loaded.INDEX_ENGINE == "auto"

    (tmp_path / ".env").write_text("CGR_INDEX_ENGINE=python\n", encoding="utf-8")
    loaded, errors = config.load_settings(frozenset(os.environ))
    assert errors == ()
    assert loaded.INDEX_ENGINE == "python"

    monkeypatch.setenv("CGR_INDEX_ENGINE", "Python,GO=Rust")
    loaded, errors = config.load_settings(frozenset(os.environ))
    assert errors == ()
    assert loaded.INDEX_ENGINE == "python,go=rust"

    monkeypatch.setenv("CGR_INDEX_ENGINE", "go=fortran")
    loaded, errors = config.load_settings(frozenset(os.environ))
    assert loaded.INDEX_ENGINE == "auto"
    assert len(errors) == 1
    assert "CGR_INDEX_ENGINE" in errors[0]

    monkeypatch.setenv("CGR_INDEX_ENGINE", "cpp=rust")
    _, errors = config.load_settings(frozenset(os.environ))
    assert len(errors) == 1
    assert "c, cpp" in errors[0]
