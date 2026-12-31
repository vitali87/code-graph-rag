"""`cgr language list-languages`: multi-tier catalog, rendering, frontends, and submodule safety (#2421)."""

from __future__ import annotations

import importlib.machinery
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner, Result

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.language_spec import LANGUAGE_SPECS, LanguageSpec
from codebase_rag.parser_loader import _get_language_library, grammar_installed
from codebase_rag.parsers.ast_grep_tier import load_pattern_configs
from codebase_rag.parsers.document_tier import DOCUMENT_EXTENSIONS
from codebase_rag.parsers.legacy import fortran
from codebase_rag.tools.language import list_languages

_TOP_EDGES = ("┏", "┌")
_HEADER_BARS = ("┃", "│")
_HEADER_RULES = ("┡", "├")
_BODY_BAR = "│"
_BOTTOM_EDGE = "└"
_ELLIPSIS = "…"
_LANGUAGE_HEADERS = ("Language", "Extensions", "Tier", "Support", "Installed")
_NODE_HEADERS = ("Language", "Kind", "Node Types")
_FRONTEND_HEADERS = ("Frontend", "Languages", "Toolchain", "Setting", "Active")


def _invoke(*args: str, columns: int | None = 80) -> Result:
    env = {"COLUMNS": None if columns is None else str(columns)}
    result = CliRunner().invoke(list_languages, list(args), env=env)
    assert result.exit_code == 0, result.output
    return result


def _cells(line: str, bar: str) -> list[str]:
    return [cell.strip() for cell in line.split(bar)[1:-1]]


def _squashed(text: str) -> str:
    return "".join(text.split())


def _table(output: str, headers: tuple[str, ...]) -> list[dict[str, str]]:
    header_lines: list[list[str]] = []
    in_header = False
    columns: list[str] | None = None
    rows: list[dict[str, str]] = []
    for line in output.splitlines():
        if columns is None:
            edge = line.lstrip()[:1]
            if edge in _TOP_EDGES:
                in_header, header_lines = True, []
            elif in_header and edge in _HEADER_RULES:
                in_header = False
                joined = [
                    _squashed("".join(p)) for p in zip(*header_lines, strict=True)
                ]
                if joined[: len(headers)] == [_squashed(h) for h in headers]:
                    columns = [*headers, *joined[len(headers) :]]
            elif in_header:
                bar = next((b for b in _HEADER_BARS if b in line), None)
                if bar is not None:
                    header_lines.append(_cells(line, bar))
            continue
        if line.lstrip().startswith(_BOTTOM_EDGE):
            break
        if _BODY_BAR not in line:
            continue
        cells = _cells(line, _BODY_BAR)
        if cells[0]:
            rows.append(dict(zip(columns, cells, strict=True)))
        elif rows:
            for col, cell in zip(columns, cells, strict=True):
                if cell:
                    rows[-1][col] = f"{rows[-1][col]} {cell}".strip()
    assert columns is not None, f"no table with headers {headers}:\n{output}"
    return rows


def _by_name(rows: list[dict[str, str]], column: str) -> dict[str, dict[str, str]]:
    return {row[column]: row for row in rows}


def _tokens(cell: str) -> list[str]:
    return cell.replace(",", " ").split()


def _display_name(key: str) -> str:
    meta = cs.LANGUAGE_METADATA.get(key)
    return meta.display_name if meta is not None else key


def _submodule_grammar(
    root: Path, name: str, *, built: bool, marker: Path | None = None
) -> Path:
    submodule = root / "grammars" / f"tree-sitter-{name}"
    package = (
        submodule / "bindings" / "python" / f"tree_sitter_{name.replace('-', '_')}"
    )
    package.mkdir(parents=True)
    (submodule / "setup.py").write_text("raise SystemExit(1)\n", encoding="utf-8")
    init = "def language():\n    return 0\n"
    if marker is not None:
        init = f"open({str(marker)!r}, 'w').close()\n{init}"
    (package / "__init__.py").write_text(init, encoding="utf-8")
    if built:
        suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
        (package / f"_binding{suffix}").write_bytes(b"")
    return submodule


def test_table_renders_all_tiers_widths_and_legacy_windows_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for columns in (50, 80, 120, None):
        output = _invoke(columns=columns).output
        assert _ELLIPSIS not in output
        first_cells = {
            _cells(line, _BODY_BAR)[0]
            for line in output.splitlines()
            if line.count(_BODY_BAR) >= 2
        }
        rows = _by_name(_table(output, _LANGUAGE_HEADERS), "Language")
        for key, spec in LANGUAGE_SPECS.items():
            name = _display_name(key)
            assert first_cells & {key, name}, (key, columns)
            assert _tokens(rows[name]["Extensions"]) == list(spec.file_extensions)

    wide = _invoke(columns=250).output
    assert "function_definition" not in wide
    for needle in ("ruby", ".rb", "markdown", ".md"):
        assert needle in wide.lower()

    all_rows = _table(wide, _LANGUAGE_HEADERS)
    by_lang = _by_name(all_rows, "Language")
    for key, spec in LANGUAGE_SPECS.items():
        row = by_lang[_display_name(key)]
        assert row["Tier"] == "tree-sitter"
        expected = (
            "full"
            if cs.LANGUAGE_METADATA[key].status == cs.LanguageStatus.FULL
            else "in development"
        )
        assert row["Support"] == expected, key

    structural = [r for r in all_rows if r["Tier"] == "ast-grep"]
    assert {e for r in structural for e in _tokens(r["Extensions"])} == set(
        load_pattern_configs()
    )
    assert "Ruby" in {r["Language"] for r in structural}
    assert {r["Support"] for r in structural} == {"structural"}
    assert by_lang["Markdown"]["Tier"] == "document"
    assert set(_tokens(by_lang["Markdown"]["Extensions"])) == DOCUMENT_EXTENSIONS

    monkeypatch.setattr("rich.console.detect_legacy_windows", lambda: False)
    vt = _invoke().output
    monkeypatch.setattr("rich.console.detect_legacy_windows", lambda: True)
    legacy = _invoke().output
    # rich takes a second cell off a legacy console that has both sizes set.
    monkeypatch.setenv("LINES", "24")
    narrow = _invoke().output
    assert legacy != vt
    for headers in (_LANGUAGE_HEADERS, _FRONTEND_HEADERS):
        assert _table(legacy, headers) == _table(vt, headers)
        assert _table(narrow, headers) == _table(vt, headers)


def test_verbose_lists_node_mappings_without_truncation_or_table_change() -> None:
    plain = _table(_invoke().output, _LANGUAGE_HEADERS)
    for columns in (80, 120):
        output = _invoke("--verbose", columns=columns).output
        assert _ELLIPSIS not in output
        assert _table(output, _LANGUAGE_HEADERS) == plain
        rows = _by_name(_table(output, _NODE_HEADERS), "Language")
        for key, spec in LANGUAGE_SPECS.items():
            listed = _tokens(rows[_display_name(key)]["Node Types"])
            for node_type in (
                *spec.function_node_types,
                *spec.class_node_types,
                *spec.module_node_types,
                *spec.call_node_types,
            ):
                assert node_type in listed, (key, node_type)


@pytest.mark.usefixtures("cgr_checkout")
def test_installation_status_hints_missing_extras_and_added_grammar() -> None:
    with patch(
        "codebase_rag.tools.language_catalog.grammar_installed",
        side_effect=lambda lang: lang != cs.SupportedLanguage.RUST,
    ):
        res = _invoke()
    rows = _by_name(_table(res.output, _LANGUAGE_HEADERS), "Language")
    assert rows["Rust"]["Installed"] == "no"
    assert rows["Python"]["Installed"] == "yes"
    assert "code-graph-rag[treesitter-full]" in res.output

    with (
        patch("codebase_rag.tools.language_catalog.has_ast_grep", return_value=False),
        patch(
            "codebase_rag.tools.language_catalog.grammar_installed", return_value=True
        ),
    ):
        res_ag = _invoke()
    ag_rows = _table(res_ag.output, _LANGUAGE_HEADERS)
    assert {r["Installed"] for r in ag_rows if r["Tier"] == "ast-grep"} == {"no"}
    assert {r["Installed"] for r in ag_rows if r["Tier"] == "tree-sitter"} == {"yes"}
    assert "code-graph-rag[ast-grep]" in res_ag.output

    with patch(
        "codebase_rag.tools.language_catalog.document_tier_available",
        return_value=False,
    ):
        assert (
            _by_name(_table(_invoke().output, _LANGUAGE_HEADERS), "Language")[
                "Markdown"
            ]["Installed"]
            == "no"
        )

    with (
        patch(
            "codebase_rag.tools.language_catalog.grammar_installed", return_value=True
        ),
        patch("codebase_rag.tools.language_catalog.has_ast_grep", return_value=True),
        patch(
            "codebase_rag.tools.language_catalog.document_tier_available",
            return_value=True,
        ),
    ):
        assert "pip install" not in _invoke().output

    with patch.dict(sys.modules, {"yaml": None}):
        res_y = _invoke()
    y_rows = _by_name(_table(res_y.output, _LANGUAGE_HEADERS), "Language")
    assert y_rows["Ruby"]["Installed"] == "no"
    assert y_rows["Swift"]["Installed"] == "no"
    assert "code-graph-rag[ast-grep]" in res_y.output

    with patch(
        "codebase_rag.tools.language_catalog.structural_tier_languages",
        side_effect=ValueError("bad yaml"),
    ):
        bad_rows = _table(_invoke().output, _LANGUAGE_HEADERS)
    assert {"Python", "Markdown"} <= {r["Language"] for r in bad_rows}
    assert not [r for r in bad_rows if r["Tier"] == "ast-grep"]

    spec = LanguageSpec(
        language="mylang",
        file_extensions=(".ml",),
        function_node_types=("function_definition",),
        class_node_types=(),
        module_node_types=("source_file",),
    )
    with patch.dict(LANGUAGE_SPECS, {"mylang": spec}):
        m_row = _by_name(_table(_invoke().output, _LANGUAGE_HEADERS), "Language")[
            "mylang"
        ]
    assert (
        m_row["Extensions"],
        m_row["Tier"],
        m_row["Support"],
        m_row["Installed"],
    ) == (
        ".ml",
        "tree-sitter",
        "in development",
        "no",
    )


def test_optional_frontends_listing_toolchain_status_and_single_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _by_name(_table(_invoke().output, _FRONTEND_HEADERS), "Frontend")
    assert set(rows) == {
        "libclang",
        "go/types",
        "Roslyn",
        "javac",
        "php-parser",
        "TypeScript",
        "Dart SDK",
        "LuaLS",
        "SemanticDB",
        "Rust SCIP",
        "Jedi",
    }
    assert rows["libclang"]["Languages"] == "C, C++"

    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    monkeypatch.setattr(
        "codebase_rag.parsers.go_frontend.frontend.go_frontend_available", lambda: False
    )
    go_row = _by_name(_table(_invoke().output, _FRONTEND_HEADERS), "Frontend")[
        "go/types"
    ]
    assert (go_row["Toolchain"], go_row["Active"], go_row["Setting"]) == (
        "missing",
        "no",
        "GO_FRONTEND=gotypes",
    )

    monkeypatch.setattr(settings, "JAVA_FRONTEND", cs.JavaFrontend.HEURISTIC)
    monkeypatch.setattr(
        "codebase_rag.parsers.java_frontend.java_frontend_available", lambda: True
    )
    j_off = _by_name(_table(_invoke().output, _FRONTEND_HEADERS), "Frontend")["javac"]
    assert (j_off["Toolchain"], j_off["Active"], j_off["Setting"]) == (
        "found",
        "no",
        "JAVA_FRONTEND=heuristic",
    )

    probe = MagicMock(return_value=True)
    monkeypatch.setattr(settings, "JAVA_FRONTEND", cs.JavaFrontend.JAVAC)
    monkeypatch.setattr(
        "codebase_rag.parsers.java_frontend.frontend.java_frontend_available", probe
    )
    monkeypatch.setattr(
        "codebase_rag.parsers.java_frontend.java_frontend_available", probe
    )
    j_on = _by_name(_table(_invoke().output, _FRONTEND_HEADERS), "Frontend")["javac"]
    assert (j_on["Toolchain"], j_on["Active"]) == (
        "found",
        "yes",
    )
    assert probe.call_count == 1


def test_grammar_installed_and_submodule_non_execution_safety(
    tmp_path: Path, cgr_checkout: Path
) -> None:
    assert grammar_installed(cs.SupportedLanguage.PYTHON) is True
    with patch("codebase_rag.parser_loader._import_pip_grammar", return_value=None):
        assert grammar_installed(cs.SupportedLanguage.RUST) is False

    m_built = tmp_path / "built_imported"
    _submodule_grammar(cgr_checkout, "cgrbuilt", built=True, marker=m_built)
    with (
        patch.dict(sys.modules),
        patch("codebase_rag.parser_loader.subprocess.run") as run,
    ):
        assert grammar_installed("cgrbuilt") is True
    run.assert_not_called() and not m_built.exists()

    m_broken = tmp_path / "broken_imported"
    _submodule_grammar(cgr_checkout, "cgrbroken", built=False, marker=m_broken)
    with (
        patch.dict(sys.modules),
        patch("codebase_rag.parser_loader.subprocess.run") as run,
    ):
        assert grammar_installed("cgrbroken") is False
    run.assert_not_called()
    assert not m_broken.exists()
    with patch.dict("codebase_rag.parser_loader._loader_cache", clear=True):
        assert _get_language_library("cgrbroken") is None

    m_rust = tmp_path / "rust_imported"
    _submodule_grammar(cgr_checkout, "rust", built=True, marker=m_rust)
    with (
        patch.dict(sys.modules),
        patch("codebase_rag.parser_loader._import_pip_grammar", return_value=None),
        # The first answer is kept for the whole process. Asked through the
        # patched loader, it would switch Fortran off for the tests after this.
        patch.object(fortran, "language", return_value=None),
    ):
        sys.modules.pop("tree_sitter_rust", None)
        rows = _by_name(_table(_invoke().output, _LANGUAGE_HEADERS), "Language")
    assert rows["Rust"]["Installed"] == "yes"
    assert not m_rust.exists()
