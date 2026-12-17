"""Issue #3162: the graph's columns are UTF-8 byte offsets, and `cgr graph`
and its MCP tools now also answer the same position in characters.

tree-sitter counts a column in bytes, and the graph stores it that way:
`rename` slices those bytes. On a line with non-ASCII text before a site the
byte column is larger than the character column an editor, an LSP client or
an agent indexing a `str` counts, so `line[col:]` landed several characters
past the call. Every column `callers`, `callees` and `importers` answer now
has a `_char` twin, derived from the file when the answer is read; the byte
columns stay as they were.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import graph_query
from codebase_rag.graph_cli import cli as graph_cli
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import java_lombok
from codebase_rag.types_defs import PropertyParams, ResultRow
from codebase_rag.utils.char_columns import CharColumns
from evals.cgr_graph import _StatefulIngestor

P = "cols"
LABEL = f"{P}.greet.label"
GREET = f"{P}.greet.greet"

# The issue's repro: two calls on a line whose text before them is Cyrillic.
GREET_LINE = "    return f\"Привет, {label('мир')} и {label('друг')}\""
GREET_PY = f"def label(x):\n    return x\n\n\ndef greet():\n{GREET_LINE}\n"
ASCII_LINE = "    return label('world') + label('friend')"
ASCII_PY = f"def label(x):\n    return x\n\n\ndef greet():\n{ASCII_LINE}\n"
# An import statement after a non-ASCII assignment on the same line.
MAIN_LINE = 'GRUSS = "Grüße"; from greet import label'
MAIN_PY = f"{MAIN_LINE}\n\n\ndef main():\n    return label(GRUSS)\n"
# `main` reaches `pkg.greet` through the package facade (issue #2573).
FACADE_LINE = 'NAME = "Grüße"; from .greet import label'
APP_LINE = 'GRUSS = "ä"; from pkg import label'
REEXPORT = {
    "pkg/__init__.py": f"{FACADE_LINE}\n",
    "pkg/greet.py": GREET_PY,
    "app.py": f"{APP_LINE}\n\n\ndef main():\n    return label(GRUSS)\n",
}
# A Lombok build, whose Java sources the indexer parses from their delombok
# expansion when java and a Lombok jar are at hand (issue #1140). Lombok's
# `val` expands to the type it stands for, so on that line every byte column
# after it counts the expansion, not the file.
LOMBOK_POM = (
    "<project><dependencies><dependency><groupId>org.projectlombok</groupId>"
    "<artifactId>lombok</artifactId></dependency></dependencies></project>"
)
PLAIN_POM = "<project></project>"
GREETER = "src/main/java/demo/Greeter.java"
GREETER_LINE = (
    '    String greet() { val s = "Grüße"; return label(s) + label("noch einmal"); }'
)
GREETER_RAW = (
    "package demo;\n\npublic class Greeter {\n"
    f"    String label(String x) {{ return x; }}\n\n{GREETER_LINE}\n}}\n"
)
GREETER_EXPANDED = GREETER_RAW.replace("val s", "final java.lang.String s")


def _store(root: Path, files: dict[str, str]) -> _StatefulIngestor:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8", newline="\n")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=P,
    ).run(force=True)
    return store


def _fetch(store: _StatefulIngestor) -> graph_query.QueryFn:
    def fetch_all(query: str, params: PropertyParams | None) -> list[ResultRow]:
        p = {} if params is None else dict(params)
        if query != cq.CYPHER_GRAPH_IMPORTERS_OF:
            return store.fetch_all(query, None if params is None else p)
        # The emulator answers the direct read only; one hop of the re-export
        # walk is that read for each module of the frontier.
        qns = p.pop(cs.KEY_QNS)
        assert isinstance(qns, list)
        return [
            {**row, cs.KEY_TO_QN: qn}
            for qn in qns
            for row in store.fetch_all(cq.CYPHER_GRAPH_IMPORTERS, {**p, cs.KEY_QN: qn})
        ]

    return fetch_all


def _ingestor(store: _StatefulIngestor) -> MagicMock:
    ingestor = MagicMock()
    ingestor.fetch_all = MagicMock(side_effect=_fetch(store))
    ingestor.list_projects.return_value = [P]
    ingestor.__enter__ = MagicMock(return_value=ingestor)
    ingestor.__exit__ = MagicMock(return_value=False)
    return ingestor


def _cli(store: _StatefulIngestor, root: Path, *args: str) -> list[dict]:
    with patch(
        "codebase_rag.cli_runtime.connect_memgraph", return_value=_ingestor(store)
    ):
        result = CliRunner().invoke(
            graph_cli, [*args, "--project", P, "--repo-path", str(root)]
        )
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


def _registry(store: _StatefulIngestor, root: Path) -> MCPToolsRegistry:
    with patch("codebase_rag.mcp.tools.load_parsers", return_value=({}, {})):
        return MCPToolsRegistry(
            project_root=str(root), ingestor=_ingestor(store), cypher_gen=MagicMock()
        )


def _sites(rows: list[dict]) -> list[tuple[int, int | None, int, int | None]]:
    return [
        (r["col"], r.get(cs.KEY_COL_CHAR), r["end_col"], r.get(cs.KEY_END_COL_CHAR))
        for r in rows
    ]


# --- the reported bug -------------------------------------------------------------


async def test_cli_and_mcp_callers_callees_importers_and_reexports_char_columns(
    temp_repo: Path,
) -> None:
    greet_root = temp_repo / "greet_only"
    greet_root.mkdir()
    store = _store(greet_root, {"greet.py": GREET_PY})

    cli_callers = _cli(store, greet_root, "callers", LABEL)
    assert [(r["line"], r["col"], r[cs.KEY_COL_CHAR]) for r in cli_callers] == [
        (6, 28, 22),
        (6, 49, 39),
    ]
    raw = GREET_LINE.encode()
    for row in cli_callers:
        call = raw[row["col"] : row["end_col"]].decode()
        assert call.startswith("label(")
        assert GREET_LINE[row[cs.KEY_COL_CHAR] : row[cs.KEY_END_COL_CHAR]] == call

    assert _sites(_cli(store, greet_root, "callees", GREET)) == [
        (28, 22, 43, 34),
        (49, 39, 66, 52),
    ]

    mcp_callers = await _registry(store, greet_root).callers(LABEL, project=P)
    assert isinstance(mcp_callers, list)
    assert _sites(mcp_callers) == [(28, 22, 43, 34), (49, 39, 66, 52)]
    keys = list(mcp_callers[0])
    assert keys[keys.index("col") + 1] == cs.KEY_COL_CHAR
    assert keys[keys.index("end_col") + 1] == cs.KEY_END_COL_CHAR

    imp_root = temp_repo / "with_main"
    imp_root.mkdir()
    imp_store = _store(imp_root, {"greet.py": GREET_PY, "main.py": MAIN_PY})
    prefix = 'GRUSS = "Grüße"; '
    for rows in (
        _cli(imp_store, imp_root, "importers", f"{P}.greet"),
        await _registry(imp_store, imp_root).importers(f"{P}.greet", project=P),
    ):
        assert [
            (r["module"], r["col"], r[cs.KEY_COL_CHAR], r[cs.KEY_END_COL_CHAR])
            for r in rows
        ] == [(f"{P}.main", len(prefix.encode()), len(prefix), len(MAIN_LINE))]

    re_root = temp_repo / "reexport"
    re_root.mkdir()
    re_store = _store(re_root, REEXPORT)
    facade = (FACADE_LINE.index("from"), len(FACADE_LINE))
    app = (APP_LINE.index("from"), len(APP_LINE))
    for rows in (
        _cli(re_store, re_root, "importers", f"{P}.pkg.greet", "--through-reexports"),
        await _registry(re_store, re_root).importers(
            f"{P}.pkg.greet", project=P, through_reexports=True
        ),
    ):
        assert isinstance(rows, list)
        assert [
            (
                r["module"],
                (r[cs.KEY_COL_CHAR], r[cs.KEY_END_COL_CHAR]),
                [(v[cs.KEY_COL_CHAR], v[cs.KEY_END_COL_CHAR]) for v in r["via"]],
            )
            for r in rows
        ] == [(f"{P}.pkg", facade, []), (f"{P}.app", app, [facade])]
        assert rows[1]["col"] == len(APP_LINE[: app[0]].encode())


def _fake_delombok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        java_lombok.shutil,
        "which",
        lambda command: "/fake/java" if command == "java" else None,
    )
    monkeypatch.setattr(
        java_lombok, "find_lombok_jar", lambda: Path("/fake/lombok.jar")
    )

    def expand(java: str, jar: Path, source_root: Path, out_dir: Path) -> bool:
        for original in source_root.rglob("*.java"):
            target = out_dir / original.relative_to(source_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(GREETER_EXPANDED, encoding="utf-8", newline="\n")
        return True

    monkeypatch.setattr(java_lombok, "_run_delombok", expand)


def test_lombok_delombok_sources_omit_char_columns(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_delombok(monkeypatch)
    store = _store(temp_repo, {"pom.xml": LOMBOK_POM, GREETER: GREETER_RAW})
    label = graph_query.resolve(_fetch(store), P, "Greeter.label")[0]
    rows = _cli(store, temp_repo, "callers", label["qualified_name"])
    expanded = GREETER_LINE.replace("val s", "final java.lang.String s")
    first = expanded.index("label(s)")
    assert [r["col"] for r in rows][:1] == [len(expanded[:first].encode())]
    assert len(rows) == 2
    assert all(cs.KEY_COL_CHAR not in r and cs.KEY_END_COL_CHAR not in r for r in rows)

    # Plain Java pom converts columns; Lombok pom omits them.
    col = GREETER_LINE.index("label(s)")
    byte_col = len(GREETER_LINE[:col].encode())
    for idx, (pom, expected) in enumerate(((PLAIN_POM, col), (LOMBOK_POM, None))):
        sub = temp_repo / f"pom_{idx}"
        (sub / GREETER).parent.mkdir(parents=True)
        (sub / GREETER).write_text(GREETER_RAW, encoding="utf-8", newline="\n")
        (sub / "pom.xml").write_text(pom, encoding="utf-8", newline="\n")
        assert CharColumns(sub).at(GREETER, 6, byte_col) == expected


def test_ascii_missing_other_checkout_no_root_and_single_read(
    temp_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ASCII line has identical byte and char columns.
    ascii_root = tmp_path / "ascii"
    ascii_root.mkdir()
    ascii_store = _store(ascii_root, {"greet.py": ASCII_PY})
    ascii_rows = _cli(ascii_store, ascii_root, "callers", LABEL)
    assert len(ascii_rows) == 2
    assert all(
        r[cs.KEY_COL_CHAR] == r["col"] and r[cs.KEY_END_COL_CHAR] == r["end_col"]
        for r in ascii_rows
    )

    greet_root = temp_repo / "greet_only"
    greet_root.mkdir()
    store = _store(greet_root, {"greet.py": GREET_PY})
    fetch = _fetch(store)

    imp_root = temp_repo / "with_main"
    imp_root.mkdir()
    imp_fetch = _fetch(_store(imp_root, {"greet.py": GREET_PY, "main.py": MAIN_PY}))

    # Without repo_root, graph_query omits character columns.
    for rows in (
        graph_query.callers(fetch, P, LABEL),
        graph_query.importers(imp_fetch, P, f"{P}.greet"),
    ):
        assert rows
        assert all(cs.KEY_COL_CHAR not in r for r in rows)

    # Each file is read only once per answer.
    reads: list[Path] = []
    read_bytes = Path.read_bytes

    def counting(self: Path) -> bytes:
        reads.append(self)
        return read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", counting)
    counted = graph_query.callers(fetch, P, LABEL, repo_root=greet_root)
    assert [r[cs.KEY_COL_CHAR] for r in counted] == [22, 39]
    assert [p.name for p in reads] == ["greet.py"]
    monkeypatch.undo()

    # Another checkout is not read for char columns.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "greet.py").write_text(ASCII_PY, encoding="utf-8", newline="\n")
    other_rows = _cli(store, elsewhere, "callers", LABEL)
    assert [r["col"] for r in other_rows] == [28, 49]
    assert all(cs.KEY_COL_CHAR not in r for r in other_rows)

    # Unreadable/deleted file omits char columns while keeping byte columns.
    (greet_root / "greet.py").unlink()
    missing_rows = _cli(store, greet_root, "callers", LABEL)
    assert [(r["col"], r["end_col"]) for r in missing_rows] == [(28, 43), (49, 66)]
    assert all(
        cs.KEY_COL_CHAR not in r and cs.KEY_END_COL_CHAR not in r for r in missing_rows
    )


def test_char_columns_bounds_crlf_roots_and_declared_encoding(temp_repo: Path) -> None:
    root = temp_repo / "repo"
    root.mkdir()
    (root / "greet.py").write_text(GREET_PY, encoding="utf-8", newline="\n")
    (temp_repo / "outside.py").write_text(GREET_PY, encoding="utf-8", newline="\n")
    cols = CharColumns(root)

    for line, col, expected in (
        (6, 28, 22),
        (6, 0, 0),
        (6, len(GREET_LINE.encode()), len(GREET_LINE)),
        (6, 14, None),
        (6, len(GREET_LINE.encode()) + 1, None),
        (0, 0, None),
        (99, 0, None),
        (6, -1, None),
        (6, None, None),
        (None, 0, None),
    ):
        assert cols.at("greet.py", line, col) == expected, (line, col)

    assert CharColumns(None).at("greet.py", 6, 28) is None
    assert cols.at("missing.py", 6, 28) is None
    assert cols.at(None, 6, 28) is None
    assert cols.at("../outside.py", 6, 28) is None

    # CRLF keeps `\r` on the line as tree-sitter does.
    (root / "crlf.py").write_bytes("s = 'П'\r\nt = 1\r\n".encode())
    first = "s = 'П'\r"
    assert cols.at("crlf.py", 1, len("s = 'П".encode())) == len("s = 'П")
    assert cols.at("crlf.py", 1, len(first.encode())) == len(first)
    assert cols.at("crlf.py", 1, len(first.encode()) + 1) is None
    assert cols.at("crlf.py", 2, 4) == 4

    # Declared non-UTF-8 encoding is read via the UTF-8 decoded form the indexer parsed.
    (root / "m.py").write_bytes(
        '# -*- coding: latin-1 -*-\ns = "é"; f()\n'.encode("latin-1")
    )
    assert cols.at("m.py", 2, len('s = "é"; '.encode())) == len('s = "é"; ')
