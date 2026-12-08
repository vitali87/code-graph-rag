"""Non-UTF-8 source files across readers, editors, and ast-grep (#3334, #3152).

Two gaps remained after #2445 (PEP 263 indexing), #2901 (rename/reader support
for PEP 263), and #3153 (UTF-16/UTF-32 BOM support):

* Issue #3334: `FileEditor` (`surgical_replace_code`, `edit_file`,
  `apply_patch_to_file`, `get_function_source_code`) and `AstGrepService`
  (`structural_search`, `structural_replace`) still read and wrote UTF-8.
  A PEP 263 Latin-1 Python file failed surgical replace with "Target code not
  found", was silently skipped by ast-grep, and an unhonourable Python
  declaration was not refused with a message naming the file and encoding.
* Issue #3152: Non-Python source files with legacy bytes (Latin-1/cp1252
  comments or strings, e.g. `legacy.c`, `p/Legacy.java`, or a single stray byte
  at the end of a large C file) were indexed but unreadable: `graph definition`
  returned `source=None`, `context` returned empty slices, `get_code_snippet`
  failed with an ERROR traceback, and `read_file` called them binary.
"""

from __future__ import annotations

import codecs
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag.context_slice import context
from codebase_rag.editing.patcher import Patcher, PatcherError
from codebase_rag.editing.rename import RenameRefused, rename
from codebase_rag.editing.transaction import TransactionConflict, TransactionError
from codebase_rag.graph_query import QueryFn, definition
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.mcp.tools import MCPToolsRegistry, _plain_function
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.test_rename_op import RecordedGraph, _index
from codebase_rag.tools.ast_grep_service import AstGrepService
from codebase_rag.tools.code_retrieval import CodeRetriever
from codebase_rag.tools.file_editor import FileEditor, create_file_editor_tool
from codebase_rag.tools.file_reader import FileReader
from codebase_rag.tools.structural_editor import create_structural_editor_tool
from codebase_rag.tools.structural_search import create_structural_search_tool
from codebase_rag.types_defs import PropertyValue, ResultRow
from codebase_rag.utils.source_encoding import decode_python_source, source_codec
from codebase_rag.utils.source_extraction import (
    extract_source_lines,
    read_source_lines,
)
from evals.cgr_graph import _StatefulIngestor

_CALC_LATIN1 = (
    b"# -*- coding: latin-1 -*-\n"
    b'"""M\xf3dulo de c\xe1lculo."""\n'
    b"\n\n"
    b"def precio(x):\n"
    b"    return x * 2\n"
    b"\n\n"
    b"def total():\n"
    b'    return precio(3), "se\xf1or"\n'
)

_LEGACY_C = (
    b"/* \xff\xfe broken bytes \xe9 */\n"
    b"int helper(void) { return 1; }\n"
    b"int use(void) { return helper(); }\n"
)

_LEGACY_JAVA_CP1252 = (
    "package p;\n"
    "\n"
    "// \u201cquoted\u201d comment\n"
    "public class Legacy {\n"
    '    static String helper() { return "caf\u00e9"; }\n'
    "    static String use() { return helper(); }\n"
    "}\n"
).encode("cp1252")

_RETEST_C = (
    b"int test_status(void) {\n"
    b"    return 0;\n"
    b"}\n" + b"\n" * 40 + b'const char *note = "f\xf6o";\n'
)

_WIDE_CS = (
    "namespace Acme\n{\n    public static class Util\n    {\n"
    "        public static int Helper() => 1;\n"
    "        public static int Use() => Helper();\n    }\n}\n"
)


def _as_query_fn(store: RecordedGraph | _StatefulIngestor) -> QueryFn:
    def _fetch(
        query: str, params: Mapping[str, PropertyValue] | None = None
    ) -> list[ResultRow]:
        return store.fetch_all(query, dict(params) if params is not None else None)

    return _fetch


def _index_stateful(
    root: Path, files: dict[str, bytes], project: str = "enc"
) -> _StatefulIngestor:
    for rel, payload in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=project,
    ).run(force=True)
    return store


# --- Issue #3334: PEP 263 & wide-BOM FileEditor / Patcher / ast-grep ---------


class TestPep263FileEditor:
    def test_surgical_replace_edits_and_preserves_latin1_bytes(
        self, tmp_path: Path
    ) -> None:
        calc = tmp_path / "calc.py"
        calc.write_bytes(_CALC_LATIN1)
        editor = FileEditor(str(tmp_path))

        res = editor.apply_code_block("calc.py", "return x * 2", "return x * 5")
        assert res.success, res.error_message

        data = calc.read_bytes()
        assert b"M\xf3dulo de c\xe1lculo" in data
        assert b'"se\xf1or"' in data
        assert "ó".encode() not in data
        assert b"return x * 5" in data
        compile(data, "calc.py", "exec")

    def test_surgical_replace_on_line_with_non_ascii_text(self, tmp_path: Path) -> None:
        calc = tmp_path / "calc.py"
        calc.write_bytes(_CALC_LATIN1)
        editor = FileEditor(str(tmp_path))

        res = editor.apply_code_block(
            "calc.py", 'return precio(3), "señor"', 'return precio(3), "señora"'
        )
        assert res.success, res.error_message
        data = calc.read_bytes()
        assert b'"se\xf1ora"' in data
        assert "ñ".encode() not in data
        compile(data, "calc.py", "exec")

    def test_surgical_replace_refuses_unencodable_replacement_naming_file_and_codec(
        self, tmp_path: Path
    ) -> None:
        calc = tmp_path / "calc.py"
        calc.write_bytes(_CALC_LATIN1)
        editor = FileEditor(str(tmp_path))

        res = editor.apply_code_block("calc.py", "return x * 2", 'return x * 2  # "€"')
        assert not res.success
        assert res.error_message is not None
        assert "calc.py" in res.error_message
        assert "latin-1" in res.error_message
        assert "Target code not found" not in res.error_message
        assert calc.read_bytes() == _CALC_LATIN1

    @pytest.mark.parametrize(
        ("payload", "expected_codec"),
        [
            pytest.param(
                b"# -*- coding: no-such-codec -*-\ndef f():\n    return 1\n",
                "no-such-codec",
                id="unknown-codec",
            ),
            pytest.param(
                b"# -*- coding: utf-16 -*-\ndef f():\n    return 1\n",
                "utf-16",
                id="non-ascii-codec",
            ),
            pytest.param(
                b"# -*- coding: ascii -*-\n# caf\xe9\ndef f():\n    return 1\n",
                "ascii",
                id="undecodable-for-declared",
            ),
            pytest.param(
                codecs.BOM_UTF8
                + b"# -*- coding: latin-1 -*-\ndef f():\n    return 1\n",
                "latin-1",
                id="bom-conflict",
            ),
            pytest.param(
                b"# caf\xe9\ndef f():\n    return 1\n",
                "utf-8",
                id="undeclared-non-utf8",
            ),
        ],
    )
    def test_surgical_replace_refuses_unhonourable_python_encoding(
        self, tmp_path: Path, payload: bytes, expected_codec: str
    ) -> None:
        bad = tmp_path / "bad.py"
        bad.write_bytes(payload)
        editor = FileEditor(str(tmp_path))

        res = editor.apply_code_block("bad.py", "return 1", "return 2")
        assert not res.success
        assert res.error_message is not None
        assert "bad.py" in res.error_message
        assert expected_codec in res.error_message
        assert "Target code not found" not in res.error_message
        assert bad.read_bytes() == payload

    @pytest.mark.asyncio
    async def test_mcp_surgical_replace_returns_tool_failure_on_bad_encoding(
        self, tmp_path: Path
    ) -> None:
        bad = tmp_path / "bad.py"
        bad.write_bytes(b"# -*- coding: no-such-codec -*-\ndef f():\n    return 1\n")
        tool = _plain_function(create_file_editor_tool(FileEditor(str(tmp_path))))
        out = await tool(
            file_path="bad.py", target_code="return 1", replacement_code="return 2"
        )
        assert "bad.py" in out
        assert "no-such-codec" in out

    @pytest.mark.asyncio
    async def test_edit_file_preserves_declared_latin1_and_wide_bom(
        self, tmp_path: Path
    ) -> None:
        calc = tmp_path / "calc.py"
        calc.write_bytes(_CALC_LATIN1)
        wide = tmp_path / "Wide.cs"
        wide.write_bytes(codecs.BOM_UTF16_BE + _WIDE_CS.encode("utf-16-be"))
        editor = FileEditor(str(tmp_path))

        updated_py = (
            '# -*- coding: latin-1 -*-\ndef precio(x):\n    return "señor", x\n'
        )
        res_py = await editor.edit_file("calc.py", updated_py)
        assert res_py.success, res_py.error_message
        assert calc.read_bytes() == updated_py.encode("latin-1")

        updated_cs = _WIDE_CS.replace("=> 1;", "=> 2;")
        res_cs = await editor.edit_file("Wide.cs", updated_cs)
        assert res_cs.success, res_cs.error_message
        assert wide.read_bytes() == codecs.BOM_UTF16_BE + updated_cs.encode("utf-16-be")

    def test_surgical_replace_preserves_utf16_bom_and_byte_order(
        self, tmp_path: Path
    ) -> None:
        wide = tmp_path / "Wide.cs"
        raw = codecs.BOM_UTF16_BE + _WIDE_CS.encode("utf-16-be")
        wide.write_bytes(raw)
        editor = FileEditor(str(tmp_path))

        res = editor.apply_code_block("Wide.cs", "Helper() => 1;", "Helper() => 42;")
        assert res.success, res.error_message
        assert wide.read_bytes() == codecs.BOM_UTF16_BE + _WIDE_CS.replace(
            "Helper() => 1;", "Helper() => 42;"
        ).encode("utf-16-be")

    def test_get_function_source_code_decodes_pep263_python(
        self, tmp_path: Path
    ) -> None:
        menu = tmp_path / "menu.py"
        menu.write_bytes(
            b"# -*- coding: latin-1 -*-\ndef caf\xe9(x):\n    return x * 2\n"
        )
        editor = FileEditor(str(tmp_path))
        src = editor.get_function_source_code(str(menu), "café")
        assert src == "def café(x):\n    return x * 2"


class TestPep263RenameRefusal:
    @pytest.mark.parametrize(
        ("payload", "expected_codec"),
        [
            pytest.param(
                b"# -*- coding: no-such-codec -*-\ndef target():\n    return 1\n",
                "no-such-codec",
                id="unknown-codec",
            ),
            pytest.param(
                b"# -*- coding: ascii -*-\n# caf\xe9\ndef target():\n    return 1\n",
                "ascii",
                id="undecodable-for-declared",
            ),
        ],
    )
    def test_rename_refuses_unhonourable_python_declaration(
        self,
        temp_repo: Path,
        mock_ingestor: MagicMock,
        payload: bytes,
        expected_codec: str,
    ) -> None:
        bad = temp_repo / "bad.py"
        bad.write_bytes(payload)
        graph: RecordedGraph = _index(temp_repo, mock_ingestor)
        query_fn = _as_query_fn(graph)
        target_qn = f"{graph.project}.bad.target"
        with pytest.raises(RenameRefused) as exc_info:
            rename(
                temp_repo,
                query_fn,
                graph.project,
                target_qn,
                "renamed",
                dry_run=True,
            )
        msg = str(exc_info.value)
        assert "bad.py" in msg
        assert expected_codec in msg
        assert bad.read_bytes() == payload


class TestAstGrepNonUtf8:
    @pytest.fixture(autouse=True)
    def _require_ast_grep(self) -> None:
        pytest.importorskip("ast_grep_py")

    def test_search_and_replace_honor_pep263_latin1(self, tmp_path: Path) -> None:
        calc = tmp_path / "calc.py"
        calc.write_bytes(_CALC_LATIN1)
        svc = AstGrepService(str(tmp_path))

        matches = svc.search("precio($A)", language="python")
        assert len(matches) == 1
        assert matches[0]["file"] == "calc.py"
        assert matches[0]["text"] == "precio(3)"

        dry = svc.replace("x * 2", "x * 5", language="python", dry_run=True)
        assert len(dry) == 1
        assert dry[0]["applied"] is False
        assert "+    return x * 5" in dry[0]["diff"]
        assert calc.read_bytes() == _CALC_LATIN1

        applied = svc.replace("x * 2", "x * 5", language="python", dry_run=False)
        assert len(applied) == 1
        assert applied[0]["applied"] is True
        data = calc.read_bytes()
        assert b"M\xf3dulo de c\xe1lculo" in data
        assert b'"se\xf1or"' in data
        assert "ó".encode() not in data
        assert b"return x * 5" in data
        compile(data, "calc.py", "exec")

    @pytest.mark.asyncio
    async def test_replace_tool_refuses_unencodable_rewrite_without_writing_any_file(
        self, tmp_path: Path
    ) -> None:
        first = tmp_path / "a_plain.py"
        first.write_text("def ok(x):\n    return x * 2\n", encoding="utf-8")
        calc = tmp_path / "z_calc.py"
        calc.write_bytes(_CALC_LATIN1)

        tool = _plain_function(
            create_structural_editor_tool(AstGrepService(str(tmp_path)))
        )
        out = await tool(
            pattern="x * 2", rewrite='x * 2  # "€"', language="python", dry_run=False
        )
        assert "z_calc.py" in out
        assert "latin-1" in out
        # Two-phase write: neither file was modified.
        assert first.read_text(encoding="utf-8") == "def ok(x):\n    return x * 2\n"
        assert calc.read_bytes() == _CALC_LATIN1

    @pytest.mark.asyncio
    async def test_tools_report_skipped_undecodable_python_files(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "broken.py").write_bytes(
            b"# -*- coding: no-such-codec -*-\ndef f(x):\n    return x * 2\n"
        )
        svc = AstGrepService(str(tmp_path))
        search_tool = _plain_function(create_structural_search_tool(svc))
        editor_tool = _plain_function(create_structural_editor_tool(svc))

        search_out = await search_tool(pattern="x * 2", language="python")
        assert cs.AST_GREP_SKIPPED_HEADER in search_out
        assert "broken.py" in search_out
        assert "no-such-codec" in search_out

        replace_out = await editor_tool(
            pattern="x * 2", rewrite="x * 3", language="python", dry_run=True
        )
        assert cs.AST_GREP_SKIPPED_HEADER in replace_out
        assert "broken.py" in replace_out
        assert "no-such-codec" in replace_out

    def test_search_and_replace_preserve_utf16_bom(self, tmp_path: Path) -> None:
        wide = tmp_path / "Wide.cs"
        wide.write_bytes(_WIDE_CS.encode("utf-16"))
        svc = AstGrepService(str(tmp_path))

        matches = svc.search("Helper()", language="csharp")
        assert len(matches) == 1
        assert matches[0]["file"] == "Wide.cs"

        changes = svc.replace("Helper()", "Assist()", language="csharp", dry_run=False)
        assert len(changes) == 1
        assert wide.read_bytes() == _WIDE_CS.replace(
            "=> Helper();", "=> Assist();"
        ).encode("utf-16")

    def test_replace_preserves_non_utf8_bytes_in_c_file(self, tmp_path: Path) -> None:
        legacy = tmp_path / "legacy.c"
        legacy.write_bytes(_LEGACY_C)
        svc = AstGrepService(str(tmp_path))

        matches = svc.search("helper()", language="c")
        assert len(matches) == 1
        assert matches[0]["file"] == "legacy.c"

        changes = svc.replace("return 1;", "return 2;", language="c", dry_run=False)
        assert len(changes) == 1
        assert legacy.read_bytes() == _LEGACY_C.replace(b"return 1;", b"return 2;")


# --- Issue #3152: Non-UTF-8 non-Python readers and lossless edits ------------


class TestLegacyNonUtf8Readers:
    def test_extract_source_lines_reads_legacy_c_java_and_retest(
        self, tmp_path: Path
    ) -> None:
        legacy_c = tmp_path / "legacy.c"
        legacy_c.write_bytes(_LEGACY_C)
        legacy_java = tmp_path / "p" / "Legacy.java"
        legacy_java.parent.mkdir(parents=True)
        legacy_java.write_bytes(_LEGACY_JAVA_CP1252)
        retest_c = tmp_path / "retest.c"
        retest_c.write_bytes(_RETEST_C)
        uni_py = tmp_path / "uni.py"
        uni_py.write_text(
            "def helper():\n    return 'café'\n", encoding="utf-8", newline="\n"
        )

        assert extract_source_lines(legacy_c, 2, 2) == "int helper(void) { return 1; }"
        java_src = extract_source_lines(legacy_java, 5, 5)
        assert java_src is not None
        assert "static String helper()" in java_src
        # Valid Unicode (no lone surrogates), safe for UTF-8 / JSON serialization.
        java_src.encode("utf-8")
        assert (
            extract_source_lines(retest_c, 1, 3)
            == "int test_status(void) {\n    return 0;\n}"
        )
        assert extract_source_lines(uni_py, 1, 2) == "def helper():\n    return 'café'"

    def test_graph_definition_and_context_work_on_legacy_c_and_java(
        self, tmp_path: Path
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.C not in parsers:
            pytest.skip("C parser not available")
        files: dict[str, bytes] = {
            "legacy.c": _LEGACY_C,
            "uni.py": "def helper():\n    return 'café'\n".encode(),
        }
        has_java = cs.SupportedLanguage.JAVA in parsers
        if has_java:
            files["p/Legacy.java"] = _LEGACY_JAVA_CP1252

        store = _index_stateful(tmp_path, files, project="enc")
        fetch = _as_query_fn(store)

        c_def = definition(fetch, "enc", "enc.legacy.helper", tmp_path)
        assert c_def is not None
        assert c_def["source"] == "int helper(void) { return 1; }"

        c_ctx = context(fetch, "enc", "enc.legacy.use", 4000, tmp_path)
        assert c_ctx["used_tokens"] > 0
        assert c_ctx["pieces"]

        if has_java:
            j_def = definition(fetch, "enc", "enc.p.Legacy.Legacy.helper()", tmp_path)
            assert j_def is not None
            assert j_def["source"] is not None
            assert "static String helper()" in j_def["source"]

            j_ctx = context(fetch, "enc", "enc.p.Legacy.Legacy.use()", 4000, tmp_path)
            assert j_ctx["used_tokens"] > 0
            assert j_ctx["pieces"]

    @pytest.mark.asyncio
    async def test_code_retriever_reads_legacy_files_and_warns_without_traceback_on_bad_py(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "legacy.c").write_bytes(_LEGACY_C)
        (tmp_path / "p").mkdir()
        (tmp_path / "p" / "Legacy.java").write_bytes(_LEGACY_JAVA_CP1252)
        (tmp_path / "retest.c").write_bytes(_RETEST_C)
        (tmp_path / "bad.py").write_bytes(b"def f():\n    return 'caf\xe9'\n")

        ingestor = MagicMock()
        retriever = CodeRetriever(str(tmp_path), ingestor)

        ingestor.fetch_all.return_value = [
            {"path": "legacy.c", "start": 2, "end": 2, "name": "helper"}
        ]
        c_snip = await retriever.find_code_snippet("enc.legacy.helper")
        assert c_snip.found, c_snip.error_message
        assert c_snip.source_code == "int helper(void) { return 1; }\n"

        ingestor.fetch_all.return_value = [
            {"path": "p/Legacy.java", "start": 5, "end": 5, "name": "helper"}
        ]
        j_snip = await retriever.find_code_snippet("enc.p.Legacy.Legacy.helper()")
        assert j_snip.found, j_snip.error_message
        assert "static String helper()" in j_snip.source_code
        j_snip.source_code.encode("utf-8")

        ingestor.fetch_all.return_value = [
            {"path": "retest.c", "start": 1, "end": 3, "name": "test_status"}
        ]
        r_snip = await retriever.find_code_snippet("enc.retest.test_status")
        assert r_snip.found, r_snip.error_message
        assert "int test_status(void)" in r_snip.source_code

        # Undeclared non-UTF-8 Python fails with a WARNING and no ERROR traceback.
        records: list[tuple[str, str]] = []
        sink = logger.add(
            lambda m: records.append((m.record["level"].name, m.record["message"])),
            level="WARNING",
        )
        try:
            ingestor.fetch_all.return_value = [
                {"path": "bad.py", "start": 1, "end": 2, "name": "f"}
            ]
            bad_snip = await retriever.find_code_snippet("enc.bad.f")
        finally:
            logger.remove(sink)
        assert not bad_snip.found
        assert bad_snip.file_path == "bad.py"
        assert any(level == "WARNING" and "bad.py" in msg for level, msg in records)
        assert not any(level == "ERROR" for level, _msg in records)

    @pytest.mark.asyncio
    async def test_file_reader_reads_legacy_text_and_still_rejects_binary_and_bad_py(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "legacy.c").write_bytes(_LEGACY_C)
        (tmp_path / "p").mkdir()
        (tmp_path / "p" / "Legacy.java").write_bytes(_LEGACY_JAVA_CP1252)
        (tmp_path / "blob.dat").write_bytes(b"\x89DATA\x00\x01\xff\xfe")
        (tmp_path / "bad.py").write_bytes(b"# -*- coding: no-such-codec -*-\nx = 1\n")
        reader = FileReader(str(tmp_path))

        c_res = await reader.read_file("legacy.c")
        assert c_res.error_message is None, c_res.error_message
        assert c_res.content is not None
        assert "int helper(void) { return 1; }" in c_res.content
        c_res.content.encode("utf-8")

        j_res = await reader.read_file("p/Legacy.java")
        assert j_res.error_message is None, j_res.error_message
        assert j_res.content is not None
        assert "public class Legacy" in j_res.content
        j_res.content.encode("utf-8")

        # Real binary file containing NUL bytes is still refused as binary.
        bin_res = await reader.read_file("blob.dat")
        assert bin_res.content is None
        assert bin_res.error_message is not None
        assert "binary" in bin_res.error_message.lower()

        # Bad PEP 263 declaration names the file and codec rather than calling it binary.
        bad_py = await reader.read_file("bad.py")
        assert bad_py.content is None
        assert bad_py.error_message is not None
        assert "bad.py" in bad_py.error_message
        assert "no-such-codec" in bad_py.error_message
        assert "binary" not in bad_py.error_message.lower()

    def test_surgical_replace_and_rename_roundtrip_untouched_legacy_c_bytes(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.C not in parsers:
            pytest.skip("C parser not available")
        legacy = temp_repo / "legacy.c"
        legacy.write_bytes(_LEGACY_C)

        # Surgical edit preserves exact invalid UTF-8 bytes in line 1 comment.
        editor = FileEditor(str(temp_repo))
        res = editor.apply_code_block("legacy.c", "return 1;", "return 2;")
        assert res.success, res.error_message
        expected_after_surgical = _LEGACY_C.replace(b"return 1;", b"return 2;")
        assert legacy.read_bytes() == expected_after_surgical

        # Rename updates `helper` -> `assist` and still preserves line 1 verbatim.
        graph = _index(temp_repo, mock_ingestor)
        rename(
            temp_repo,
            _as_query_fn(graph),
            graph.project,
            f"{graph.project}.legacy.helper",
            "assist",
            dry_run=False,
        )
        assert legacy.read_bytes() == expected_after_surgical.replace(
            b"helper", b"assist"
        )

    @pytest.mark.asyncio
    async def test_mcp_surgical_replace_works_on_latin1_calc_py(
        self, tmp_path: Path
    ) -> None:
        calc = tmp_path / "calc.py"
        calc.write_bytes(_CALC_LATIN1)
        registry = MCPToolsRegistry(
            project_root=str(tmp_path), ingestor=MagicMock(), cypher_gen=MagicMock()
        )
        out = await registry.surgical_replace_code(
            file_path="calc.py",
            target_code="return x * 2",
            replacement_code="return x * 5",
        )
        assert out.startswith(cs.MSG_SURGICAL_SUCCESS.format(path="calc.py")), out
        assert calc.read_bytes() == _CALC_LATIN1.replace(
            b"return x * 2", b"return x * 5"
        )


class TestEncodingReviewRegressions:
    def test_surgical_replace_changing_or_removing_coding_cookie_reencodes(
        self, tmp_path: Path
    ) -> None:
        calc = tmp_path / "calc.py"
        calc.write_bytes(_CALC_LATIN1)
        editor = FileEditor(str(tmp_path))

        # Switching coding: latin-1 -> coding: utf-8 re-encodes accented text as UTF-8.
        res = editor.apply_code_block(
            "calc.py",
            "# -*- coding: latin-1 -*-",
            "# -*- coding: utf-8 -*-",
        )
        assert res.success, res.error_message
        utf8_bytes = calc.read_bytes()
        decoded = utf8_bytes.decode("utf-8")
        assert "Módulo de cálculo" in decoded
        assert "señor" in decoded
        assert compile(utf8_bytes, "calc.py", "exec") is not None

        # Removing the coding cookie also writes valid UTF-8.
        calc.write_bytes(_CALC_LATIN1)
        removed = editor.apply_code_block(
            "calc.py",
            "# -*- coding: latin-1 -*-\n",
            "",
        )
        assert removed.success, removed.error_message
        no_cookie_bytes = calc.read_bytes()
        assert "Módulo de cálculo" in no_cookie_bytes.decode("utf-8")
        assert compile(no_cookie_bytes, "calc.py", "exec") is not None

        # Switching to an unencodable or unknown codec refuses without writing.
        calc.write_bytes(_CALC_LATIN1)
        unencodable = editor.apply_code_block(
            "calc.py",
            "# -*- coding: latin-1 -*-",
            "# -*- coding: ascii -*-",
        )
        assert not unencodable.success
        assert unencodable.error_message is not None
        assert "ascii" in unencodable.error_message
        assert calc.read_bytes() == _CALC_LATIN1

        unknown = editor.apply_code_block(
            "calc.py",
            "# -*- coding: latin-1 -*-",
            "# -*- coding: no-such-codec -*-",
        )
        assert not unknown.success
        assert unknown.error_message is not None
        assert "no-such-codec" in unknown.error_message
        assert calc.read_bytes() == _CALC_LATIN1

    @pytest.mark.asyncio
    async def test_code_retriever_preserves_physical_line_boundaries(
        self, tmp_path: Path
    ) -> None:
        src = (
            "# page\fmarker\n"
            "def first():\n"
            "    return 1\n"
            "# sep\u2028inline\n"
            "def second():\n"
            "    return 2\n"
        )
        store = _index_stateful(tmp_path, {"mod.py": src.encode("utf-8")}, "phys")
        lines = read_source_lines(tmp_path / "mod.py")
        assert len(lines) == 6
        assert lines[0] == "# page\fmarker\n"
        assert lines[3] == "# sep\u2028inline\n"

        fetch = _as_query_fn(store)
        first_def = definition(fetch, "phys", "phys.mod.first", tmp_path)
        assert first_def is not None
        assert first_def["start_line"] == 2
        assert first_def["end_line"] == 3
        assert first_def["source"] == "def first():\n    return 1"

        second_def = definition(fetch, "phys", "phys.mod.second", tmp_path)
        assert second_def is not None
        assert second_def["start_line"] == 5
        assert second_def["end_line"] == 6
        assert second_def["source"] == "def second():\n    return 2"

        ingestor = MagicMock()
        retriever = CodeRetriever(str(tmp_path), ingestor)

        ingestor.fetch_all.return_value = [
            {
                "path": "mod.py",
                "start": first_def["start_line"],
                "end": first_def["end_line"],
                "name": "first",
            }
        ]
        first = await retriever.find_code_snippet("phys.mod.first")
        assert first.found, first.error_message
        assert first.source_code == "def first():\n    return 1\n"

        ingestor.fetch_all.return_value = [
            {
                "path": "mod.py",
                "start": second_def["start_line"],
                "end": second_def["end_line"],
                "name": "second",
            }
        ]
        second = await retriever.find_code_snippet("phys.mod.second")
        assert second.found, second.error_message
        assert second.source_code == "def second():\n    return 2\n"

    def test_ast_grep_replace_refuses_file_modified_during_scan(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        first = tmp_path / "a.py"
        second = tmp_path / "b.py"
        first.write_text("x = old(1)\n", encoding="utf-8", newline="\n")
        second.write_text("y = old(2)\n", encoding="utf-8", newline="\n")

        svc = AstGrepService(str(tmp_path))
        original_read = AstGrepService._read_with_codec
        concurrent_save = b"x = saved_by_user(1)\n"

        def _mutating_read(
            path: Path, rel: str, skipped: list[str] | None = None
        ) -> tuple[str, str, bytes] | None:
            if rel == "b.py":
                first.write_bytes(concurrent_save)
            return original_read(path, rel, skipped)

        monkeypatch.setattr(
            AstGrepService, "_read_with_codec", staticmethod(_mutating_read)
        )
        with pytest.raises(TransactionConflict, match=r"a\.py"):
            svc.replace("old($A)", "new($A)", language="python", dry_run=False)
        assert first.read_bytes() == concurrent_save
        assert second.read_text(encoding="utf-8") == "y = old(2)\n"

    def test_ast_grep_replace_preserves_existing_dot_tmp_sibling(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "foo.py"
        sibling = tmp_path / "foo.py.tmp"
        target.write_text("x = old(1)\n", encoding="utf-8")
        sibling.write_text("unsaved editor backup\n", encoding="utf-8")

        svc = AstGrepService(str(tmp_path))
        changes = svc.replace("old($A)", "new($A)", language="python", dry_run=False)
        assert len(changes) == 1
        assert target.read_text(encoding="utf-8") == "x = new(1)\n"
        assert sibling.read_text(encoding="utf-8") == "unsaved editor backup\n"

    def test_ast_grep_replace_refuses_git_internal_files_even_if_unignored(
        self, tmp_path: Path
    ) -> None:
        hook_dir = tmp_path / ".git" / "hooks"
        hook_dir.mkdir(parents=True)
        hook = hook_dir / "pre_commit.py"
        hook.write_text("x = old(1)\n", encoding="utf-8")
        (tmp_path / ".cgrignore").write_text("!.git/hooks/*.py\n", encoding="utf-8")

        svc = AstGrepService(str(tmp_path))
        with pytest.raises(TransactionError, match=r"\.git"):
            svc.replace("old($A)", "new($A)", language="python", dry_run=False)
        assert hook.read_text(encoding="utf-8") == "x = old(1)\n"

    @pytest.mark.asyncio
    async def test_python_normalized_coding_cookies_read_and_edit(
        self, tmp_path: Path
    ) -> None:
        utf8_unix = tmp_path / "unix.py"
        utf8_unix.write_bytes(
            '# -*- coding: utf-8-unix -*-\ndef greet():\n    return "café"\n'.encode()
        )
        bom_unix = tmp_path / "bom_unix.py"
        bom_unix.write_bytes(
            codecs.BOM_UTF8
            + b'# -*- coding: utf-8-unix -*-\ndef hello():\n    return "ok"\n'
        )
        latin1_unix = tmp_path / "latin_unix.py"
        latin1_unix.write_bytes(
            b'# -*- coding: latin-1-unix -*-\ndef calc():\n    return "caf\xe9"\n'
        )

        reader = FileReader(str(tmp_path))
        r1 = await reader.read_file("unix.py")
        assert r1.error_message is None
        assert r1.content is not None
        assert "café" in r1.content

        r2 = await reader.read_file("bom_unix.py")
        assert r2.error_message is None
        assert r2.content is not None
        assert "hello" in r2.content

        r3 = await reader.read_file("latin_unix.py")
        assert r3.error_message is None
        assert r3.content is not None
        assert "café" in r3.content

        editor = FileEditor(str(tmp_path))
        e1 = editor.apply_code_block("unix.py", 'return "café"', 'return "café!"')
        assert e1.success, e1.error_message
        assert "café!".encode() in utf8_unix.read_bytes()

        e3 = editor.apply_code_block("latin_unix.py", 'return "café"', 'return "señor"')
        assert e3.success, e3.error_message
        assert b'"se\xf1or"' in latin1_unix.read_bytes()

        patcher = Patcher(tmp_path)
        patcher.replace_identifier_at("unix.py", 2, 4, "greet", "salute")
        patched = patcher.apply()
        assert b"def salute():" in patched["unix.py"].content

    @pytest.mark.asyncio
    async def test_raw_unicode_escape_non_roundtrip_is_refused_for_edits(
        self, tmp_path: Path
    ) -> None:
        raw_py = tmp_path / "escape.py"
        original = b'# coding: raw_unicode_escape\nx = "\\u005cU0000000a"\ny = 1\n'
        raw_py.write_bytes(original)

        editor = FileEditor(str(tmp_path))
        surgical = editor.apply_code_block("escape.py", "y = 1", "y = 2")
        assert not surgical.success
        assert surgical.error_message is not None
        assert "escape.py" in surgical.error_message
        assert "raw_unicode_escape" in surgical.error_message
        assert raw_py.read_bytes() == original

        full = await editor.edit_file(
            "escape.py",
            '# coding: raw_unicode_escape\nx = "\\U0000000a"\ny = 2\n',
        )
        assert not full.success
        assert full.error_message is not None
        assert "escape.py" in full.error_message
        assert "raw_unicode_escape" in full.error_message
        assert raw_py.read_bytes() == original

        patcher = Patcher(tmp_path)
        with pytest.raises(PatcherError, match="raw_unicode_escape"):
            patcher.replace_identifier_at("escape.py", 3, 0, "y", "z")
        assert raw_py.read_bytes() == original

    @pytest.mark.asyncio
    async def test_legacy_surgical_edit_matches_reader_display_and_preserves_bytes(
        self, tmp_path: Path
    ) -> None:
        legacy = tmp_path / "legacy.c"
        legacy.write_bytes(
            b"/* caf\xe9 */\n"
            b"/* bad \xf0\x90\x80 seq */\n"
            b"int calc(void) {\n    return 1;\n}\n"
        )
        reader = FileReader(str(tmp_path))
        read_res = await reader.read_file("legacy.c")
        assert read_res.error_message is None
        assert read_res.content is not None
        assert "/* caf\ufffd */" in read_res.content

        editor = FileEditor(str(tmp_path))
        target = (
            "/* caf\ufffd */\n/* bad \ufffd seq */\nint calc(void) {\n    return 1;\n}"
        )
        replacement = (
            "/* caf\ufffd */\n/* bad \ufffd seq */\nint calc(void) {\n    return 2;\n}"
        )
        res = editor.apply_code_block("legacy.c", target, replacement)
        assert res.success, res.error_message
        data = legacy.read_bytes()
        assert data == (
            b"/* caf\xe9 */\n"
            b"/* bad \xf0\x90\x80 seq */\n"
            b"int calc(void) {\n    return 2;\n}\n"
        )
        assert b"\xef\xbf\xbd" not in data

        # Ambiguous display targets (distinct legacy bytes displayed identically) refuse.
        ambig = tmp_path / "ambig.c"
        ambig_raw = b"/* caf\xe9 */\nint a = 1;\n/* caf\xe8 */\nint a = 1;\n"
        ambig.write_bytes(ambig_raw)
        ambig_res = editor.apply_code_block(
            "ambig.c",
            "/* caf\ufffd */\nint a = 1;",
            "/* caf\ufffd */\nint a = 2;",
        )
        assert not ambig_res.success
        assert ambig_res.error_message is not None
        assert "2" in ambig_res.error_message
        assert ambig.read_bytes() == ambig_raw

        # Introducing a new U+FFFD on a modified line refuses instead of writing EF BF BD.
        bad_res = editor.apply_code_block(
            "legacy.c",
            "/* caf\ufffd */",
            "/* new \ufffd */",
        )
        assert not bad_res.success
        assert bad_res.error_message is not None
        assert "legacy.c" in bad_res.error_message
        assert b"\xef\xbf\xbd" not in legacy.read_bytes()

    @pytest.mark.asyncio
    async def test_legacy_full_file_edit_preserves_bytes_and_refuses_lossy_writes(
        self, tmp_path: Path
    ) -> None:
        legacy = tmp_path / "legacy.c"
        legacy.write_bytes(b"/* caf\xe9 */\nint f(void) { return 1; }\n")
        reader = FileReader(str(tmp_path))
        read_res = await reader.read_file("legacy.c")
        assert read_res.content is not None

        editor = FileEditor(str(tmp_path))
        updated_text = read_res.content.replace("return 1;", "return 2;")
        res = await editor.edit_file("legacy.c", updated_text)
        assert res.success, res.error_message
        assert legacy.read_bytes() == b"/* caf\xe9 */\nint f(void) { return 2; }\n"

        # Editing the legacy comment line while leaving U+FFFD in it must refuse.
        lossy = await editor.edit_file(
            "legacy.c", "/* changed \ufffd */\nint f(void) { return 2; }\n"
        )
        assert not lossy.success
        assert lossy.error_message is not None
        assert "legacy.c" in lossy.error_message
        assert legacy.read_bytes() == b"/* caf\xe9 */\nint f(void) { return 2; }\n"

        # Deleting one of two distinct legacy lines that display identically is ambiguous.
        ambig = tmp_path / "two.c"
        ambig_raw = b"/* \xe9 */\n/* \xe8 */\n"
        ambig.write_bytes(ambig_raw)
        ambig_res = await editor.edit_file("two.c", "/* \ufffd */\n")
        assert not ambig_res.success
        assert ambig_res.error_message is not None
        assert ambig.read_bytes() == ambig_raw

        # Explicitly replacing the comment with clean UTF-8 succeeds.
        clean = await editor.edit_file(
            "legacy.c", "/* cafe */\nint f(void) { return 3; }\n"
        )
        assert clean.success, clean.error_message
        assert legacy.read_bytes() == b"/* cafe */\nint f(void) { return 3; }\n"

    def test_ast_grep_rollback_does_not_overwrite_concurrent_save(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from codebase_rag.tools import ast_grep_service as ags

        first = tmp_path / "a.py"
        second = tmp_path / "b.py"
        first.write_text("x = old(1)\n", encoding="utf-8", newline="\n")
        second.write_text("y = old(2)\n", encoding="utf-8", newline="\n")

        real_atomic = ags._atomic_write_bytes
        concurrent_save = b"x = concurrent_editor_save(1)\n"
        written: list[str] = []

        def _failing_second_write(path: Path, content: bytes) -> None:
            if path.name == "a.py" and "a.py" not in written:
                real_atomic(path, content)
                written.append("a.py")
                return
            if path.name == "b.py":
                first.write_bytes(concurrent_save)
                raise OSError("disk full")
            real_atomic(path, content)

        monkeypatch.setattr(ags, "_atomic_write_bytes", _failing_second_write)
        svc = AstGrepService(str(tmp_path))
        with pytest.raises(TransactionConflict, match=r"a\.py"):
            svc.replace("old($A)", "new($A)", language="python", dry_run=False)
        assert first.read_bytes() == concurrent_save
        assert second.read_text(encoding="utf-8") == "y = old(2)\n"

    @pytest.mark.asyncio
    async def test_legacy_interior_ufeff_ambiguity_and_raw_unicode_escape_edge_cases(
        self, tmp_path: Path
    ) -> None:
        editor = FileEditor(str(tmp_path))

        # 1. Interior U+FEFF in a legacy file must not be treated as a BOM.
        feff = tmp_path / "feff.c"
        feff.write_bytes(b'/* caf\xe9 */\nconst char *s = "\xef\xbb\xbfold";\n')
        res = editor.apply_code_block("feff.c", "\ufeffold", "\ufeffnew")
        assert res.success, res.error_message
        assert feff.read_bytes() == (
            b'/* caf\xe9 */\nconst char *s = "\xef\xbb\xbfnew";\n'
        )

        # 2. Deleting one of two distinct-byte legacy lines after a shared prefix
        #    must refuse, while leaving both untouched preserves both bytes, and
        #    identical-byte duplicates remain editable.
        distinct = tmp_path / "distinct.c"
        distinct_raw = b"int x;\n/* \xe9 */\n/* \xe8 */\n"
        distinct.write_bytes(distinct_raw)
        del_one = await editor.edit_file("distinct.c", "int x;\n/* \ufffd */\n")
        assert not del_one.success
        assert distinct.read_bytes() == distinct_raw

        keep_both = await editor.edit_file(
            "distinct.c", "int y;\n/* \ufffd */\n/* \ufffd */\n"
        )
        assert keep_both.success, keep_both.error_message
        assert distinct.read_bytes() == b"int y;\n/* \xe9 */\n/* \xe8 */\n"

        same_dup = tmp_path / "same_dup.c"
        same_dup.write_bytes(b"int x;\n/* \xe9 */\n/* \xe9 */\n")
        del_same = await editor.edit_file("same_dup.c", "int x;\n/* \ufffd */\n")
        assert del_same.success, del_same.error_message
        assert same_dup.read_bytes() == b"int x;\n/* \xe9 */\n"

        # 3. Respelling `raw_unicode_escape` as `raw-unicode-escape` still enforces
        #    original-byte round-trip preservation.
        respell = tmp_path / "respell.py"
        respell_raw = b'# coding: raw_unicode_escape\nx = "\\u005cU0000000a"\ny = 1\n'
        respell.write_bytes(respell_raw)
        respell_res = await editor.edit_file(
            "respell.py",
            '# coding: raw-unicode-escape\nx = "\\U0000000a"\ny = 2\n',
        )
        assert not respell_res.success
        assert respell.read_bytes() == respell_raw

        # 4. Writing a `raw_unicode_escape` edit whose bytes decode differently
        #    than the requested text is refused before writing.
        output_rt = tmp_path / "output_rt.py"
        output_raw = b'# coding: raw_unicode_escape\nx = "ok"\n'
        output_rt.write_bytes(output_raw)
        bad_out = editor.apply_code_block("output_rt.py", 'x = "ok"', 'x = "\\u0022"')
        assert not bad_out.success
        assert bad_out.error_message is not None
        assert "raw_unicode_escape" in bad_out.error_message
        assert output_rt.read_bytes() == output_raw

    def test_ast_grep_rechecks_second_file_before_writing_and_rolls_back_first(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from codebase_rag.tools import ast_grep_service as ags

        first = tmp_path / "a.py"
        second = tmp_path / "b.py"
        first.write_text("x = old(1)\n", encoding="utf-8", newline="\n")
        second.write_text("y = old(2)\n", encoding="utf-8", newline="\n")

        real_atomic = ags._atomic_write_bytes
        concurrent_b = b"y = saved_externally(2)\n"

        def _mutate_b_after_a(path: Path, content: bytes) -> None:
            real_atomic(path, content)
            if path.name == "a.py" and content == b"x = new(1)\n":
                second.write_bytes(concurrent_b)

        monkeypatch.setattr(ags, "_atomic_write_bytes", _mutate_b_after_a)
        svc = AstGrepService(str(tmp_path))
        with pytest.raises(TransactionConflict, match=r"b\.py"):
            svc.replace("old($A)", "new($A)", language="python", dry_run=False)
        assert first.read_text(encoding="utf-8") == "x = old(1)\n"
        assert second.read_bytes() == concurrent_b

    def test_move_into_latin1_python_module_preserves_encoding(
        self, tmp_path: Path
    ) -> None:
        from codebase_rag.editing.move import Mover

        files = {
            "src_mod.py": (
                b"def helper(x: int) -> int:\n"
                b"    return x * 2\n\n"
                b"def caller(n: int) -> int:\n"
                b"    return helper(n) + 1\n"
            ),
            "dst_mod.py": (
                b"# -*- coding: latin-1 -*-\n"
                b'def precio() -> str:\n    return "caf\xe9"\n'
            ),
        }
        store = _index_stateful(tmp_path, files, "mvlat")
        mover = Mover(tmp_path, _as_query_fn(store), "mvlat")

        preview, _, _ = mover.plan("mvlat.src_mod.helper", "mvlat.dst_mod")
        assert "café" in preview.diff
        assert "cafÃ©" not in preview.diff

        report = mover.apply("mvlat.src_mod.helper", "mvlat.dst_mod")
        assert report.applied, report.message
        dst_raw = (tmp_path / "dst_mod.py").read_bytes()
        assert b'"caf\xe9"' in dst_raw
        assert b"def helper(x: int) -> int:" in dst_raw
        assert "from dst_mod import helper" in (tmp_path / "src_mod.py").read_text(
            encoding="utf-8"
        )

    def test_cr_only_blank_first_line_coding_cookie_decodes_latin1(
        self, tmp_path: Path
    ) -> None:
        raw = b"\r# -*- coding: latin-1 -*-\rVALUE = 'caf\xe9'\r"
        target = tmp_path / "cr_only.py"
        target.write_bytes(raw)
        assert source_codec(target) == "latin-1"
        assert (
            decode_python_source(raw, target)
            == "\r# -*- coding: latin-1 -*-\rVALUE = 'café'\r"
        )
