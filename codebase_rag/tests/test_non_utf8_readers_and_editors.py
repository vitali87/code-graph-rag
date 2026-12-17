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

from codebase_rag import constants as cs
from codebase_rag.editing.rename import RenameRefused, rename
from codebase_rag.graph_query import QueryFn
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.mcp.tools import _plain_function
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.test_rename_op import RecordedGraph, _index
from codebase_rag.tools.ast_grep_service import AstGrepService
from codebase_rag.tools.file_editor import FileEditor
from codebase_rag.tools.file_reader import FileReader
from codebase_rag.tools.structural_editor import create_structural_editor_tool
from codebase_rag.types_defs import PropertyValue, ResultRow
from codebase_rag.utils.source_extraction import (
    extract_source_lines,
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
