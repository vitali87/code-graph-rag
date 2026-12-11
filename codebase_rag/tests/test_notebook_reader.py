"""The notebook reader: code cells to aligned Python source (issue #2480)."""

from __future__ import annotations

import json

import pytest

from codebase_rag import constants as cs
from codebase_rag.parsers.notebook import (
    NotebookSkipped,
    NotebookSource,
    _Cursor,
    notebook_source_text,
    read_notebook,
)


def _nb(cells: list[dict], **metadata: object) -> bytes:
    document = {"cells": cells, "metadata": metadata, "nbformat": 4}
    return json.dumps(document, indent=1).encode()


def _code(source: list[str] | str, **extra: object) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "outputs": [],
        **extra,
        "source": source,
    }


def _read(data: bytes) -> NotebookSource:
    notebook = read_notebook(data)
    assert isinstance(notebook, NotebookSource), notebook
    return notebook


def _lines(notebook: NotebookSource) -> list[str]:
    return notebook.source.decode().split("\n")


def _file_line(data: bytes, fragment: str) -> int:
    encoded = json.dumps(fragment).encode()
    return next(
        number for number, line in enumerate(data.split(b"\n"), 1) if encoded in line
    )


def test_code_lines_align_map_back_and_preserve_escapes() -> None:
    data = _nb(
        [
            {"cell_type": "markdown", "metadata": {}, "source": ["# title\n"]},
            _code(["import os\n", "\n", "def f():\n", "    return os.sep\n"]),
            _code(["f()"]),
        ]
    )
    notebook = _read(data)
    lines = _lines(notebook)
    for fragment in ("import os\n", "def f():\n", "    return os.sep\n", "f()"):
        assert lines[_file_line(data, fragment) - 1] == fragment.rstrip("\n")
    assert [cell.index for cell in notebook.cells] == [2, 3]
    assert notebook.cell_at(_file_line(data, "    return os.sep\n")) == (2, 4)
    assert notebook.cell_at(_file_line(data, "f()")) == (3, 1)
    assert notebook.cell_at(1) is None

    escaped = 'print("a \\"quoted\\" \\\\ path", "café")'
    assert escaped in _lines(_read(_nb([_code([escaped])])))


def test_outputs_are_skipped_without_being_read() -> None:
    blob = "def in_output():\\n" * 200_000
    output = {"output_type": "stream", "name": "stdout", "text": [blob, '"]}{[']}
    notebook = _read(_nb([_code(["x = 1\n"], outputs=[output]), _code(["y = 2"])]))
    text = notebook.source.decode()
    assert "in_output" not in text
    assert "x = 1" in text
    assert "y = 2" in text


def test_magic_handling_distinguishes_statements_from_python_continuations() -> None:
    non_magic = [
        'doc = """\n',
        "%matplotlib inline\n",
        "!pip install x\n",
        "files = !ls\n",
        '"""\n',
        "text = '''\n",
        "?help\n",
        "'''\n",
        "total = (\n",
        "    a\n",
        "    % b\n",
        "    != c\n",
        ")\n",
        "rest = a \\\n",
        "    %divisor()\n",
        "s = 'one \\\n",
        "%not a magic'\n",
    ]
    lines = _lines(_read(_nb([_code(non_magic)])))
    for text in non_magic:
        assert text.rstrip("\n") in lines
    assert "pass" not in (line.strip() for line in lines)

    for magic in (
        "%matplotlib inline",
        "!pip install x",
        "files = !ls",
        "out = %sx ls",
        "?load",
    ):
        code = [
            'doc = """\n',
            '!not a magic """\n',
            "total = (a\n",
            "    % b)\n",
            "rest = a \\\n",
            "    + b\n",
            "x = 'a # (' # ( '\n",
            f"{magic}\n",
        ]
        parsed = _lines(_read(_nb([_code(code)])))
        assert [line for line in parsed if line.strip()][-1] == "pass", magic

    indented = _read(_nb([_code(["for f in files:\n", "    !cp {f} out/\n"])]))
    assert "    pass" in _lines(indented)
    assert "!cp" not in indented.source.decode()


def test_kernel_language_and_empty_notebooks() -> None:
    for language in ("Python", "python3", " ipython "):
        data = _nb([_code(["x = 1"])], language_info={"name": language})
        assert isinstance(read_notebook(data), NotebookSource), language
    assert isinstance(read_notebook(_nb([_code(["x = 1"])])), NotebookSource)

    r_nb = _nb([_code(["x <- 1"])], kernelspec={"language": "R", "name": "ir"})
    assert read_notebook(r_nb) == NotebookSkipped(cs.NotebookSkip.NOT_PYTHON, "R")
    assert notebook_source_text(r_nb) is None

    md_only = _nb([{"cell_type": "markdown", "metadata": {}, "source": "# only prose"}])
    assert _read(md_only) == NotebookSource(b"", ())


def test_malformed_and_trailing_whitespace_documents() -> None:
    for data in (
        b'{"cells": [], "metadata": {}}',
        b'{"cells": [], "metadata": {}, "nbformat": 3}',
        b'{"cells": [], "metadata": {}, "nbformat": "4"}',
        b'{"cells": [], "metadata": {}, "nbformat": 4} trailing',
        b'{"cells": [], "metadata": {}, "nbformat": 4}{"cells": []}',
    ):
        assert read_notebook(data) == NotebookSkipped(cs.NotebookSkip.MALFORMED), data

    ws_doc = b'{"cells": [], "metadata": {}, "nbformat": 4}\r\n \t\n'
    assert read_notebook(ws_doc) == NotebookSource(b"", ())


def test_json_cursor_scalar_valid_and_invalid_inputs() -> None:
    for data, token, end in (
        (b"0", b"0", 1),
        (b"-0", b"-0", 2),
        (b"12", b"12", 2),
        (b"1.5", b"1.5", 3),
        (b"1e5", b"1e5", 3),
        (b"-2.5E-3", b"-2.5E-3", 7),
        (b"0.5e+10,", b"0.5e+10", 7),
        (b"true", b"true", 4),
        (b"false", b"false", 5),
        (b"null", b"null", 4),
        (b" \n4}", b"4", 3),
        (b"01", b"0", 1),
        (b"-01", b"-0", 2),
        (b"1.", b"1", 1),
        (b"1e", b"1", 1),
        (b"1e+", b"1", 1),
        (b"nullx", b"null", 4),
    ):
        cursor = _Cursor(data)
        assert (cursor.scalar(), cursor.pos) == (token, end), data

    for bad in (b"nul", b".5", b"+1", b"-", b"True", b"", b'"4"'):
        _target = _Cursor(bad)
        with pytest.raises(ValueError):
            _target.scalar()
