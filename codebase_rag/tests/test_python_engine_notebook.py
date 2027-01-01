"""Jupyter notebooks on the Rust engine against Python's reader.

docs/reports/PHASE4_PYTHON.md, step 4a: the engine reads a notebook as the
module its code cells make (`rust/cgr_graph_rs/src/engine/py/notebook.rs`), as
`parsers/notebook.py` does for pass 2. These tests hold its text to that
reader's, and what the engine makes of a notebook to the node rows pass 2
writes. `test_python_engine_fold.py` holds the names its definitions take
among the others'.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterator

import cgr_graph_rs
import pytest

from codebase_rag.constants import NB_PYTHON_BODY_CELL_MAGICS, NB_PYTHON_LANGUAGES
from codebase_rag.parsers.notebook import NotebookSource, read_notebook

_SEED = 4460
_GENERATED = 1500

type Json = str | int | float | bool | None | list[Json] | dict[str, Json]

# Lines IPython and Python read apart, and what opens or closes the strings and
# brackets that decide which reads one.
_LINES = (
    "a = 1",
    "def f():",
    "    return a",
    "",
    "   ",
    "\u3000",
    "%time f()",
    "  %matplotlib inline",
    "%%bash",
    "%%time",
    " %%capture out",
    "%%timeit\u00e9",
    "%%timeit\u3000-n 1",
    "%% time",
    "%5",
    "\x85%time f()",
    "!ls",
    "!= 1",
    "    !cp {a} b",
    "?f",
    "f?",
    "a = !ls",
    "a.b[0], c = %sx ls",
    "\u00e9t\u00e9 = !ls",
    "\u0345 = !ls",
    "\u00b2 = %time f()",
    "a \u2003= !ls",
    "f(a) = !ls",
    " = !ls",
    "a = b = !ls",
    "a == !ls",
    "a =\u00a0%time f()",
    's = """',
    "s = '''",
    '"""',
    "'''",
    "s = 'one \\",
    'two"',
    "it's",
    "# it's (",
    "b = [",
    "]",
    "c = {(",
    ")}",
    "a + \\",
    "\\",
    "\\'''",
    "\u00e9 = '\U0001f600'",
    "\ud800 = '\udc00'",
    "pass",
)
_ENDS = ("\n", "\n", "\n", "\n", "\r\n", "\r", "", "\n\n", "\\n", "\x0b", "\u2028")
_LANGUAGES = (*sorted(NB_PYTHON_LANGUAGES), "Python ", "R", "", " ", "\u212a")
_KEPT = ("cell_type", "source")
# What a JSON text is damaged with.
_BYTES = (
    b'"',
    b"\\",
    b"{",
    b"}",
    b"[",
    b"]",
    b",",
    b":",
    b"4",
    b"\xff",
    b"\n",
    b"\x01",
)


def _source(rng: random.Random) -> Json:
    lines = [rng.choice(_LINES) + rng.choice(_ENDS) for _ in range(rng.randrange(0, 9))]
    drawn = rng.random()
    if drawn < 0.2:
        return "".join(lines)
    if drawn < 0.3:
        # A line written in several strings.
        text = "".join(lines)
        cuts = sorted(rng.randrange(len(text) + 1) for _ in range(rng.randrange(4)))
        return [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)], strict=True)]
    return [*lines]


def _cell(rng: random.Random) -> Json:
    cell: dict[str, Json] = {
        "cell_type": rng.choice(("code", "code", "code", "code", "markdown", 3)),
        "execution_count": rng.choice((None, 1, -2.5e3, True)),
        "metadata": {"tags": ["]}", '"{\\'], "collapsed": False},
        "outputs": [{"text": ['"', "a\n"], "data": {}}],
        "source": _source(rng),
    }
    if rng.random() < 0.02:
        cell["source"] = rng.choice((None, 4, {"a": "b"}, [1]))
    names = list(cell)
    if rng.random() < 0.3:
        rng.shuffle(names)
    return {name: cell[name] for name in names if name in _KEPT or rng.random() < 0.7}


def _generated_notebook(rng: random.Random) -> bytes:
    cells: list[Json] = [_cell(rng) for _ in range(rng.randrange(0, 5))]
    metadata: dict[str, Json] = {"authors": [{"name": "A"}]}
    if rng.random() < 0.4:
        metadata["language_info"] = {"version": "3", "name": rng.choice(_LANGUAGES)}
    if rng.random() < 0.4:
        metadata["kernelspec"] = {"language": rng.choice(_LANGUAGES), "name": "k"}
    document: dict[str, Json] = {"cells": cells, "metadata": metadata, "nbformat": 4}
    names = list(document)
    if rng.random() < 0.3:
        rng.shuffle(names)
    text = json.dumps(
        {name: document[name] for name in names},
        indent=rng.choice((None, 1, 1, 1, 4)),
        ensure_ascii=rng.random() < 0.5,
    )
    data = text.encode("utf-8", errors="surrogatepass")
    if rng.random() < 0.1:
        data = b"\xef\xbb\xbf" + data
    if rng.random() < 0.1:
        data = data.replace(b"\n", b"\r\n")
    return data


def _damaged(rng: random.Random, data: bytes) -> bytes:
    """`data` with a few of its bytes cut, doubled or replaced."""
    damaged = bytearray(data)
    for _ in range(rng.randrange(1, 4)):
        at = rng.randrange(len(damaged) + 1)
        match rng.randrange(3):
            case 0:
                del damaged[at : at + rng.randrange(1, 20)]
            case 1:
                damaged[at:at] = rng.choice(_BYTES)
            case _:
                damaged[at : at + 1] = rng.choice(_BYTES)
    return bytes(damaged)


def _python(data: bytes) -> bytes | None:
    read = read_notebook(data)
    return read.source if isinstance(read, NotebookSource) else None


def _apart(notebooks: Iterator[bytes]) -> tuple[list[str], int]:
    """Where the two readers differ, and how many notebooks hold Python."""
    apart = []
    held = 0
    for data in notebooks:
        python, engine = _python(data), cgr_graph_rs.python_notebook(data)
        held += python is not None
        if python != engine:
            apart.append(f"{data!r}\npython {python!r}\nengine {engine!r}")
    return apart, held


def _notebooks(
    rng: random.Random, make: Callable[[random.Random], bytes]
) -> Iterator[bytes]:
    return (make(rng) for _ in range(_GENERATED))


class TestTheReader:
    def test_on_generated_notebooks(self) -> None:
        apart, held = _apart(_notebooks(random.Random(_SEED), _generated_notebook))

        assert not apart, f"{len(apart)} differ\n{apart[0]}"
        assert held > _GENERATED // 2

    def test_on_damaged_notebooks(self) -> None:
        rng = random.Random(_SEED + 1)

        def damaged(rng: random.Random) -> bytes:
            return _damaged(rng, _generated_notebook(rng))

        apart, held = _apart(_notebooks(rng, damaged))

        assert not apart, f"{len(apart)} differ\n{apart[0]}"
        assert _GENERATED // 20 < held < _GENERATED * 19 // 20

    @pytest.mark.parametrize("magic", sorted(NB_PYTHON_BODY_CELL_MAGICS | {"bash"}))
    def test_on_every_cell_magic_that_runs_python(self, magic: str) -> None:
        cell = {"cell_type": "code", "source": [f"%%{magic}\n", "a = 1"]}
        data = json.dumps({"cells": [cell], "nbformat": 4}, indent=1).encode()

        assert cgr_graph_rs.python_notebook(data) == _python(data)
        assert (b"a = 1" in (_python(data) or b"")) == (magic != "bash")
