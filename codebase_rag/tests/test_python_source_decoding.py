"""The engine's decoding of a Python source against Python's own codecs.

A Python file may declare its encoding (PEP 263, issue #2445). The Rust
engine decodes one in a codec that reads a byte by itself, from tables
generated from Python's (`scripts/generate_xml_charsets.py`), and leaves the
rest to Python's reader (`rust/cgr_graph_rs/src/engine/read.rs`). Here every
codec of the Python that runs the tests, every byte and every spelling of a
declaration gives the text Python's reader gives alone.
"""

from __future__ import annotations

import codecs
import encodings
import encodings.aliases
import importlib
import pkgutil
import random
import warnings
from collections.abc import Iterator
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.language_spec import get_language_for_extension
from codebase_rag.utils import source_encoding
from codebase_rag.utils.source_encoding import encoded_source
from scripts.generate_xml_charsets import NOT_THE_SAME_IN_EVERY_PYTHON

_PATH = Path("m.py")
_PYTHON = cs.SupportedLanguage.PYTHON
_ENGINE = source_encoding._engine_python_source


@pytest.fixture(autouse=True)
def _escapes_may_be_odd() -> Iterator[None]:
    # Python's `unicode_escape` codec warns about a backslash it does not know.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        yield


class _Warnings:
    """Stands in for the reader's logger, and counts what it is told."""

    def __init__(self) -> None:
        self.told = 0

    def warning(self, _message: str) -> None:
        self.told += 1


@pytest.fixture
def warned(monkeypatch: pytest.MonkeyPatch) -> _Warnings:
    logger = _Warnings()
    monkeypatch.setattr(source_encoding, "logger", logger)
    return logger


def _ask_python(_source: bytes) -> None:
    """The engine that leaves every source to Python's reader."""


def _pythons(source: bytes) -> bytes:
    """What Python's reader makes of `source` by itself."""
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(source_encoding, "_engine_python_source", _ask_python)
        return encoded_source(source, _PYTHON, _PATH)


def _names() -> list[str]:
    """Every name of every codec this Python has."""
    modules = {module.name for module in pkgutil.iter_modules(encodings.__path__)}
    return sorted((modules | set(encodings.aliases.aliases)) - {"aliases"})


def _admitted() -> dict[str, str]:
    """Each name PEP 263 admits, with the module of its codec."""
    admitted = {}
    for name in _names():
        try:
            if cs.ASCII_BYTES.decode(name) != cs.ASCII_BYTES.decode(cs.ENCODING_ASCII):
                continue
        except (LookupError, UnicodeError):
            continue
        admitted[name] = encodings.aliases.aliases.get(name, name)
    return admitted


ADMITTED = _admitted()
# The codecs built on a table of 256 characters, and the two CPython has in C.
SINGLE_BYTE = {
    name: module
    for name, module in ADMITTED.items()
    if module in {"ascii", "latin_1"}
    or hasattr(importlib.import_module(f"encodings.{module}"), "decoding_table")
}


def _declares(name: str, rest: bytes) -> bytes:
    return b"# coding: " + name.encode() + b"\n" + rest


def test_the_codecs_are_told_apart() -> None:
    modules = set(SINGLE_BYTE.values())
    assert {"ascii", "latin_1", "cp1252", "koi8_r", "mac_roman"} <= modules
    assert len(modules) > 60
    several = set(ADMITTED.values()) - modules
    assert {"shift_jis", "euc_jp", "gbk", "gb18030", "big5", "euc_kr"} <= several


def test_every_byte_of_a_single_byte_codec_is_pythons() -> None:
    for name in SINGLE_BYTE:
        for byte in range(256):
            source = _declares(name, bytes([byte]))
            try:
                expected = source.decode(name).encode()
            except UnicodeDecodeError:
                expected = None
            found = _ENGINE(source)
            # Left to Python's own codec, as another Python lacks the name or
            # reads a byte of it otherwise.
            if name in NOT_THE_SAME_IN_EVERY_PYTHON:
                expected = None
            assert found == expected, (name, hex(byte))


def test_no_other_codec_is_read_from_a_table() -> None:
    """Every other codec reads some bytes by those around them, which a table
    cannot: its files go to Python, and a UTF-8 one is not decoded at all."""
    for name in ADMITTED.keys() - SINGLE_BYTE.keys() - {"charmap"}:
        source = _declares(name, b"x = 1\n")
        found = _ENGINE(source)
        if codecs.lookup(name).name in cs.UTF8_CODEC_NAMES:
            assert found is source, name
        else:
            assert found is None, name


_EVERY_BYTE = [bytes([byte]) for byte in range(256)]


@pytest.mark.parametrize("seed", range(4))
def test_a_random_body_is_read_as_python_reads_it(seed: int, warned: _Warnings) -> None:
    rng = random.Random(seed)
    # Bytes the stateful codecs shift on, and pieces of their characters.
    pieces = [b"\x1b$B", b"\x1b(B", b"\x1b$)C", b"\x82\xa0", b"\\u00e9", b"\n", b"\r"]
    # One in five is a piece.
    weights = [len(_EVERY_BYTE) / 4 / len(pieces)] * len(pieces) + [1] * 256
    for name in ADMITTED:
        for _ in range(12):
            tail = b"".join(
                rng.choices(pieces + _EVERY_BYTE, weights, k=rng.randrange(16))
            )
            source = _declares(name, tail)
            before = warned.told
            expected = _pythons(source)
            quiet = warned.told == before
            found = _ENGINE(source)
            assert found is None or (quiet and found == expected), (name, tail)
            assert encoded_source(source, _PYTHON, _PATH) == expected, (name, tail)


_SAMPLES = {
    "日本語のメニューとカフェ、価格は〜三百円": (
        "shift_jis",
        "cp932",
        "euc_jp",
        "euc_jis_2004",
        "euc_jisx0213",
        "iso2022_jp",
        "iso2022_jp_2",
        "iso2022_jp_ext",
    ),
    "中文菜单价格，三百元。咖啡店的函数": ("gb2312", "gbk", "gb18030"),
    "中文菜單價格，三百元。咖啡店的函數": ("big5", "cp950", "big5hkscs", "gb18030"),
    "한국어 메뉴와 가격, 카페 함수": ("euc_kr", "cp949", "johab"),
}


@pytest.mark.parametrize(
    ("text", "codec"),
    [(text, codec) for text, known in _SAMPLES.items() for codec in known],
    ids=lambda value: value if value.isascii() else "",
)
def test_a_source_in_a_codec_of_several_bytes_keeps_its_text(
    text: str, codec: str, warned: _Warnings
) -> None:
    if codec == "cp932":
        # Python's `cp932` holds the full-width tilde and no wave dash.
        text = text.replace("〜", "～")
    source = f"# -*- coding: {codec} -*-\ndef menu():\n    return '{text}'\n"
    assert encoded_source(source.encode(codec), _PYTHON, _PATH) == source.encode()
    assert warned.told == 0


_LINES = (
    "# -*- coding: {} -*-",
    "#coding={}",
    " \t# vim: set fileencoding={} :",
    "\x0c# coding:\t {}",
    "# decoding: {}",
    "# coding: ! coding: {}",
    "# coding:\n# coding: {}",
    "#!/usr/bin/python\n# coding: {}",
    "\n# coding: {}",
    "\n\n# coding: {}",
    "'''doc'''\n# coding: {}",
    "x = 1  # coding: {}",
    "# coding : {}",
    "# coding: {},utf-8",
)
_SPELLINGS = (
    "latin-1",
    "Latin_1",
    "latin1",
    "L1",
    "iso-8859-1",
    "ISO_8859_1-unix",
    "iso-latin-1-dos",
    "iso-latin-15",
    "iso-8859-15",
    "iso8859.15",
    "iso-8859-1x",
    "latin-1x",
    "utf-8",
    "UTF_8",
    "utf-8-unix",
    "utf-8-sig",
    "utf8",
    "utf8-unix",
    "utf-88",
    "u8",
    "cp65001",
    "Windows-1252",
    "windows--1252",
    "-cp1252-",
    "cp.1252",
    "ansi_x3.4_1968",
    "koi8.r",
    "KOI8-R",
    "mac-roman",
    "macintosh",
    "us-ascii",
    "charmap",
    "idna",
    "punycode",
    "utf-7",
    "utf-16",
    "utf-32-le",
    "cp037",
    "rot13",
    "base64",
    "undefined",
    "no-such-codec",
    "...",
    "_",
)


@pytest.mark.parametrize("end", ["\n", "\r\n", "\r"], ids=["lf", "crlf", "cr"])
@pytest.mark.parametrize("mark", [b"", codecs.BOM_UTF8], ids=["", "marked"])
def test_every_spelling_of_a_declaration_is_read_as_python_reads_it(
    end: str, mark: bytes, warned: _Warnings
) -> None:
    decoded = 0
    for line in _LINES:
        for spelling in _SPELLINGS:
            header = f"{line.format(spelling)}\n".replace("\n", end)
            source = mark + header.encode() + b"caf\xe9 = '\xa4'"
            before = warned.told
            expected = _pythons(source)
            quiet = warned.told == before
            found = _ENGINE(source)
            assert found is None or (quiet and found == expected), header
            assert encoded_source(source, _PYTHON, _PATH) == expected, header
            decoded += found not in (None, source)
    # A mark is UTF-8's, so nothing under one is decoded.
    assert (decoded == 0) if mark else (decoded > 100)


def test_a_random_head_is_read_as_python_reads_it(warned: _Warnings) -> None:
    rng = random.Random(2445)
    pieces = (
        *("#", "coding", "coding:", "coding=", ":", "=", " ", "\t", "\x0c", "\n", "\r"),
        *("\r\n", "x", "-", ".", "_", "latin-1", "cp1252", "utf-8", "koi8-r", "é"),
    )
    decoded = 0
    for _ in range(12_000):
        head = "".join(rng.choices(pieces, k=rng.randrange(1, 9)))
        source = b"#" * rng.randrange(2) + head.encode("latin-1") + b"\n\xe9"
        expected = _pythons(source)
        found = _ENGINE(source)
        assert found is None or found == expected, source
        assert encoded_source(source, _PYTHON, _PATH) == expected, source
        decoded += found not in (None, source)
    assert decoded > 100


@pytest.mark.parametrize(
    "source", [b"", b"x = 1\n", b"\xff\xfe\n", b"# coding: utf-8\n\xe9", b"\0"]
)
def test_a_file_that_declares_nothing_is_not_copied(source: bytes) -> None:
    assert get_language_for_extension(_PATH.suffix) == _PYTHON

    read = encoded_source(source, _PYTHON, _PATH)

    assert read is source
