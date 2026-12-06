"""Python source decoding as PEP 263 defines it (issue #2445).

tree-sitter reads bytes as UTF-8. A Python file may declare another encoding
on its first or second line (`# -*- coding: latin-1 -*-`), and CPython decodes
it that way, so `def café():` in such a file defines `café`. Handed its raw
bytes, the grammar split the identifier at the undecodable byte and the
function was indexed as `caf`.

The indexer therefore re-encodes a declared-encoding source to UTF-8 before
parsing. Newlines are ASCII in every encoding PEP 263 admits, so the re-encoded
text has the same lines as the file on disk and every recorded start/end line
still addresses it; only byte columns inside a line move, and those are read
back from the parsed tree, never from the file. Readers that slice the file by
line (`extract_source_lines`) decode it with the same declaration.
"""

from __future__ import annotations

import codecs
import difflib
import io
import re
from pathlib import Path

from loguru import logger

from .. import constants as cs
from .. import logs as ls

_CODING_COOKIE = re.compile(cs.PY_CODING_COOKIE_PATTERN)
_BLANK_OR_COMMENT_LINE = re.compile(cs.PY_CODING_BLANK_LINE_PATTERN)
_ASCII_TEXT = cs.ASCII_BYTES.decode(cs.ENCODING_ASCII)
_NORMAL_LATIN1_PREFIXES = ("latin-1", "iso-8859-1", "iso-latin-1")
_PHYSICAL_BYTE_LINE = re.compile(rb"[^\r\n]*(?:\r\n|\n|\r)|[^\r\n]+")
_LINE_BREAK_STR = re.compile(r"\r\n?")


def _normalize_python_cookie(cookie: str) -> str:
    """Normalize a PEP 263 coding cookie as CPython's `get_normal_name` does.

    Handles editor-suffixed spellings such as `utf-8-unix` and `latin-1-unix`
    that Python accepts even though `codecs.lookup` rejects them directly.
    """
    enc = cookie[:12].lower().replace("_", "-")
    if enc == cs.ENCODING_UTF8 or enc.startswith(f"{cs.ENCODING_UTF8}-"):
        return cs.ENCODING_UTF8
    if enc == cs.ENCODING_LATIN1:
        return cookie
    if any(
        enc == prefix or enc.startswith(f"{prefix}-")
        for prefix in _NORMAL_LATIN1_PREFIXES
    ):
        return "iso-8859-1"
    return cookie


def _coding_cookie(source: bytes) -> str | None:
    """The encoding a PEP 263 declaration names, as the file spells it."""
    first, _, rest = source.partition(b"\n")
    if match := _CODING_COOKIE.match(first):
        return match.group(1).decode(cs.ENCODING_ASCII)
    # Line 2 is a declaration only under a line 1 that holds no code: a
    # shebang, another comment, or nothing.
    if not _BLANK_OR_COMMENT_LINE.match(first):
        return None
    if match := _CODING_COOKIE.match(rest.partition(b"\n")[0]):
        return match.group(1).decode(cs.ENCODING_ASCII)
    return None


def _is_utf8(codec: str) -> bool:
    try:
        return (
            codecs.lookup(_normalize_python_cookie(codec)).name in cs.UTF8_CODEC_NAMES
        )
    except LookupError:
        return False


def _declared_codec(source: bytes, path: Path) -> str | None:
    """The codec `source` declares it is written in, or None.

    None when it declares nothing, which means UTF-8, and when the declaration
    cannot be honoured: an unknown name, a codec that is not a text encoding
    (`base64`), or one that does not read ASCII as ASCII (`utf-16`). Those are
    warned about and fall back to the UTF-8 reading every file had before,
    rather than failing the run over one file.
    """
    if source.startswith(codecs.BOM_UTF8):
        # CPython refuses a BOM beside a different declaration; the bytes
        # after a BOM are UTF-8 whatever the comment says.
        cookie = _coding_cookie(source[len(codecs.BOM_UTF8) :])
        if cookie is not None and not _is_utf8(cookie):
            logger.warning(ls.PY_ENCODING_BOM_CONFLICT.format(path=path, codec=cookie))
        return cs.ENCODING_UTF8_SIG
    if (cookie := _coding_cookie(source)) is None:
        return None
    normalized = _normalize_python_cookie(cookie)
    try:
        codecs.lookup(normalized)
    except LookupError:
        logger.warning(ls.PY_ENCODING_UNKNOWN.format(path=path, codec=cookie))
        return None
    # A codec that is not a text encoding raises LookupError on `bytes.decode`
    # even though `codecs.lookup` knows it.
    try:
        ascii_compatible = cs.ASCII_BYTES.decode(normalized) == _ASCII_TEXT
    except (LookupError, UnicodeError):
        ascii_compatible = False
    if not ascii_compatible:
        logger.warning(ls.PY_ENCODING_UNSUPPORTED.format(path=path, codec=cookie))
        return None
    return normalized


def _decode(source: bytes, codec: str, path: Path) -> str | None:
    try:
        return source.decode(codec)
    except UnicodeError as exc:
        logger.warning(
            ls.PY_ENCODING_UNDECODABLE.format(path=path, codec=codec, error=exc)
        )
        return None


# Checked longest first: the UTF-32 LE mark begins with the UTF-16 LE one.
# Each mark with the codec of the text after it and the BOM-aware codec a
# reader opens the whole file with.
_WIDE_BOMS = (
    (codecs.BOM_UTF32_LE, cs.ENCODING_UTF32_LE, cs.ENCODING_UTF32),
    (codecs.BOM_UTF32_BE, cs.ENCODING_UTF32_BE, cs.ENCODING_UTF32),
    (codecs.BOM_UTF16_LE, cs.ENCODING_UTF16_LE, cs.ENCODING_UTF16),
    (codecs.BOM_UTF16_BE, cs.ENCODING_UTF16_BE, cs.ENCODING_UTF16),
)
_WIDE_BOM_MAX = max(len(bom) for bom, _, _ in _WIDE_BOMS)


def _wide_bom(source: bytes) -> tuple[bytes, str, str] | None:
    return next((entry for entry in _WIDE_BOMS if source.startswith(entry[0])), None)


def decode_wide_source(source: bytes, path: Path) -> str | None:
    """The text of a UTF-16 or UTF-32 source marked by its BOM.

    tree-sitter read such a file's NUL-interleaved bytes as UTF-8 and found no
    declarations, so a UTF-16 `.cs`, `.java` or `.cpp` was indexed as an
    empty module (issue #3153). The mark picks the byte order and is not part
    of the text. Newlines decode to newlines, so the text has the file's
    lines. None for any other file, or one that fails to decode.
    """
    if (wide := _wide_bom(source)) is None:
        return None
    bom, codec, _reader_codec = wide
    return _decode(source[len(bom) :], codec, path)


def encode_source(
    text: str, codec: str, *, errors: str = cs.DECODE_ERRORS_STRICT
) -> bytes:
    """`text` written back in the codec `python_source_view` reported.

    A wide source gets the BOM it was read with in front again: the codec
    names one byte order, and the mark is not part of the text.
    """
    bom = next((mark for mark, wide, _ in _WIDE_BOMS if wide == codec), b"")
    return bom + text.encode(codec, errors=errors)


class SourceEncodingError(Exception):
    """Raised when a source file's declared or expected encoding cannot be
    honoured by a reader or editor (issues #3334, #3152)."""

    def __init__(
        self,
        path: str,
        codec: str,
        message: str,
        *,
        is_binary: bool = False,
    ) -> None:
        super().__init__(message)
        self.path = path
        self.codec = codec
        self.is_binary = is_binary


def _validate_python_codec(cookie: str, display: str) -> str:
    normalized = _normalize_python_cookie(cookie)
    try:
        codecs.lookup(normalized)
    except LookupError as exc:
        raise SourceEncodingError(
            display,
            cookie,
            cs.SOURCE_ENCODING_UNKNOWN.format(path=display, codec=cookie),
        ) from exc
    try:
        ascii_compatible = cs.ASCII_BYTES.decode(normalized) == _ASCII_TEXT
    except (LookupError, UnicodeError):
        ascii_compatible = False
    if not ascii_compatible:
        raise SourceEncodingError(
            display,
            cookie,
            cs.SOURCE_ENCODING_UNSUPPORTED.format(path=display, codec=cookie),
        )
    return normalized


def _verify_python_roundtrip(
    source: bytes, text: str, codec: str, display: str
) -> None:
    """Refuse edit views whose codec alters untouched bytes on round-trip
    (e.g. `raw_unicode_escape` rewriting escape sequences)."""
    if _is_utf8(codec):
        return
    try:
        roundtripped = encode_source(text, codec)
    except UnicodeError as exc:
        raise SourceEncodingError(
            display,
            codec,
            cs.SOURCE_ENCODING_NON_ROUNDTRIP.format(path=display, codec=codec),
        ) from exc
    if roundtripped != source:
        raise SourceEncodingError(
            display,
            codec,
            cs.SOURCE_ENCODING_NON_ROUNDTRIP.format(path=display, codec=codec),
        )


def _decode_strict(source: bytes, codec: str, display: str) -> str:
    try:
        return source.decode(codec)
    except UnicodeError as exc:
        raise SourceEncodingError(
            display,
            codec,
            cs.SOURCE_ENCODING_UNDECODABLE.format(path=display, codec=codec, error=exc),
        ) from exc


def _decode_python_strict(source: bytes, display: str) -> tuple[str, str]:
    """Decode Python `source` honouring PEP 263 strictly; raise on failure."""
    if source.startswith(codecs.BOM_UTF8):
        cookie = _coding_cookie(source[len(codecs.BOM_UTF8) :])
        if cookie is not None and not _is_utf8(cookie):
            raise SourceEncodingError(
                display,
                cookie,
                cs.SOURCE_ENCODING_BOM_CONFLICT.format(path=display, codec=cookie),
            )
        return _decode_strict(
            source, cs.ENCODING_UTF8_SIG, display
        ), cs.ENCODING_UTF8_SIG
    if (cookie := _coding_cookie(source)) is not None:
        normalized = _validate_python_codec(cookie, display)
        return _decode_strict(source, normalized, display), normalized
    return _decode_strict(source, cs.ENCODING_UTF8, display), cs.ENCODING_UTF8


def _decode_other_utf8(source: bytes) -> tuple[str, str] | None:
    codec = (
        cs.ENCODING_UTF8_SIG if source.startswith(codecs.BOM_UTF8) else cs.ENCODING_UTF8
    )
    try:
        return source.decode(codec), codec
    except UnicodeError:
        return None


def decode_legacy_display_map(source: bytes) -> tuple[bytes, str, list[int]]:
    """Decode legacy non-UTF-8 `source` the way `decode_for_read` displays it,
    returning `(bom, display_text, byte_offsets)` where `body[offsets[i]:offsets[i+1]]`
    are the exact original bytes for `display_text[i]`."""
    bom = codecs.BOM_UTF8 if source.startswith(codecs.BOM_UTF8) else b""
    body = source[len(bom) :]
    mv = memoryview(body)
    parts: list[str] = []
    offsets: list[int] = [0]
    pos = 0
    total = len(body)
    while pos < total:
        try:
            chunk, _ = codecs.utf_8_decode(mv[pos:], cs.DECODE_ERRORS_STRICT, True)
        except UnicodeDecodeError as exc:
            if exc.start:
                valid, _ = codecs.utf_8_decode(
                    mv[pos : pos + exc.start], cs.DECODE_ERRORS_STRICT, True
                )
                parts.append(valid)
                off = pos
                for ch in valid:
                    off += len(ch.encode(cs.ENCODING_UTF8))
                    offsets.append(off)
            bad_end = pos + exc.end
            parts.append(cs.UNICODE_REPLACEMENT_CHAR)
            offsets.append(bad_end)
            pos = bad_end
        else:
            parts.append(chunk)
            off = pos
            for ch in chunk:
                off += len(ch.encode(cs.ENCODING_UTF8))
                offsets.append(off)
            break
    return bom, "".join(parts), offsets


def _reconstruct_legacy_pass(
    raw_lines: list[bytes],
    old_keys: list[str],
    new_lines: list[str],
    new_keys: list[str],
    display_path: str,
    *,
    reverse: bool,
) -> bytes:
    if reverse:
        raw_seq = list(reversed(raw_lines))
        old_seq = list(reversed(old_keys))
        new_seq = list(reversed(new_lines))
        new_key_seq = list(reversed(new_keys))
    else:
        raw_seq, old_seq, new_seq, new_key_seq = (
            raw_lines,
            old_keys,
            new_lines,
            new_keys,
        )
    matcher = difflib.SequenceMatcher(None, old_seq, new_key_seq, autojunk=False)
    chunks: list[bytes] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            chunks.extend(raw_seq[i1:i2])
        elif tag in ("replace", "insert"):
            for line in new_seq[j1:j2]:
                if cs.UNICODE_REPLACEMENT_CHAR in line:
                    raise SourceEncodingError(
                        display_path,
                        cs.ENCODING_UTF8,
                        cs.SOURCE_ENCODING_LOSSY_WRITE.format(path=display_path),
                    )
                chunks.append(line.encode(cs.ENCODING_UTF8))
    if reverse:
        chunks.reverse()
    return b"".join(chunks)


def reconstruct_legacy_bytes(
    existing_raw: bytes, new_text: str, *, display_path: str
) -> bytes:
    """Re-encode `new_text` against legacy non-UTF-8 `existing_raw`, preserving
    every untouched line's exact bytes and refusing any unmapped or ambiguous
    U+FFFD replacement character (issue #3152)."""
    bom = codecs.BOM_UTF8 if existing_raw.startswith(codecs.BOM_UTF8) else b""
    body = existing_raw[len(bom) :]
    raw_lines = _PHYSICAL_BYTE_LINE.findall(body)
    old_keys = [
        _LINE_BREAK_STR.sub(
            cs.LINE_FEED, line.decode(cs.ENCODING_UTF8, errors=cs.DECODE_ERRORS_REPLACE)
        )
        for line in raw_lines
    ]
    new_lines = io.StringIO(new_text, newline=cs.NEWLINE_UNTRANSLATED).readlines()
    new_keys = [_LINE_BREAK_STR.sub(cs.LINE_FEED, line) for line in new_lines]
    forward = _reconstruct_legacy_pass(
        raw_lines, old_keys, new_lines, new_keys, display_path, reverse=False
    )
    backward = _reconstruct_legacy_pass(
        raw_lines, old_keys, new_lines, new_keys, display_path, reverse=True
    )
    if forward != backward:
        raise SourceEncodingError(
            display_path,
            cs.ENCODING_UTF8,
            cs.SOURCE_ENCODING_LOSSY_WRITE.format(path=display_path),
        )
    return bom + forward


def decode_for_edit(
    source: bytes,
    path: Path,
    *,
    allow_surrogateescape: bool = True,
    display_path: str | None = None,
) -> tuple[str, str, str]:
    """Decode `source` for an in-place edit, returning `(text, codec, errors)`.

    Python files follow PEP 263 strictly and refuse an unusable declaration.
    Wide UTF-16/32 BOM files decode in their BOM byte order. Other non-UTF-8
    text files (without NUL bytes) round-trip untouched bytes via
    `surrogateescape`, or via `latin-1` when the caller (e.g. Rust PyO3)
    cannot accept lone surrogates.
    """
    display = display_path if display_path is not None else str(path)
    if path.suffix in cs.PY_EXTENSIONS:
        text, codec = _decode_python_strict(source, display)
        _verify_python_roundtrip(source, text, codec, display)
        return text, codec, cs.DECODE_ERRORS_STRICT
    if (wide := _wide_bom(source)) is not None:
        bom, codec, _reader_codec = wide
        return (
            _decode_strict(source[len(bom) :], codec, display),
            codec,
            cs.DECODE_ERRORS_STRICT,
        )
    if (utf8 := _decode_other_utf8(source)) is not None:
        return utf8[0], utf8[1], cs.DECODE_ERRORS_STRICT
    if b"\x00" in source:
        raise SourceEncodingError(
            display,
            cs.ENCODING_UTF8,
            cs.SOURCE_ENCODING_BINARY.format(path=display),
            is_binary=True,
        )
    if allow_surrogateescape:
        codec = (
            cs.ENCODING_UTF8_SIG
            if source.startswith(codecs.BOM_UTF8)
            else cs.ENCODING_UTF8
        )
        return (
            source.decode(codec, errors=cs.DECODE_ERRORS_SURROGATEESCAPE),
            codec,
            cs.DECODE_ERRORS_SURROGATEESCAPE,
        )
    return (
        source.decode(cs.ENCODING_LATIN1),
        cs.ENCODING_LATIN1,
        cs.DECODE_ERRORS_STRICT,
    )


def decode_for_read(
    source: bytes, path: Path, *, display_path: str | None = None
) -> str:
    """Decode `source` as valid Unicode for display/read tools.

    Python files follow PEP 263 strictly (raising `SourceEncodingError` on
    unusable declarations or undeclared non-UTF-8 bytes). Non-Python files
    honour wide/UTF-8 BOMs, reject binary files containing NUL bytes, and
    decode legacy single-byte encodings with U+FFFD replacement so callers
    never emit lone surrogates into JSON or stdout (issue #3152).
    """
    display = display_path if display_path is not None else str(path)
    if path.suffix in cs.PY_EXTENSIONS:
        text, _codec = _decode_python_strict(source, display)
        return text
    if (wide := _wide_bom(source)) is not None:
        bom, codec, _reader_codec = wide
        return _decode_strict(source[len(bom) :], codec, display)
    if (utf8 := _decode_other_utf8(source)) is not None:
        return utf8[0]
    if b"\x00" in source:
        raise SourceEncodingError(
            display,
            cs.ENCODING_UTF8,
            cs.SOURCE_ENCODING_BINARY.format(path=display),
            is_binary=True,
        )
    codec = (
        cs.ENCODING_UTF8_SIG if source.startswith(codecs.BOM_UTF8) else cs.ENCODING_UTF8
    )
    return source.decode(codec, errors=cs.DECODE_ERRORS_REPLACE)


def _first_two_lines_bytes(text: str) -> bytes:
    """First two physical lines of `text`, normalized to LF UTF-8 bytes."""
    stream = io.StringIO(text, newline="")
    first = stream.readline().replace("\r\n", "\n").replace("\r", "\n")
    second = stream.readline().replace("\r\n", "\n").replace("\r", "\n")
    return (first + second).encode(cs.ENCODING_UTF8, errors=cs.DECODE_ERRORS_REPLACE)


def _python_edit_codec(text: str, codec: str, display: str) -> str:
    """Target codec for an edited Python source, honouring any changed cookie."""
    if (cookie := _coding_cookie(_first_two_lines_bytes(text))) is not None:
        normalized = _validate_python_codec(cookie, display)
        if codec == cs.ENCODING_UTF8_SIG and _is_utf8(normalized):
            return cs.ENCODING_UTF8_SIG
        return normalized
    return cs.ENCODING_UTF8_SIG if codec == cs.ENCODING_UTF8_SIG else cs.ENCODING_UTF8


def _check_existing_python_roundtrip(
    existing_bytes: bytes, new_content: str, display: str
) -> None:
    if not existing_bytes or existing_bytes.startswith(codecs.BOM_UTF8):
        return
    if (cookie := _coding_cookie(existing_bytes)) is None:
        return
    try:
        existing_codec = _validate_python_codec(cookie, display)
    except SourceEncodingError:
        return
    if _is_utf8(existing_codec):
        return
    if _python_edit_codec(new_content, existing_codec, display) != existing_codec:
        return
    text = _decode_strict(existing_bytes, existing_codec, display)
    _verify_python_roundtrip(existing_bytes, text, existing_codec, display)


def encode_for_edit(
    text: str,
    codec: str,
    path: Path,
    *,
    errors: str = cs.DECODE_ERRORS_STRICT,
    display_path: str | None = None,
) -> bytes:
    """Encode edited `text` back to bytes, raising `SourceEncodingError` if
    `codec` cannot represent the new text."""
    display = display_path if display_path is not None else str(path)
    target_codec = (
        _python_edit_codec(text, codec, display)
        if path.suffix in cs.PY_EXTENSIONS
        else codec
    )
    try:
        return encode_source(text, target_codec, errors=errors)
    except UnicodeError as exc:
        raise SourceEncodingError(
            display,
            target_codec,
            cs.PATCH_UNENCODABLE.format(path=display, codec=target_codec),
        ) from exc


def encode_full_file(
    new_content: str,
    existing_bytes: bytes,
    path: Path,
    *,
    display_path: str | None = None,
) -> bytes:
    """Encode a full-file replacement preserving declared/BOM encodings."""
    display = display_path if display_path is not None else str(path)
    if path.suffix in cs.PY_EXTENSIONS:
        _check_existing_python_roundtrip(existing_bytes, new_content, display)
        existing_codec = (
            cs.ENCODING_UTF8_SIG
            if existing_bytes.startswith(codecs.BOM_UTF8)
            else cs.ENCODING_UTF8
        )
        return encode_for_edit(new_content, existing_codec, path, display_path=display)
    if (wide := _wide_bom(existing_bytes)) is not None:
        return encode_for_edit(new_content, wide[1], path, display_path=display)
    if not existing_bytes or _decode_other_utf8(existing_bytes) is not None:
        codec = (
            cs.ENCODING_UTF8_SIG
            if existing_bytes.startswith(codecs.BOM_UTF8)
            else cs.ENCODING_UTF8
        )
        return encode_for_edit(new_content, codec, path, display_path=display)
    if b"\x00" in existing_bytes:
        raise SourceEncodingError(
            display,
            cs.ENCODING_UTF8,
            cs.SOURCE_ENCODING_BINARY.format(path=display),
            is_binary=True,
        )
    return reconstruct_legacy_bytes(existing_bytes, new_content, display_path=display)


def strict_python_source_view(
    source: bytes,
    language: cs.SupportedLanguage | None,
    path: Path,
    *,
    display_path: str | None = None,
) -> tuple[bytes, str | None]:
    """`python_source_view` for editors that refuse an unhonourable Python
    declaration or broken wide BOM instead of silently patching raw bytes
    (issue #3334)."""
    display = display_path if display_path is not None else str(path)
    if language == cs.SupportedLanguage.PYTHON:
        text, codec = _decode_python_strict(source, display)
        _verify_python_roundtrip(source, text, codec, display)
        if _is_utf8(codec):
            return source, None
        return text.encode(cs.ENCODING_UTF8), codec
    if (wide := _wide_bom(source)) is not None:
        bom, codec, _reader_codec = wide
        text = _decode_strict(source[len(bom) :], codec, display)
        return text.encode(cs.ENCODING_UTF8), codec
    return source, None


def decode_python_source(source: bytes, path: Path) -> str | None:
    """The text of a Python source that declares its encoding, BOM included.

    None when it declares none, or one that cannot decode it; the caller then
    reads it as it always has.
    """
    if (codec := _declared_codec(source, path)) is None:
        return None
    return _decode(source, codec, path)


def source_codec(path: Path) -> str:
    """The codec to read `path` as text with (issue #2901).

    A Python file's PEP 263 declaration (only its first two lines can hold
    one), else UTF-8: every other reader of a source then sees the text the
    indexer parsed.
    """
    python = path.suffix in cs.PY_EXTENSIONS
    try:
        with path.open("rb") as handle:
            head = (
                handle.readline() + handle.readline()
                if python
                else handle.read(_WIDE_BOM_MAX)
            )
    except OSError:
        return cs.ENCODING_UTF8
    if not python:
        # A UTF-16/32 source was indexed as the text its BOM marks (#3153).
        wide = _wide_bom(head)
        return cs.ENCODING_UTF8 if wide is None else wide[2]
    return _declared_codec(head, path) or cs.ENCODING_UTF8


def decode_source(source: bytes, path: Path) -> str:
    """`source` as text for display, in a Python file's declared encoding or
    the one a wide source's BOM marks."""
    declared = (
        decode_python_source(source, path)
        if path.suffix in cs.PY_EXTENSIONS
        else decode_wide_source(source, path)
    )
    if declared is not None:
        return declared
    return source.decode(cs.ENCODING_UTF8, errors="replace")


def python_source_view(
    source: bytes, language: cs.SupportedLanguage | None, path: Path
) -> tuple[bytes, str | None]:
    """`source` as the UTF-8 bytes the grammar parsed, plus the codec to
    write an edit of it back in (None when that is UTF-8 already).

    The graph's byte columns address this view (issue #2901), so an editor
    patches it and re-encodes only the result.
    """
    view = grammar_bytes(source, language, path)
    if view is source:
        return source, None
    if language != cs.SupportedLanguage.PYTHON and (wide := _wide_bom(source)):
        return view, wide[1]
    return view, _declared_codec(source, path)


def grammar_bytes(
    source: bytes, language: cs.SupportedLanguage | None, path: Path
) -> bytes:
    """The bytes to hand tree-sitter for `source`.

    A UTF-16 or UTF-32 source with a BOM in any language but Python, and a
    Python source declaring a non-UTF-8 encoding, come back re-encoded as
    UTF-8. Everything else is returned as the same object: other languages
    have no encoding declaration, and a UTF-8 file (BOM or not) is already
    what the grammar reads. CPython refuses a UTF-16/32 source, which is not
    ASCII-compatible (the reason `_declared_codec` refuses a `utf-16`
    cookie), so a wide `.py` is left as the bytes it was before (#3153 review).
    """
    if language != cs.SupportedLanguage.PYTHON:
        if (wide := decode_wide_source(source, path)) is not None:
            return wide.encode(cs.ENCODING_UTF8, errors="surrogatepass")
        return source
    codec = _declared_codec(source, path)
    if codec is None or _is_utf8(codec):
        return source
    if (text := _decode(source, codec, path)) is None:
        return source
    # Only an escape codec can decode to a lone surrogate, which strict UTF-8
    # refuses to encode; passing it through leaves those bytes invalid, as the
    # raw reading would have, instead of failing the file.
    return text.encode(cs.ENCODING_UTF8, errors="surrogatepass")
