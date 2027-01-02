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
import io
import re
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from loguru import logger

from .. import constants as cs

_CODING_COOKIE = re.compile(cs.PY_CODING_COOKIE_PATTERN)
_BLANK_OR_COMMENT_LINE = re.compile(cs.PY_CODING_BLANK_LINE_PATTERN)
_ASCII_TEXT = cs.ASCII_BYTES.decode(cs.ENCODING_ASCII)
_NORMAL_LATIN1_PREFIXES = ("latin-1", "iso-8859-1", "iso-latin-1")
_PHYSICAL_LINE_BREAK = re.compile(rb"\r\n|\n|\r")
_LINE_BREAK_STR = re.compile(r"\r\n?")
_SURROGATE_RUN = re.compile(r"[\udc80-\udcff]+")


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
    normalized = source.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    first, _, rest = normalized.partition(b"\n")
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
            logger.warning(
                f"{path}: a UTF-8 byte-order mark overrides the declared encoding {cookie!r}; reading it as UTF-8"
            )
        return cs.ENCODING_UTF8_SIG
    if (cookie := _coding_cookie(source)) is None:
        return None
    normalized = _normalize_python_cookie(cookie)
    try:
        codecs.lookup(normalized)
    except LookupError:
        logger.warning(
            f"{path}: the source declares the encoding {cookie!r}, which Python does not know; reading it as UTF-8"
        )
        return None
    # A codec that is not a text encoding raises LookupError on `bytes.decode`
    # even though `codecs.lookup` knows it.
    try:
        ascii_compatible = cs.ASCII_BYTES.decode(normalized) == _ASCII_TEXT
    except (LookupError, UnicodeError):
        ascii_compatible = False
    if not ascii_compatible:
        logger.warning(
            f"{path}: the declared encoding {cookie!r} is not an ASCII-compatible text encoding, as PEP 263 requires; reading it as UTF-8"
        )
        return None
    return normalized


def _decode(source: bytes, codec: str, path: Path) -> str | None:
    try:
        return source.decode(codec)
    except UnicodeError as exc:
        logger.warning(
            f"{path}: the source does not decode as its declared encoding {codec!r} ({exc}); reading it as UTF-8"
        )
        return None


# Checked longest first: the UTF-32 LE mark begins with the UTF-16 LE one.
# Each mark with the codec of the text after it and the BOM-aware codec a
# reader opens the whole file with.
_WIDE_BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32-le", cs.ENCODING_UTF32),
    (codecs.BOM_UTF32_BE, "utf-32-be", cs.ENCODING_UTF32),
    (codecs.BOM_UTF16_LE, "utf-16-le", cs.ENCODING_UTF16),
    (codecs.BOM_UTF16_BE, "utf-16-be", cs.ENCODING_UTF16),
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
            f"{display} declares unknown encoding {cookie!r}, so it cannot be edited safely",
        ) from exc
    try:
        ascii_compatible = cs.ASCII_BYTES.decode(normalized) == _ASCII_TEXT
    except (LookupError, UnicodeError):
        ascii_compatible = False
    if not ascii_compatible:
        raise SourceEncodingError(
            display,
            cookie,
            f"{display} declares encoding {cookie!r}, which is not an ASCII-compatible text encoding as PEP 263 requires",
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
            f"{display} could not be decoded as {codec!r}: {exc}",
        ) from exc


def _decode_python_strict(source: bytes, display: str) -> tuple[str, str]:
    """Decode Python `source` honouring PEP 263 strictly; raise on failure."""
    if source.startswith(codecs.BOM_UTF8):
        cookie = _coding_cookie(source[len(codecs.BOM_UTF8) :])
        if cookie is not None and not _is_utf8(cookie):
            raise SourceEncodingError(
                display,
                cookie,
                f"{display} has a UTF-8 byte-order mark that conflicts with its declared encoding {cookie!r}",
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


def _utf8_error_span_step(bad_bytes: bytes, bpos: int) -> int:
    if len(bad_bytes) == 1:
        return 1
    try:
        codecs.utf_8_decode(
            bad_bytes[bpos : bpos + cs.UTF8_MAX_SEQUENCE_BYTES],
            cs.DECODE_ERRORS_STRICT,
            True,
        )
    except UnicodeDecodeError as exc:
        return exc.end
    return 1


def _split_physical_byte_lines(body: bytes) -> list[bytes]:
    lines: list[bytes] = []
    start = 0
    for match in _PHYSICAL_LINE_BREAK.finditer(body):
        end = match.end()
        lines.append(body[start:end])
        start = end
    if start < len(body):
        lines.append(body[start:])
    return lines


class _DisplaySpanCursor:
    """Tracks display-char and raw-byte offsets while resolving target positions."""

    def __init__(self, disp_begin: int, disp_end: int) -> None:
        self.targets = (disp_begin, disp_end)
        self.results: list[int] = []
        self.disp_off = 0
        self.byte_off = 0

    @property
    def done(self) -> bool:
        return len(self.results) >= 2

    def consume_valid(self, valid: str) -> None:
        length = len(valid)
        ascii_only = valid.isascii()
        while (
            not self.done and self.targets[len(self.results)] <= self.disp_off + length
        ):
            delta = self.targets[len(self.results)] - self.disp_off
            sub_bytes = (
                delta if ascii_only else len(valid[:delta].encode(cs.ENCODING_UTF8))
            )
            self.results.append(self.byte_off + sub_bytes)
        if not self.done:
            self.disp_off += length
            self.byte_off += (
                length if ascii_only else len(valid.encode(cs.ENCODING_UTF8))
            )

    def consume_surrogates(self, chunk: str) -> None:
        bad_bytes = bytes(ord(ch) - 0xDC00 for ch in chunk)
        bpos = 0
        while bpos < len(bad_bytes):
            while not self.done and self.targets[len(self.results)] == self.disp_off:
                self.results.append(self.byte_off)
            if self.done:
                return
            step = _utf8_error_span_step(bad_bytes, bpos)
            self.disp_off += 1
            self.byte_off += step
            bpos += step

    def finish(self) -> tuple[int, int]:
        while not self.done:
            self.results.append(self.byte_off)
        return self.results[0], self.results[1]


def legacy_display_span_to_bytes(
    body: bytes, disp_begin: int, disp_end: int
) -> tuple[int, int]:
    """Map display char range `[disp_begin, disp_end]` (from `utf-8` with
    `errors="replace"`) to exact byte offsets in `body` in O(N) time and O(1)
    extra memory without materializing remaining suffixes on decode errors."""
    text = body.decode(cs.ENCODING_UTF8, errors=cs.DECODE_ERRORS_SURROGATEESCAPE)
    cursor = _DisplaySpanCursor(disp_begin, disp_end)
    pos = 0
    for match in _SURROGATE_RUN.finditer(text):
        start, end = match.span()
        if start > pos:
            cursor.consume_valid(text[pos:start])
            if cursor.done:
                return cursor.finish()
        cursor.consume_surrogates(text[start:end])
        if cursor.done:
            return cursor.finish()
        pos = end
    if pos < len(text):
        cursor.consume_valid(text[pos:])
    return cursor.finish()


def _common_prefix_suffix(old_keys: list[str], new_keys: list[str]) -> tuple[int, int]:
    """Lengths `(prefix, suffix)` of non-overlapping identical leading/trailing lines."""
    limit = min(len(old_keys), len(new_keys))
    prefix = 0
    while prefix < limit and old_keys[prefix] == new_keys[prefix]:
        prefix += 1
    suffix = 0
    rem = limit - prefix
    while suffix < rem and old_keys[-1 - suffix] == new_keys[-1 - suffix]:
        suffix += 1
    return prefix, suffix


class _LegacyLineIndex(NamedTuple):
    raw_lines: list[bytes]
    raw_by_key: dict[str, set[bytes]]
    old_counts: Counter[str]
    new_counts: Counter[str]
    prefix: int
    suffix: int
    new_len: int
    display_path: str


def _legacy_line_bytes(
    index: _LegacyLineIndex, idx: int, new_line: str, key: str
) -> bytes:
    if cs.UNICODE_REPLACEMENT_CHAR not in new_line:
        return new_line.encode(cs.ENCODING_UTF8)
    candidates = index.raw_by_key.get(key)
    if not candidates:
        raise SourceEncodingError(
            index.display_path,
            cs.ENCODING_UTF8,
            cs.SOURCE_ENCODING_LOSSY_WRITE.format(path=index.display_path),
        )
    if len(candidates) == 1:
        return next(iter(candidates))
    # Multiple distinct byte sequences display identically: only allow when the
    # count is unchanged and this line sits in the untouched prefix or suffix.
    if index.old_counts[key] != index.new_counts[key]:
        raise SourceEncodingError(
            index.display_path,
            cs.ENCODING_UTF8,
            cs.SOURCE_ENCODING_LOSSY_WRITE.format(path=index.display_path),
        )
    if idx < index.prefix:
        return index.raw_lines[idx]
    if idx >= index.new_len - index.suffix:
        return index.raw_lines[len(index.raw_lines) - (index.new_len - idx)]
    raise SourceEncodingError(
        index.display_path,
        cs.ENCODING_UTF8,
        cs.SOURCE_ENCODING_LOSSY_WRITE.format(path=index.display_path),
    )


def reconstruct_legacy_bytes(
    existing_raw: bytes,
    new_text: str,
    *,
    display_path: str,
    preserve_bom: bool = True,
) -> bytes:
    """Re-encode `new_text` against legacy non-UTF-8 `existing_raw` in O(N)
    time, preserving untouched legacy lines verbatim and refusing any unmapped
    or ambiguous U+FFFD replacement character (issue #3152)."""
    bom = (
        codecs.BOM_UTF8
        if preserve_bom and existing_raw.startswith(codecs.BOM_UTF8)
        else b""
    )
    if cs.UNICODE_REPLACEMENT_CHAR not in new_text:
        return bom + new_text.encode(cs.ENCODING_UTF8)
    body = existing_raw[len(bom) :]
    raw_lines = _split_physical_byte_lines(body)
    old_keys = [
        _LINE_BREAK_STR.sub(
            cs.LINE_FEED, line.decode(cs.ENCODING_UTF8, errors=cs.DECODE_ERRORS_REPLACE)
        )
        for line in raw_lines
    ]
    new_lines = io.StringIO(new_text, newline="").readlines()
    new_keys = [_LINE_BREAK_STR.sub(cs.LINE_FEED, line) for line in new_lines]
    raw_by_key: dict[str, set[bytes]] = {}
    for key, raw_line in zip(old_keys, raw_lines, strict=True):
        if cs.UNICODE_REPLACEMENT_CHAR in key:
            raw_by_key.setdefault(key, set()).add(raw_line)
    old_counts = Counter(k for k in old_keys if cs.UNICODE_REPLACEMENT_CHAR in k)
    new_counts = Counter(k for k in new_keys if cs.UNICODE_REPLACEMENT_CHAR in k)
    prefix, suffix = _common_prefix_suffix(old_keys, new_keys)
    line_index = _LegacyLineIndex(
        raw_lines=raw_lines,
        raw_by_key=raw_by_key,
        old_counts=old_counts,
        new_counts=new_counts,
        prefix=prefix,
        suffix=suffix,
        new_len=len(new_lines),
        display_path=display_path,
    )
    chunks = [
        _legacy_line_bytes(line_index, idx, new_line, key)
        for idx, (new_line, key) in enumerate(zip(new_lines, new_keys, strict=True))
    ]
    return bom + b"".join(chunks)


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
    new_codec = _python_edit_codec(new_content, existing_codec, display)
    if codecs.lookup(new_codec).name != codecs.lookup(existing_codec).name:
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
        encoded = encode_source(text, target_codec, errors=errors)
    except UnicodeError as exc:
        raise SourceEncodingError(
            display,
            target_codec,
            cs.PATCH_UNENCODABLE.format(path=display, codec=target_codec),
        ) from exc
    if path.suffix in cs.PY_EXTENSIONS and not _is_utf8(target_codec):
        try:
            decoded_back = encoded.decode(target_codec)
        except UnicodeError as exc:
            raise SourceEncodingError(
                display,
                target_codec,
                cs.SOURCE_ENCODING_NON_ROUNDTRIP.format(
                    path=display, codec=target_codec
                ),
            ) from exc
        if decoded_back != text:
            raise SourceEncodingError(
                display,
                target_codec,
                cs.SOURCE_ENCODING_NON_ROUNDTRIP.format(
                    path=display, codec=target_codec
                ),
            )
    return encoded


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
    view = encoded_source(source, language, path)
    if view is source:
        return source, None
    if language != cs.SupportedLanguage.PYTHON and (wide := _wide_bom(source)):
        return view, wide[1]
    return view, _declared_codec(source, path)


def is_binary_source(source: bytes) -> bool:
    """Whether `source` holds no text, by the rule `decode_for_read` refuses a
    file by: a NUL byte in bytes that are neither UTF-8 nor marked as UTF-16
    or UTF-32.

    A `.ts` file can be an MPEG transport stream (#4293). A NUL alone decides
    nothing: a source may hold one in a string, and grammars read past it.
    """
    return (
        b"\x00" in source
        and _wide_bom(source) is None
        and _decode_other_utf8(source) is None
    )


def grammar_bytes(
    source: bytes, language: cs.SupportedLanguage | None, path: Path
) -> bytes:
    """The parser view. Editors patch the full, unmasked encoded source.

    Of a binary file it is empty: a grammar looks for a way out of every
    error, and took over a minute for 2 MiB of video (#4293). Every pass reads
    the same empty file, so one that turns binary, or back, is an edit like
    any other. The Rust engine does the same (`go::source_text`).
    """
    if is_binary_source(source):
        return b""
    encoded = encoded_source(source, language, path)
    if path.suffix in cs.COMPONENT_EXTENSIONS and language == cs.SupportedLanguage.TSX:
        from .component_source import component_source

        return component_source(encoded, path.suffix)
    return encoded


def encoded_source(
    source: bytes, language: cs.SupportedLanguage | None, path: Path
) -> bytes:
    """The UTF-8 view of the file, including all its markup.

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
