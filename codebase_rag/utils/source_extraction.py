from __future__ import annotations

import codecs
import io
from collections.abc import Callable, Sequence
from pathlib import Path

from loguru import logger

from .. import constants as cs
from .. import logs as ls
from ..constants import ENCODING_UTF8, PY_EXTENSIONS
from .source_encoding import decode_python_source, decode_wide_source


def read_source_lines(file_path: Path, encoding: str = ENCODING_UTF8) -> list[str]:
    """The file's lines as the indexer read them, line endings kept."""
    raw_bytes = file_path.read_bytes()
    if file_path.suffix == cs.EXT_IPYNB:
        return _notebook_lines(raw_bytes)
    # The indexer parsed a Python source in the encoding it declares, and
    # the lines it recorded are lines of that text (issue #2445).
    # Any other UTF-16/32 source with a BOM was parsed as its decoded text
    # too (issue #3153). Non-Python files with legacy/non-UTF-8 bytes in
    # comments or strings are indexed on raw bytes (#1797) and must still
    # yield their lines with U+FFFD replacement rather than failing the
    # whole file (issue #3152).
    declared = (
        decode_python_source(raw_bytes, file_path)
        if file_path.suffix in PY_EXTENSIONS
        else decode_wide_source(raw_bytes, file_path)
    )
    if declared is not None:
        text = declared
    elif encoding == ENCODING_UTF8 and file_path.suffix not in PY_EXTENSIONS:
        fallback_codec = (
            cs.ENCODING_UTF8_SIG if raw_bytes.startswith(codecs.BOM_UTF8) else encoding
        )
        text = raw_bytes.decode(fallback_codec, errors=cs.DECODE_ERRORS_REPLACE)
    else:
        text = raw_bytes.decode(encoding)
    # Split only on physical newlines (\r\n, \n, \r) so form feeds and Unicode
    # line separators do not shift line numbers relative to tree-sitter rows.
    return io.StringIO(text, newline="").readlines()


def slice_source_lines(
    lines: Sequence[str], start_line: int, end_line: int, file_path: Path
) -> str | None:
    """Lines `start_line`..`end_line` (1-based) of an already-read file."""
    if not lines:
        return None

    if start_line > len(lines) or end_line > len(lines):
        logger.warning(
            ls.SOURCE_RANGE_EXCEEDS.format(
                start=start_line,
                end=end_line,
                length=len(lines),
                path=file_path,
            )
        )
        end_line = min(end_line, len(lines))
        if start_line > len(lines):
            return None

    extracted_lines = lines[start_line - 1 : end_line]
    return "".join(extracted_lines).strip()


def extract_source_lines(
    file_path: Path, start_line: int, end_line: int, encoding: str = ENCODING_UTF8
) -> str | None:
    if not file_path.exists():
        logger.warning(ls.SOURCE_FILE_NOT_FOUND.format(path=file_path))
        return None

    if start_line < 1 or end_line < 1 or start_line > end_line:
        logger.warning(ls.SOURCE_INVALID_RANGE.format(start=start_line, end=end_line))
        return None

    if file_path.suffix == cs.EXT_IPYNB:
        return _notebook_source_lines(file_path, start_line, end_line)

    try:
        return slice_source_lines(
            read_source_lines(file_path, encoding), start_line, end_line, file_path
        )
    except Exception as e:
        logger.warning(ls.SOURCE_EXTRACT_FAILED.format(path=file_path, error=e))
        return None


def extract_source_with_fallback(
    file_path: Path,
    start_line: int,
    end_line: int,
    qualified_name: str | None = None,
    ast_extractor: Callable[[str, Path], str | None] | None = None,
    encoding: str = ENCODING_UTF8,
) -> str | None:
    if ast_extractor and qualified_name:
        try:
            if ast_result := ast_extractor(qualified_name, file_path):
                return str(ast_result)
        except Exception as e:
            logger.debug(ls.SOURCE_AST_FAILED, name=qualified_name, error=e)

    return extract_source_lines(file_path, start_line, end_line, encoding)


def validate_source_location(
    file_path: str | None, start_line: int | None, end_line: int | None
) -> tuple[bool, Path | None]:
    if (
        not file_path
        or start_line is None
        or end_line is None
        or start_line < 1
        or end_line < start_line
    ):
        return False, None

    try:
        path_obj = Path(str(file_path))
        return True, path_obj
    except Exception:
        return False, None


def _notebook_lines(raw_bytes: bytes) -> list[str]:
    """A notebook's Python source as lines, each ending kept: the indexer
    recorded its lines against that text, not the JSON on disk, whose same
    lines are JSON strings or, minified, do not exist (issue #2480)."""
    # Imported here for the reason _notebook_source_lines gives.
    from ..parsers.notebook import notebook_source_text

    text = notebook_source_text(raw_bytes)
    if text is None:
        return []
    # Split on newlines alone, as the parser counted them.
    parts = text.split("\n")
    lines = [f"{part}\n" for part in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def _notebook_source_lines(
    file_path: Path, start_line: int, end_line: int
) -> str | None:
    """Lines of a notebook's Python source, which the indexer recorded its
    lines against: the same lines of the JSON on disk would be JSON strings
    (issue #2480)."""
    # Imported here: the parsers package loads every processor, which a
    # snippet read of any other kind of file must not pay for.
    from ..parsers.notebook import notebook_source_text

    try:
        text = notebook_source_text(file_path.read_bytes())
    except OSError as e:
        logger.warning(ls.SOURCE_EXTRACT_FAILED.format(path=file_path, error=e))
        return None
    if text is None:
        return None
    # Split on newlines alone, as the parser counted them.
    lines = text.split("\n")[start_line - 1 : end_line]
    return "\n".join(lines).strip() or None
