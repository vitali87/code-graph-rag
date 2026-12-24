from __future__ import annotations

from pathlib import Path

from loguru import logger

from .. import constants as cs
from .. import logs as ls
from .. import tool_errors as te
from ..decorators import validate_project_path
from ..schemas import FileReadResult
from ..secure_files import ProjectFiles
from ..sensitive_paths import is_sensitive_path
from ..utils.source_encoding import SourceEncodingError, decode_for_read


class FileReader:
    __slots__ = ("project_root", "files")

    def __init__(self, project_root: str = ".", *, files: ProjectFiles | None = None):
        self.files = files if files is not None else ProjectFiles(Path(project_root))
        self.project_root = self.files.root
        logger.info(f"FileReader initialized with root: {self.project_root}")

    async def read_file(self, file_path: str) -> FileReadResult:
        logger.info(f"[FileReader] Attempting to read file: {file_path}")
        return await self._read_validated(file_path)

    def is_sensitive(self, file_path: str) -> bool:
        """Whether `file_path`, taken from the project root, looks like a
        credential store (issue #3457)."""
        return is_sensitive_path(self.project_root / file_path)

    @validate_project_path(FileReadResult, path_arg_name="file_path")
    async def _read_validated(self, file_path: Path) -> FileReadResult:
        try:
            if file_path.suffix.lower() in cs.BINARY_EXTENSIONS:
                error_msg = te.BINARY_FILE.format(path=file_path)
                logger.warning(ls.TOOL_FILE_BINARY.format(message=error_msg))
                return FileReadResult(file_path=str(file_path), error_message=error_msg)

            try:
                # In the encoding a Python file declares (#2901), a wide BOM
                # (#3153), or U+FFFD replacement for non-UTF-8 non-Python text
                # while keeping real binary files rejected (#3152).
                raw_content = decode_for_read(
                    self.files.read_bytes(file_path, resolve=False), file_path
                )
                content = raw_content.replace(cs.CRLF, cs.LINE_FEED).replace(
                    cs.CARRIAGE_RETURN, cs.LINE_FEED
                )
                logger.info(f"[FileReader] Successfully read text from {file_path}")
                return FileReadResult(file_path=str(file_path), content=content)
            except SourceEncodingError as exc:
                error_msg = (
                    te.UNICODE_DECODE.format(path=file_path)
                    if exc.is_binary
                    else str(exc)
                )
                logger.warning(ls.TOOL_FILE_BINARY.format(message=error_msg))
                return FileReadResult(file_path=str(file_path), error_message=error_msg)

        except (FileNotFoundError, IsADirectoryError, NotADirectoryError) as e:
            logger.error(f"Error reading file {file_path}: {e}")
            return FileReadResult(
                file_path=str(file_path), error_message=te.FILE_NOT_FOUND
            )
        except Exception as e:
            logger.error(f"Error reading file {file_path}: {e}")
            return FileReadResult(
                file_path=str(file_path),
                error_message=ls.UNEXPECTED.format(error=e),
            )


async def read_file_text(file_reader: FileReader, file_path: str) -> str:
    """Read a file as tool output."""
    result = await file_reader.read_file(file_path)
    if result.error_message:
        return te.failure(result.error_message)
    return result.content or ""
