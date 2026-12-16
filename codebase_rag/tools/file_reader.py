from __future__ import annotations

from pathlib import Path

from loguru import logger
from pydantic_ai import ApprovalRequired, RunContext, Tool

from .. import constants as cs
from .. import logs as ls
from .. import tool_errors as te
from ..decorators import validate_project_path
from ..schemas import FileReadResult
from ..secure_files import ProjectFiles
from ..sensitive_paths import is_sensitive_path
from ..taint import ReadContentRecord
from ..utils.source_encoding import SourceEncodingError, decode_for_read
from . import tool_descriptions as td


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


async def read_file_text(
    file_reader: FileReader,
    file_path: str,
    read_record: ReadContentRecord | None = None,
) -> str:
    """Read a file as tool output, recording its content on success."""
    result = await file_reader.read_file(file_path)
    if result.error_message:
        return te.failure(result.error_message)
    content = result.content or ""
    if read_record is not None:
        # Feed the egress taint gate (issue #1128): this content must
        # never later appear verbatim in an outbound web query.
        read_record.record(content)
    return content


def create_file_reader_tool(
    file_reader: FileReader, read_record: ReadContentRecord | None = None
) -> Tool[None]:
    """Build the `read_file` tool, recording file content in `read_record` so
    it feeds the egress taint gate (issue #1128)."""

    async def read_file_content(ctx: RunContext[None], file_path: str) -> str:
        """Read a file; a likely credential store waits for the operator."""
        # Deferred rather than refused, so the operator can still let one
        # through; a run with nobody to ask (`cgr ask`, MCP ask_agent)
        # denies it (issue #3457).
        if not ctx.tool_call_approved and file_reader.is_sensitive(file_path):
            raise ApprovalRequired(metadata={cs.ARG_FILE_PATH: file_path})
        return await read_file_text(file_reader, file_path, read_record)

    return Tool[None](
        function=read_file_content,
        name=td.AgenticToolName.READ_FILE,
        description=td.FILE_READER,
    )
