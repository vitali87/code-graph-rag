from __future__ import annotations

from pathlib import Path

from loguru import logger

from .. import logs as ls
from .. import tool_errors as te
from ..decorators import validate_project_path
from ..schemas import FileCreationResult
from ..secure_files import ProjectFiles
from ..sensitive_paths import is_git_internal


class FileWriter:
    __slots__ = ("project_root", "files")

    def __init__(self, project_root: str = ".", *, files: ProjectFiles | None = None):
        self.files = files if files is not None else ProjectFiles(Path(project_root))
        self.project_root = self.files.root
        logger.info(f"FileWriter initialized with root: {self.project_root}")

    def _write_validated(self, file_path: Path, content: str) -> FileCreationResult:
        if is_git_internal(file_path, self.project_root):
            err_msg = te.GIT_INTERNAL_WRITE_REFUSED.format(path=file_path)
            logger.warning(err_msg)
            return FileCreationResult(file_path=str(file_path), error_message=err_msg)
        try:
            self.files.write_text(file_path, content, create=True, resolve=False)
            logger.info(
                f"[FileWriter] Successfully wrote {len(content)} characters to {file_path}"
            )
            return FileCreationResult(file_path=str(file_path))
        except Exception as e:
            err_msg = te.FILE_WRITER_CREATE.format(path=file_path, error=e)
            logger.error(err_msg)
            return FileCreationResult(file_path=str(file_path), error_message=err_msg)

    def create_file_sync(self, file_path: str, content: str) -> FileCreationResult:
        logger.info(ls.FILE_WRITER_CREATE.format(path=file_path))
        try:
            full_path = (self.project_root / file_path).resolve()
            full_path.relative_to(self.project_root)
        except (ValueError, RuntimeError):
            return FileCreationResult(
                file_path=file_path,
                error_message=ls.FILE_OUTSIDE_ROOT.format(action="access"),
            )
        return self._write_validated(full_path, content)

    async def create_file(self, file_path: str, content: str) -> FileCreationResult:
        logger.info(ls.FILE_WRITER_CREATE.format(path=file_path))
        return await self._create_validated(file_path, content)

    @validate_project_path(FileCreationResult, path_arg_name="file_path")
    async def _create_validated(
        self, file_path: Path, content: str
    ) -> FileCreationResult:
        return self._write_validated(file_path, content)
