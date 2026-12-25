from __future__ import annotations

import importlib
import sys
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import secure_files
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.secure_files import ProjectFiles
from codebase_rag.tools.file_editor import FileEditor
from codebase_rag.tools.file_reader import FileReader
from codebase_rag.tools.file_writer import FileWriter


def _create_dir_link(link: Path, target: Path) -> None:
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.fixture
def workspace(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "project"
    outside = tmp_path / "outside"
    (root / "race").mkdir(parents=True)
    outside.mkdir()
    (root / "race" / "target.py").write_text("original = True\n", encoding="utf-8")
    (outside / "target.py").write_text("EXTERNAL_SECRET = True\n", encoding="utf-8")
    return root, outside


def swap_after_resolution(
    monkeypatch: pytest.MonkeyPatch, root: Path, replacement_dir: Path, *, leaf: bool
) -> Callable[[], int]:
    original_resolve = Path.resolve
    target = root / "race" / "target.py"
    swaps = 0

    def racing_resolve(self: Path, strict: bool = False) -> Path:
        nonlocal swaps
        resolved = original_resolve(self, strict=strict)
        if self == target and swaps == 0:
            swaps += 1
            if leaf:
                target.rename(target.with_suffix(".saved"))
                target.symlink_to(replacement_dir / target.name)
            else:
                (root / "race").rename(root / "saved")
                _create_dir_link(root / "race", replacement_dir)
        return resolved

    monkeypatch.setattr(Path, "resolve", racing_resolve)
    return lambda: swaps


@pytest.mark.parametrize("leaf", [False, True], ids=["parent", "leaf"])
@pytest.mark.parametrize(
    "operation", ["read", "create", "edit", "surgical", "patch", "ast", "pagination"]
)
async def test_tools_refuse_replacement_after_resolution(
    workspace: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    leaf: bool,
) -> None:
    if leaf and sys.platform == "win32":
        pytest.skip("Unprivileged Windows runners cannot create file symlinks")
    root, outside = workspace
    files = ProjectFiles(root)
    reader = FileReader(files=files)
    writer = FileWriter(files=files)
    editor = FileEditor(files=files)
    registry = MCPToolsRegistry(str(root), MagicMock())
    swaps = swap_after_resolution(monkeypatch, root, outside, leaf=leaf)
    target = "race/target.py"
    try:
        if operation == "read":
            result = await reader.read_file(target)
            assert result.error_message
            assert result.content is None
        elif operation == "create":
            result = await writer.create_file(target, "changed\n")
            assert not result.success
        elif operation == "edit":
            result = await editor.edit_file(target, "changed\n")
            assert not result.success
        elif operation == "surgical":
            assert not editor.replace_code_block(target, "True", "False")
        elif operation == "patch":
            patches = editor.dmp.patch_make("original = True\n", "original = False\n")
            assert not editor.apply_patch_to_file(
                target, editor.dmp.patch_toText(patches)
            )
        elif operation == "ast":
            with pytest.raises((ValueError, OSError)):
                editor.get_ast(target)
        else:
            content = await registry.read_file(target, offset=0, limit=1)
            assert "Error:" in content
            assert "EXTERNAL_SECRET" not in content
        assert swaps() == 1
        assert (outside / "target.py").read_text(encoding="utf-8") == (
            "EXTERNAL_SECRET = True\n"
        )
        saved = root / "race" / "target.saved" if leaf else root / "saved" / "target.py"
        assert saved.read_text(encoding="utf-8") == "original = True\n"
    finally:
        files.close()
        registry.project_files.close()


@pytest.mark.parametrize("operation", ["create", "edit", "surgical", "patch"])
async def test_tools_refuse_in_root_git_swap_after_validation(
    workspace: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    root, _ = workspace
    git_dir = root / ".git"
    git_dir.mkdir()
    git_target = git_dir / "target.py"
    git_target.write_text("original = True\n", encoding="utf-8")
    files = ProjectFiles(root)
    writer = FileWriter(files=files)
    editor = FileEditor(files=files)
    swaps = swap_after_resolution(monkeypatch, root, git_dir, leaf=False)
    target = "race/target.py"
    try:
        if operation == "create":
            result = await writer.create_file(target, "pwned\n")
            assert not result.success
        elif operation == "edit":
            result = await editor.edit_file(target, "pwned\n")
            assert not result.success
        elif operation == "surgical":
            assert not editor.replace_code_block(target, "True", "False")
        else:
            patches = editor.dmp.patch_make("original = True\n", "original = False\n")
            assert not editor.apply_patch_to_file(
                target, editor.dmp.patch_toText(patches)
            )
        assert swaps() == 1
        assert git_target.read_text(encoding="utf-8") == "original = True\n"
    finally:
        files.close()


@pytest.mark.parametrize("operation", ["surgical", "patch"])
def test_read_modify_write_keeps_original_file_handle(
    workspace: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    root, outside = workspace
    editor = FileEditor(str(root))
    real_patch_apply = editor.dmp.patch_apply
    swaps = 0

    def racing_patch_apply(patches: object, text: str) -> tuple[str, list[bool]]:
        nonlocal swaps
        result = real_patch_apply(patches, text)
        if sys.platform == "win32":
            # Windows forbids renaming a directory with an open child handle,
            # while FILE_SHARE_DELETE allows renaming the open leaf file itself.
            (root / "race" / "target.py").rename(root / "race" / "target.saved")
            (root / "race" / "target.py").write_text("DECOY = True\n", encoding="utf-8")
        else:
            (root / "race").rename(root / "saved")
            (root / "race").symlink_to(outside, target_is_directory=True)
        swaps += 1
        return result

    monkeypatch.setattr(editor.dmp, "patch_apply", racing_patch_apply)
    try:
        if operation == "surgical":
            assert editor.replace_code_block("race/target.py", "True", "False")
        else:
            patches = editor.dmp.patch_make("original = True\n", "original = False\n")
            assert editor.apply_patch_to_file(
                "race/target.py", editor.dmp.patch_toText(patches)
            )
        assert swaps == 1
        if sys.platform == "win32":
            assert (root / "race" / "target.saved").read_text(encoding="utf-8") == (
                "original = False\n"
            )
            assert (root / "race" / "target.py").read_text(encoding="utf-8") == (
                "DECOY = True\n"
            )
        else:
            assert (root / "saved" / "target.py").read_text(encoding="utf-8") == (
                "original = False\n"
            )
        assert (outside / "target.py").read_text(encoding="utf-8") == (
            "EXTERNAL_SECRET = True\n"
        )
    finally:
        editor.files.close()


async def test_mcp_file_tools_share_pinned_root(workspace: tuple[Path, Path]) -> None:
    root, _ = workspace
    registry = MCPToolsRegistry(str(root), MagicMock())
    try:
        assert registry.file_reader.files is registry.project_files
        assert registry.file_writer.files is registry.project_files
        assert registry.file_editor.files is registry.project_files
        assert await registry.read_file("race/target.py") == "original = True\n"
        assert await registry.read_file("race/target.py", limit=1) == (
            "# Lines 1-1 of 1\noriginal = True\n"
        )
    finally:
        registry.project_files.close()


async def test_mcp_read_file_does_not_repin_replaced_root(
    workspace: tuple[Path, Path],
) -> None:
    from codebase_rag.workspaces import WorkspaceConfig, WorkspaceRepo

    root, outside = workspace
    ws = WorkspaceConfig(
        name="ws",
        repos=[WorkspaceRepo(path=str(root), project_name="proj__1111")],
    )
    registry = MCPToolsRegistry(str(root), MagicMock())
    ws_registry = MCPToolsRegistry(str(root), MagicMock(), workspace=ws)
    try:
        saved_root = root.with_name("saved-project")
        root.rename(saved_root)
        _create_dir_link(root, outside)
        for reg in (registry, ws_registry):
            direct = await reg.read_file("target.py")
            paginated = await reg.read_file("target.py", offset=0, limit=1)
            assert "EXTERNAL_SECRET" not in direct
            assert "EXTERNAL_SECRET" not in paginated
            assert "Error:" in direct
            assert "Error:" in paginated
    finally:
        registry.project_files.close()
        ws_registry.project_files.close()


async def test_mcp_write_and_undo_refuse_replaced_root_and_rollback_uses_pinned_root(
    workspace: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = workspace
    registry = MCPToolsRegistry(str(root), MagicMock())
    try:
        saved_root = root.with_name("saved-project")
        if sys.platform != "win32":
            # 1. On POSIX, if the root is renamed and replaced before history
            # recording fails, rollback restores the pinned original tree via
            # ProjectFiles and never touches the replacement directory.
            def fail_and_swap(*args: object, **kwargs: object) -> None:
                root.rename(saved_root)
                root.mkdir()
                (root / "race").mkdir()
                (root / "race" / "target.py").write_text(
                    "REPLACEMENT\n", encoding="utf-8"
                )
                raise RuntimeError("history failed")

            tx_module = importlib.import_module("codebase_rag.editing.transaction")
            monkeypatch.setattr(tx_module, "record_file_mutation", fail_and_swap)
            with pytest.raises(RuntimeError, match="history failed"):
                registry._write_file_and_record("race/target.py", "updated\n")
            assert (root / "race" / "target.py").read_text(encoding="utf-8") == (
                "REPLACEMENT\n"
            )
            assert (saved_root / "race" / "target.py").read_text(encoding="utf-8") == (
                "original = True\n"
            )
        else:
            root.rename(saved_root)
            root.mkdir()
            (root / "race").mkdir()
            (root / "race" / "target.py").write_text("REPLACEMENT\n", encoding="utf-8")

        # 2. On all platforms, write, surgical edit, and undo refuse a replaced root.
        write_res = await registry.write_file("race/target.py", "blocked\n")
        assert "Error:" in write_res
        surgical_res = await registry.surgical_replace_code(
            "race/target.py", "REPLACEMENT", "BLOCKED"
        )
        assert "Error:" in surgical_res
        undo_res = await registry.edits_undo(count=1)
        assert isinstance(undo_res, dict)
        assert "error" in undo_res
        assert (root / "race" / "target.py").read_text(encoding="utf-8") == (
            "REPLACEMENT\n"
        )
    finally:
        registry.project_files.close()


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX file symlinks")
async def test_mcp_write_and_surgical_edit_through_in_root_symlink(
    workspace: tuple[Path, Path],
) -> None:
    root, _ = workspace
    real_file = root / "race" / "target.py"
    alias = root / "alias.py"
    alias.symlink_to(real_file)
    registry = MCPToolsRegistry(str(root), MagicMock())
    try:
        written = await registry.write_file("alias.py", "value = 1\n")
        assert "Error:" not in written
        assert real_file.read_text(encoding="utf-8") == "value = 1\n"
        assert alias.is_symlink()

        edited = await registry.surgical_replace_code(
            "alias.py", "value = 1", "value = 2"
        )
        assert "Error:" not in edited
        assert real_file.read_text(encoding="utf-8") == "value = 2\n"
        assert alias.is_symlink()

        undone = await registry.edits_undo(count=1)
        assert isinstance(undone, dict)
        assert "error" not in undone
        assert real_file.read_text(encoding="utf-8") == "value = 1\n"
        assert alias.is_symlink()
    finally:
        registry.project_files.close()


async def test_unsupported_platform_refuses_all_file_operations(
    workspace: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = workspace
    monkeypatch.setattr(secure_files.sys, "platform", "plan9")
    monkeypatch.setattr(secure_files, "_os_name", lambda: "plan9")
    files = ProjectFiles(root)
    reader = FileReader(files=files)
    writer = FileWriter(files=files)
    editor = FileEditor(files=files)
    registry = MCPToolsRegistry(str(root), MagicMock())
    try:
        read = await reader.read_file("race/target.py")
        assert read.error_message
        assert read.content is None
        created = await writer.create_file("new.py", "changed\n")
        assert not created.success
        assert created.error_message
        edited = await editor.edit_file("race/target.py", "changed\n")
        assert not edited.success
        assert edited.error_message
        assert not editor.replace_code_block("race/target.py", "True", "False")
        patches = editor.dmp.patch_make("original = True\n", "changed\n")
        assert not editor.apply_patch_to_file(
            "race/target.py", editor.dmp.patch_toText(patches)
        )
        with pytest.raises(OSError):
            editor.get_ast("race/target.py")
        assert "Error:" in await registry.read_file("race/target.py", limit=1)
        assert not (root / "new.py").exists()
        assert (root / "race" / "target.py").read_text(encoding="utf-8") == (
            "original = True\n"
        )
    finally:
        files.close()
        registry.project_files.close()


@pytest.mark.parametrize("tool", ["write_file", "surgical_replace_code"])
async def test_an_edit_that_cannot_be_read_back_is_taken_back(
    workspace: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    # The history entry needs what the edit left on disk. Without the entry
    # there is no undo, so the edit must not stay (CodeRabbit, PR #4268).
    root, _ = workspace
    target = root / "race" / "target.py"
    original = target.read_text(encoding="utf-8")
    registry = MCPToolsRegistry(str(root), MagicMock())
    try:
        real_read = registry.project_files.read_bytes

        def unreadable_once_edited(path: str | Path, *, resolve: bool = True) -> bytes:
            if target.read_text(encoding="utf-8") != original:
                raise PermissionError(13, "Permission denied", str(path))
            return real_read(path, resolve=resolve)

        monkeypatch.setattr(
            registry.project_files, "read_bytes", unreadable_once_edited
        )
        if tool == "write_file":
            result = await registry.write_file("race/target.py", "updated\n")
        else:
            result = await registry.surgical_replace_code(
                "race/target.py", "True", "False"
            )
    finally:
        registry.project_files.close()

    assert "Error:" in result
    assert target.read_text(encoding="utf-8") == original
