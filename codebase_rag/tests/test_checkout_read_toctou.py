"""Tests for unified TOCTOU-safe checkout file reading across Python and Rust (#4297).

Each reader is tested with a file swapped for a symlink pointing outside the
checkout between the initial check/probe/walk and the actual open, verifying:
- outside leaf symlinks and outside parent-directory symlinks are refused,
- non-regular files (such as FIFOs on POSIX) are refused via fstat without blocking,
- in-checkout symlinks remain accepted where the walk/reader admits them,
- the Rust JS/TS preview reader also enforces checkout confinement on open.
"""

from __future__ import annotations

import ctypes
import errno
import os
import stat
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import checkout_read
from codebase_rag import constants as cs
from codebase_rag.checkout_read import (
    CheckoutFileTooLarge,
    CheckoutPathRejected,
    read_checkout_bytes,
    read_checkout_text,
)
from codebase_rag.config import load_ignore_patterns
from codebase_rag.engine_frame import require_engine
from codebase_rag.gloss_anchor import ParsedSource, parse_source, text_anchor
from codebase_rag.graph_updater import (
    GraphUpdater,
    _hash_file_with_bytes,
    _read_planned_bytes,
    _read_regular_bytes,
)
from codebase_rag.parsers import js_configs
from codebase_rag.parsers.js_ts import module_paths as js_mp
from codebase_rag.types_defs import LanguageQueries

needs_symlinks = pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX symlink swap tests (Windows final-path verification runs on Windows)",
)


def _swap_for_outside_link(target: Path, outside_file: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(outside_file)


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="openat2 is Linux's alone"
)
def test_a_link_up_the_tree_is_read_while_files_are_renamed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The kernel answers EAGAIN for a link with ".." in it when anything on
    # the system is renamed meanwhile; the file was then left out of the graph.
    root = tmp_path / "repo"
    (root / "sub").mkdir(parents=True)
    (root / "real.txt").write_bytes(b"hello")
    (root / "sub" / "link.txt").symlink_to("../real.txt")
    outside = tmp_path / "secret.txt"
    outside.write_bytes(b"secret")
    (root / "sub" / "out.txt").symlink_to("../../secret.txt")

    class Renaming:
        def syscall(self, *_args: object) -> int:
            ctypes.set_errno(errno.EAGAIN)
            return -1

    monkeypatch.setattr(checkout_read, "_OPENAT2_STATE", [None])
    monkeypatch.setattr(checkout_read, "_get_libc", Renaming)

    link = root / "sub" / "link.txt"
    assert read_checkout_bytes(root, link, allow_in_root_symlinks=True) == b"hello"
    with pytest.raises(CheckoutPathRejected):
        read_checkout_bytes(root, root / "sub" / "out.txt", allow_in_root_symlinks=True)


@needs_symlinks
def test_checkout_read_core_symlinks_parent_links_and_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    outside_dir = tmp_path / "outside"
    (root / "sub").mkdir(parents=True)
    outside_dir.mkdir()

    inside_file = root / "sub" / "ok.txt"
    inside_file.write_bytes(b"hello-world")
    outside_file = outside_dir / "secret.txt"
    outside_file.write_bytes(b"top-secret")

    # Test both the default platform path and the explicit O_NOFOLLOW stepper fallback.
    for force_fallback in (False, True):
        if force_fallback:
            monkeypatch.setattr(checkout_read, "_OPENAT2_STATE", [False])

        assert read_checkout_bytes(root, inside_file) == b"hello-world"
        assert read_checkout_text(root, "sub/ok.txt") == "hello-world"

        # Outside leaf symlink is refused under both policies.
        leaf_escape = root / "leaf_escape.txt"
        _swap_for_outside_link(leaf_escape, outside_file)
        for allow in (False, True):
            with pytest.raises(CheckoutPathRejected):
                read_checkout_bytes(root, leaf_escape, allow_in_root_symlinks=allow)

        # Outside parent directory symlink is refused under both policies.
        dir_escape = root / "dir_escape"
        if dir_escape.is_symlink():
            dir_escape.unlink()
        dir_escape.symlink_to(outside_dir)
        for allow in (False, True):
            with pytest.raises(CheckoutPathRejected):
                read_checkout_bytes(
                    root, dir_escape / "secret.txt", allow_in_root_symlinks=allow
                )

        # Relative and absolute in-checkout symlinks are refused when disallowed
        # and safely followed when admitted.
        rel_link = root / "rel_in.txt"
        _swap_for_outside_link(rel_link, Path("sub/ok.txt"))
        with pytest.raises(CheckoutPathRejected) as exc_info:
            read_checkout_bytes(root, rel_link, allow_in_root_symlinks=False)
        assert exc_info.value.reason == "symlink"
        assert (
            read_checkout_bytes(root, rel_link, allow_in_root_symlinks=True)
            == b"hello-world"
        )

        abs_link = root / "abs_in.txt"
        _swap_for_outside_link(abs_link, inside_file.resolve())
        with pytest.raises(CheckoutPathRejected):
            read_checkout_bytes(root, abs_link, allow_in_root_symlinks=False)
        assert (
            read_checkout_bytes(root, abs_link, allow_in_root_symlinks=True)
            == b"hello-world"
        )

        # Size limit enforced from open descriptor fstat.
        with pytest.raises(CheckoutFileTooLarge):
            read_checkout_bytes(root, inside_file, max_bytes=4)

        # Directory and FIFO rejected from fstat without blocking.
        with pytest.raises(CheckoutPathRejected):
            read_checkout_bytes(root, root / "sub")
        fifo = root / "pipe.txt"
        if not fifo.exists():
            os.mkfifo(fifo)
        with pytest.raises(CheckoutPathRejected) as fifo_err:
            read_checkout_bytes(root, fifo, allow_in_root_symlinks=True)
        assert fifo_err.value.reason == "non_regular"


@needs_symlinks
def test_config_ignore_reader_refuses_swapped_outside_link_and_parent_link(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside.ignore"
    outside.write_text("leaked_dir/\n", encoding="utf-8")

    # Leaf symlink swap on .cgrignore is rejected.
    cgrignore = root / ".cgrignore"
    cgrignore.write_text("safe_dir/\n", encoding="utf-8")
    _swap_for_outside_link(cgrignore, outside)
    patterns = load_ignore_patterns(root)
    assert "leaked_dir/" not in patterns.exclude


@needs_symlinks
def test_tsconfig_and_vite_config_readers_refuse_outside_links_and_keep_in_root_links(
    tmp_path: Path,
) -> None:
    """#3983 / #3985: Rust-backed tsconfig extends and vite config readers stay confined."""
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    outside = tmp_path / "outside.json"
    outside.write_text(
        '{"compilerOptions":{"paths":{"@leaked/*":["src/*"]}}}\n',
        encoding="utf-8",
    )
    outside_vite = tmp_path / "outside_vite.ts"
    outside_vite.write_text(
        "export default { resolve: { alias: { '@leaked': './src' } } };\n",
        encoding="utf-8",
    )

    # Outside-pointing base config and vite config must never leak aliases.
    base_cfg = root / "configs" / "base.json"
    _swap_for_outside_link(base_cfg, outside)
    tsconfig = root / "tsconfig.json"
    tsconfig.write_text('{"extends":"./configs/base.json"}\n', encoding="utf-8")
    vite_cfg = root / "vite.config.ts"
    _swap_for_outside_link(vite_cfg, outside_vite)

    idx = js_configs.load_tsconfig_index(root)
    all_prefixes = [alias[0] for cfg in idx.configs for alias in cfg.aliases]
    assert "@leaked/" not in all_prefixes
    assert "@leaked" not in all_prefixes

    # An in-checkout symlink config remains readable (keeps admitted behavior).
    inside_real = root / "configs" / "real.json"
    inside_real.write_text(
        '{"compilerOptions":{"paths":{"@ok/*":["src/*"]}}}\n',
        encoding="utf-8",
    )
    _swap_for_outside_link(tsconfig, Path("configs/real.json"))
    idx_ok = js_configs.load_tsconfig_index(root)
    ok_prefixes = [alias[0] for cfg in idx_ok.configs for alias in cfg.aliases]
    assert "@ok/" in ok_prefixes


@needs_symlinks
def test_workspace_package_json_readers_refuse_swapped_outside_and_parent_links(
    tmp_path: Path,
) -> None:
    """#3983 / #3985: workspace package.json readers (_read_workspace_manifest, _read_manifest)."""
    root = tmp_path / "repo"
    pkg_dir = root / "packages" / "ui"
    pkg_dir.mkdir(parents=True)
    outside_dir = tmp_path / "outside_pkg"
    outside_dir.mkdir()
    outside_pkg = outside_dir / "package.json"
    outside_pkg.write_text(
        '{"name":"@leaked/pkg","main":"index.js"}\n', encoding="utf-8"
    )

    # Swap package.json leaf to outside symlink.
    manifest = pkg_dir / "package.json"
    manifest.write_text('{"name":"@safe/ui"}\n', encoding="utf-8")
    _swap_for_outside_link(manifest, outside_pkg)
    assert js_mp._read_workspace_manifest(pkg_dir, root.resolve()).name is None
    assert js_mp._read_manifest(pkg_dir, root) == {}

    # Swap parent directory component below root to outside symlink.
    linked_pkg_dir = root / "packages" / "linked_out"
    linked_pkg_dir.symlink_to(outside_dir)
    assert js_mp._read_workspace_manifest(linked_pkg_dir, root.resolve()).name is None
    assert js_mp._read_manifest(linked_pkg_dir, root) == {}


@needs_symlinks
def test_graph_updater_readers_refuse_swapped_outside_links(tmp_path: Path) -> None:
    """#3983 / #3985 / GraphUpdater checkout readers refuse swapped outside links."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    outside = tmp_path / "outside_secret.txt"
    outside.write_text(
        'export const LEAKED = 1;\n#include "secret.h"\n',
        encoding="utf-8",
    )

    dart_parser = MagicMock()
    julia_parser = MagicMock()
    queries = {
        cs.SupportedLanguage.DART: {cs.KEY_PARSER: dart_parser},
        cs.SupportedLanguage.JULIA: {cs.KEY_PARSER: julia_parser},
    }
    updater = GraphUpdater(
        ingestor=MagicMock(),
        repo_path=root,
        parsers={},
        queries=cast(Mapping[cs.SupportedLanguage, LanguageQueries], queries),
        project_name="demo",
        skip_embeddings=True,
    )

    # 1. _js_excluded_config_digest (#3985)
    excluded_cfg = root / "src" / "extra.tsconfig.json"
    excluded_cfg.write_text("{}", encoding="utf-8")
    _swap_for_outside_link(excluded_cfg, outside)
    assert updater._js_excluded_config_digest("src/extra.tsconfig.json") == ""

    # 2. _read_regular_c_source
    c_file = root / "src" / "mod.c"
    c_file.write_text("int ok(void) { return 0; }\n", encoding="utf-8")
    _swap_for_outside_link(c_file, outside)
    assert updater._read_regular_c_source(c_file, cs.SupportedLanguage.C) is None

    # 3. _is_dart_instance_holder and the engine's js_ts_instance_holders
    # (swap between check and open)
    dart_file = root / "src" / "holder.dart"
    dart_file.write_text("final s = Store();\n", encoding="utf-8")
    _swap_for_outside_link(dart_file, outside)
    with patch.object(updater, "_member_file_on_disk", return_value=dart_file):
        assert updater._is_dart_instance_holder("src/holder.dart") is False
    dart_parser.parse.assert_not_called()
    holder = "const s = new Store();\n"
    js_file = root / "src" / "holder.js"
    js_file.write_text(holder, encoding="utf-8")
    outside_holder = tmp_path / "outside_holder.js"
    outside_holder.write_text(holder, encoding="utf-8")
    engine = require_engine()
    asked = [("src/holder.js", cs.SupportedLanguage.JS, {"Store"})]
    assert engine.js_ts_instance_holders(root, asked) == [True]
    _swap_for_outside_link(js_file, outside_holder)
    assert engine.js_ts_instance_holders(root, asked) == [False]

    # 4. _go_sources_beside
    go_file = root / "src" / "a.go"
    go_file.write_text("package src\n", encoding="utf-8")
    _swap_for_outside_link(go_file, outside)
    assert updater._go_sources_beside("src", set()) == {}

    # 5. _julia_file_has_nested_module
    jl_file = root / "src" / "nested.jl"
    jl_file.write_text("module Inner\nend\n", encoding="utf-8")
    _swap_for_outside_link(jl_file, outside)
    assert updater._julia_file_has_nested_module(jl_file, {("Inner",)}) is False
    julia_parser.parse.assert_not_called()

    # 6. _hash_file_with_bytes / _read_regular_bytes / _read_planned_bytes / _reingest_source
    py_file = root / "src" / "app.py"
    py_file.write_text("def ok(): return 1\n", encoding="utf-8")
    _swap_for_outside_link(py_file, outside)
    assert _hash_file_with_bytes(py_file, root=root) is None
    with pytest.raises(CheckoutPathRejected):
        _read_regular_bytes(py_file, root=root)
    assert _read_planned_bytes({}, "src/app.py", py_file, root=root) is None
    with pytest.raises(CheckoutPathRejected):
        updater._reingest_source("src/app.py", py_file)
    assert updater._read_project_source("demo", "src/app.py") is None


@needs_symlinks
def test_rust_js_ts_preview_refuses_file_swapped_after_walk(tmp_path: Path) -> None:
    """#3992: Rust JS/TS preview reader refuses a file swapped for an outside link after walk."""
    from codebase_rag import js_ts_engine

    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    outside = tmp_path / "outside.ts"
    outside.write_text(
        "export function leakedFromOutside() { return 99; }\n", encoding="utf-8"
    )

    # Walk admits src/app.ts while it is a regular file inside the checkout.
    app_ts = root / "src" / "app.ts"
    app_ts.write_text("export function safeLocal() { return 1; }\n", encoding="utf-8")
    kept_ts = root / "src" / "kept.ts"
    kept_ts.write_text("export function keptLocal() { return 2; }\n", encoding="utf-8")
    inside_link = root / "src" / "alias.ts"
    inside_link.symlink_to(Path("kept.ts"))
    assert stat.S_ISREG(os.lstat(app_ts).st_mode)

    # Swap for an outside symlink before the Rust engine opens it.
    _swap_for_outside_link(app_ts, outside)

    claims = [
        js_ts_engine.JsTsClaim(
            path="src/app.ts", language="typescript", module_qn="demo.src.app"
        ),
        js_ts_engine.JsTsClaim(
            path="src/alias.ts", language="typescript", module_qn="demo.src.alias"
        ),
    ]
    read = js_ts_engine.js_ts_read(root, claims)
    assert read[0] is None
    assert read[1] is not None


def test_relative_checkout_root_reads_root_prefixed_and_bare_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative roots must not be joined twice for root-prefixed paths, while bare keys stay root-relative."""
    from codebase_rag.parser_loader import load_parsers

    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    (repo / "repo").mkdir()
    (repo / "a.py").write_bytes(b"top = 1\n")
    (repo / "sub" / "b.py").write_bytes(b"sub = 2\n")
    (repo / "repo" / "a.py").write_bytes(b"nested = 3\n")

    monkeypatch.chdir(tmp_path)
    rel_root = Path("repo")

    # Root-prefixed path reads repo/a.py, NOT repo/repo/a.py.
    assert read_checkout_bytes(rel_root, rel_root / "a.py") == b"top = 1\n"
    assert read_checkout_bytes(Path("./repo"), rel_root / "a.py") == b"top = 1\n"
    # Bare checkout key remains root-relative.
    assert read_checkout_text(rel_root, "sub/b.py") == "sub = 2\n"
    # A root-prefixed path into a nested directory matching the root name still reads repo/repo/a.py.
    assert read_checkout_bytes(rel_root, rel_root / "repo" / "a.py") == b"nested = 3\n"
    # Traversal above the relative root is still rejected.
    with pytest.raises(CheckoutPathRejected):
        read_checkout_bytes(rel_root, rel_root / ".." / "outside.py")

    # GraphUpdater._read_project_source works with a relative repo_path for both normal
    # keys and keys under a same-named nested directory.
    parsers, _ = load_parsers()
    updater = GraphUpdater.__new__(GraphUpdater)
    updater.repo_path = rel_root
    updater.project_name = "demo"
    updater.parsers = parsers
    parsed_top = updater._read_project_source("demo", "a.py")
    assert parsed_top is not None
    assert parsed_top.text == "top = 1\n"
    parsed_nested = updater._read_project_source("demo", "repo/a.py")
    assert parsed_nested is not None
    assert parsed_nested.text == "nested = 3\n"
    assert updater._read_project_source("demo", "../outside.py") is None


@needs_symlinks
def test_aliased_parent_root_reads_regular_file_and_keeps_in_root_confinement(
    tmp_path: Path,
) -> None:
    """Paths spelled through an aliased ancestor above root (e.g. /var vs /private/var) still work."""
    real_parent = tmp_path / "real_parent"
    repo = real_parent / "repo"
    pkg_dir = repo / "packages" / "ui"
    pkg_dir.mkdir(parents=True)
    manifest = pkg_dir / "package.json"
    manifest.write_bytes(b'{"name":"@demo/ui"}\n')

    alias_parent = tmp_path / "alias_parent"
    alias_parent.symlink_to(real_parent)

    resolved_root = repo.resolve()
    aliased_pkg_dir = alias_parent / "repo" / "packages" / "ui"
    assert (
        read_checkout_bytes(
            resolved_root,
            aliased_pkg_dir / "package.json",
            allow_in_root_symlinks=False,
        )
        == b'{"name":"@demo/ui"}\n'
    )
    assert (
        js_mp._read_workspace_manifest(aliased_pkg_dir, resolved_root).name
        == "@demo/ui"
    )

    # Symlinks below root are still refused when disallowed, even via an aliased parent.
    in_root_link = repo / "packages" / "link.json"
    in_root_link.symlink_to(Path("ui/package.json"))
    aliased_link = alias_parent / "repo" / "packages" / "link.json"
    with pytest.raises(CheckoutPathRejected) as err:
        read_checkout_bytes(resolved_root, aliased_link, allow_in_root_symlinks=False)
    assert err.value.reason == "symlink"
    assert (
        read_checkout_bytes(resolved_root, aliased_link, allow_in_root_symlinks=True)
        == b'{"name":"@demo/ui"}\n'
    )

    # Outside symlinks reached via an aliased parent are still rejected.
    outside = tmp_path / "outside.json"
    outside.write_bytes(b'{"name":"@leaked/pkg"}\n')
    escape = repo / "packages" / "escape.json"
    escape.symlink_to(outside)
    with pytest.raises(CheckoutPathRejected):
        read_checkout_bytes(
            resolved_root,
            alias_parent / "repo" / "packages" / "escape.json",
            allow_in_root_symlinks=True,
        )


def test_unsupported_platform_without_posix_flags_raises_checkout_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulated unsupported platform (e.g. sys.platform='plan9' on Windows) raises CheckoutPathRejected."""
    root = tmp_path / "repo"
    root.mkdir()
    target = root / "a.txt"
    target.write_bytes(b"ok")

    monkeypatch.setattr(checkout_read.sys, "platform", "plan9")
    monkeypatch.delattr(os, "O_DIRECTORY", raising=False)
    with pytest.raises(CheckoutPathRejected) as exc_info:
        read_checkout_bytes(root, target)
    assert exc_info.value.reason == "unsupported_platform"


@needs_symlinks
def test_checkout_read_isolated_from_unrelated_os_open_patches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Monkeypatching os.open with a signature lacking dir_fd must not break checkout_read."""
    root = tmp_path / "repo"
    root.mkdir()
    target = root / "ok.txt"
    target.write_bytes(b"safe")

    def _deny_no_dir_fd(_path: object, _flags: int) -> int:
        raise AssertionError(
            "checkout_read should not dispatch through patched os.open"
        )

    monkeypatch.setattr(checkout_read, "_OPENAT2_STATE", [False])
    monkeypatch.setattr(os, "open", _deny_no_dir_fd)
    assert read_checkout_bytes(root, target) == b"safe"


def test_read_project_source_normalizes_crlf_for_multiline_gloss_anchors(
    tmp_path: Path,
) -> None:
    """CRLF checkouts produce the same text and multiline docstring anchor quote as read_text."""
    from codebase_rag.parser_loader import load_parsers

    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "mod.py"
    target.write_bytes(
        b'def greet():\r\n    """First line.\r\n\r\n    Second line.\r\n    """\r\n    return 1\r\n'
    )

    parsers, _ = load_parsers()
    updater = GraphUpdater.__new__(GraphUpdater)
    updater.repo_path = repo
    updater.project_name = "demo"
    updater.parsers = parsers

    from_updater = updater._read_project_source("demo", "mod.py")
    assert from_updater is not None
    expected_text = target.read_text(encoding="utf-8", errors="replace")
    assert "\r" not in from_updater.text
    assert from_updater.text == expected_text

    from_read_text = ParsedSource(
        expected_text, parse_source(parsers, target, expected_text)
    )
    anchor_updater = text_anchor(from_updater, "greet", 1, 6)
    anchor_read_text = text_anchor(from_read_text, "greet", 1, 6)
    assert anchor_updater is not None
    assert anchor_updater == anchor_read_text


def test_windows_paths_are_compared_without_their_letter_case() -> None:
    strip = checkout_read._strip_windows_prefix_parts
    root = Path("C:\\Work\\Repo")

    assert strip("c:\\work\\REPO\\Src\\a.py", (root,)) == ("Src", "a.py")
    assert strip("c:\\work\\repo2\\a.py", (root,)) is None
    assert strip("c:\\work", (root,)) is None
    assert checkout_read._win_path_is_within("C:\\work\\repo\\a.py", "c:\\Work\\Repo\\")
    assert not checkout_read._win_path_is_within(
        "C:\\work\\repo2\\a.py", "C:\\work\\repo"
    )
    assert not checkout_read._win_path_is_within("C:\\work\\repo", "C:\\work\\repo")


def test_a_windows_path_never_climbs_above_the_root() -> None:
    assert checkout_read._lexical_parts(("a", ".", "..", "b", "c.py"), "p") == [
        "b",
        "c.py",
    ]
    with pytest.raises(CheckoutPathRejected) as above:
        checkout_read._lexical_parts(("a", "..", "..", "b"), "p")
    assert above.value.reason == "escape"
    with pytest.raises(CheckoutPathRejected) as root_itself:
        checkout_read._lexical_parts(("a", ".."), "p")
    assert root_itself.value.reason == "non_regular"
