from __future__ import annotations

import os
from pathlib import Path, PurePath

from loguru import logger

from ... import constants as cs
from ... import logs as ls
from ...utils.path_utils import is_regular_file, is_utf8_name, rglob_files


def _module_directive(gomod: Path) -> str | None:
    # The module path is the sole `module <path>` directive; no parenthesised
    # form exists for it, so a line scan suffices. ValueError covers
    # UnicodeDecodeError on a non-UTF-8 go.mod; skip it rather than crash indexing.
    # Found by `rglob_files`, not the indexer's walk, so a pipe of this name, or a
    # link to one, reaches here, and the read below would block on it for
    # good (#3721).
    if not is_regular_file(gomod):
        return None
    try:
        text = gomod.read_text(encoding=cs.ENCODING_UTF8)
    except (OSError, ValueError):
        return None
    for line in text.splitlines():
        parts = line.split(cs.GO_MOD_COMMENT_PREFIX, 1)[0].split()
        if len(parts) >= 2 and parts[0] == cs.GO_KEYWORD_MODULE:
            return parts[1]
    return None


def module_folder_kept(rel_dir: PurePath) -> bool:
    """Whether the module discovery keeps a go.mod in the folder at `rel_dir`
    from the repository's root: not one the walk leaves out for its name,
    whose path would reach the import map, which cannot store it (#3722)."""
    return not any(
        part in cs.IGNORE_PATTERNS or not is_utf8_name(part) for part in rel_dir.parts
    )


def discover_go_module_paths(repo_path: Path) -> list[tuple[str, str, Path]]:
    # Go import paths are module-path-prefixed (github.com/acme/tool/pkg), so no
    # local import matches a repo-relative qn directly. Map every go.mod module
    # directive (root module plus nested workspace submodules) to the dotted
    # directory that anchors it, plus the anchoring directory itself (kept as a
    # real Path so directory names containing dots stay unambiguous); longest
    # module path first so a nested module shadows an enclosing one on shared
    # prefixes.
    mappings: list[tuple[str, str, Path]] = []
    for gomod in rglob_files(repo_path, cs.DEP_FILE_GOMOD):
        rel_dir = gomod.parent.relative_to(repo_path)
        if not module_folder_kept(rel_dir):
            continue
        if module_path := _module_directive(gomod):
            dotted = (
                ""
                if rel_dir == Path()
                else str(rel_dir).replace(os.sep, cs.SEPARATOR_DOT)
            )
            mappings.append((module_path, dotted, gomod.parent))
            logger.debug(ls.IMP_GO_MODULE_PATH, module=module_path, path=dotted)
    # Deterministic order: longest module path first, then lexicographic, so
    # duplicate module directives resolve the same way on every run and
    # platform.
    mappings.sort(key=lambda m: (-len(m[0]), m[0], m[1]))
    return mappings


def _has_importable_root_package(anchor: Path) -> bool:
    # True when a .go file directly in `anchor` declares a non-main package.
    # Listed here, not by the indexer's walk, so a pipe with that suffix must
    # be left out here: the read below would block on it for good (#3721).
    try:
        go_files = [
            p for p in anchor.iterdir() if p.suffix == cs.EXT_GO and is_regular_file(p)
        ]
    except OSError:
        return False
    for path in go_files:
        try:
            text = path.read_text(encoding=cs.ENCODING_UTF8)
        except (OSError, ValueError):
            continue
        clause = _root_package_clause(text)
        if clause is not None and clause != cs.GO_PACKAGE_MAIN:
            return True
    return False


# A package clause follows only comments and build constraints, so a file's
# head holds it; a generated file can run to megabytes.
_PACKAGE_CLAUSE_SCAN_BYTES = 64 * 1024


def read_package_clause(path: Path) -> str | None:
    """The `package` clause of the Go file at `path`, read without a parse;
    None when the file is unreadable or its head holds no clause."""
    try:
        with path.open("rb") as handle:
            head = handle.read(_PACKAGE_CLAUSE_SCAN_BYTES)
    except OSError:
        return None
    return _root_package_clause(head.decode(cs.ENCODING_UTF8, errors="replace"))


def _root_package_clause(text: str) -> str | None:
    # The package clause is the first code in a valid .go file, so only
    # comments can precede it; strip line and block comments (which do not
    # nest, and no string literal can appear before the clause) and read the
    # first code line. Anything other than a package clause there means a
    # malformed file: bail rather than guess.
    in_block = False
    for line in text.splitlines():
        code, in_block = _strip_go_comments(line, in_block)
        parts = code.split()
        if not parts:
            continue
        if parts[0] == cs.GO_KEYWORD_PACKAGE and len(parts) >= 2:
            # `package main;` is a valid explicit-semicolon clause form.
            return parts[1].rstrip(";")
        return None
    return None


def _strip_go_comments(line: str, in_block: bool) -> tuple[str, bool]:
    code: list[str] = []
    i = 0
    while i < len(line):
        if in_block:
            end = line.find("*/", i)
            if end == -1:
                return "".join(code), True
            in_block = False
            i = end + 2
            # A removed comment is a token separator, never a splice
            # (`package/*doc*/gen` stays two tokens).
            code.append(" ")
            continue
        block = line.find("/*", i)
        line_comment = line.find(cs.GO_MOD_COMMENT_PREFIX, i)
        if line_comment != -1 and (block == -1 or line_comment < block):
            code.append(line[i:line_comment])
            break
        if block == -1:
            code.append(line[i:])
            break
        code.append(line[i:block])
        in_block = True
        i = block + 2
    return "".join(code), in_block


def resolve_go_import_path(
    module_paths: list[tuple[str, str, Path]], import_path: str
) -> str | None:
    # Longest module-path prefix wins; the remainder of the import path is the
    # package directory under that module. A dependency-pinning stub go.mod can
    # declare the SAME module directive as the real code tree, so among the
    # longest-prefix matches prefer one whose directory actually contains the
    # imported package on disk (issue #941). Returns the repo-relative dotted
    # dir ('' when the import IS a module root), or None for external imports.
    matches: list[tuple[str, str, bool]] = []
    for module_path, dotted_dir, anchor in module_paths:
        if import_path == module_path:
            # Every discovered anchor exists, so for a module-ROOT import the
            # discriminator is whether the root holds an importable package:
            # a stub's `package main` cannot be imported.
            matches.append(
                (module_path, dotted_dir, _has_importable_root_package(anchor))
            )
        elif import_path.startswith(f"{module_path}{cs.SEPARATOR_SLASH}"):
            rel = import_path[len(module_path) + 1 :]
            dotted_rel = rel.replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT)
            candidate = (
                f"{dotted_dir}{cs.SEPARATOR_DOT}{dotted_rel}"
                if dotted_dir
                else dotted_rel
            )
            # `os.path.isdir` never raises: `Path.is_dir` did on Python 3.12
            # and 3.13 for a package in a folder cgr may not enter, and the
            # import parse lost every import of the file (#3750).
            matches.append((module_path, candidate, os.path.isdir(anchor / rel)))
    if not matches:
        return None
    longest = max(len(m[0]) for m in matches)
    top = [m for m in matches if len(m[0]) == longest]
    for _module_path, candidate, exists in top:
        if exists:
            return candidate
    return top[0][1]
