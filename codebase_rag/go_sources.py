"""What Python still reads of a Go repository itself.

The Rust engine reads Go's files, definitions, interfaces and calls
(go_engine.py). Left here are the questions the shared stages ask before or
around it: which modules the repository holds and which folder an import path
names (the type checker's anchors, the parser fingerprint, the packages a run
leaves alone), and which package variables another package may call a function
through (change detection). `package_clause` and `built_apart`, which the edit
tools ask, are the engine's answers.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path, PurePath, PurePosixPath

from loguru import logger
from tree_sitter import Node

from . import constants as cs
from . import engine_frame
from . import exceptions as ex
from .language_spec import decode_node_text
from .utils.path_utils import is_regular_file, is_utf8_name, rglob_files

_FUNCTION_NAMES = frozenset({cs.TS_GO_IDENTIFIER, cs.TS_GO_SELECTOR_EXPRESSION})
_IMPORT_PATH_LITERALS = frozenset({cs.TS_GO_INTERPRETED_STRING, cs.TS_GO_RAW_STRING})
# A line that can start an exported variable as a name: `var Hook = f`, alone
# or in a group. The rest of a package is not parsed to look for one.
_STARTS_AS_A_NAME = re.compile(
    rb"^[ \t]*(?:var[ \t]+)?[A-Z][^=:\n]*=[ \t]*[A-Za-z_][\w., \t]*(?://.*)?\r?$",
    re.MULTILINE,
)


def _text(node: Node | None) -> str | None:
    return None if node is None or node.text is None else decode_node_text(node.text)


def _engine(method: str) -> engine_frame.Engine:
    made = engine_frame.engine()
    if made is None or not hasattr(made, method):
        raise RuntimeError(ex.GO_ENGINE_MISSING)
    return made


def package_clause(path: Path) -> str | None:
    """The `package` clause of the Go file at `path`; None when the file is
    unreadable or its head holds no clause."""
    return package_clauses([path])[0]


def package_clauses(paths: Sequence[Path]) -> list[str | None]:
    """`package_clause` of each of `paths`, in order."""
    return _engine("go_package_clauses").go_package_clauses(paths)


def package_names(clauses: Mapping[str, str]) -> dict[str, set[str]]:
    """The names each folder's files declare, by their paths' `clauses`; a
    test's and a `main` file's name nothing an import reaches, as in the
    engine's `package_names`."""
    names: dict[str, set[str]] = {}
    for path, clause in clauses.items():
        file = PurePosixPath(path)
        if clause != cs.GO_PACKAGE_MAIN and not file.stem.endswith(
            cs.GO_TEST_FILE_SUFFIX
        ):
            names.setdefault(file.parent.as_posix(), set()).add(clause)
    return names


def built_apart(repo_path: Path, first: str, second: str) -> bool:
    """Whether no build certainly compiles the Go files at `first` and
    `second` (paths from `repo_path`) together, by their build constraints
    and their names' GOOS and GOARCH."""
    engine = _engine("go_build_decisions")
    return engine.go_build_decisions(repo_path, [[first, second]])[0] is False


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
        if len(parts) >= 2 and parts[0] == "module":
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
            logger.debug(
                "Go module path: {module} -> {path}", module=module_path, path=dotted
            )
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
    return any(
        clause not in (None, cs.GO_PACKAGE_MAIN) for clause in package_clauses(go_files)
    )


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


def module_root(
    repo_path: Path, rel_dir: str, roots: dict[str, str | None]
) -> str | None:
    """The repo-relative directory of the nearest `go.mod` at or above
    `rel_dir` (`.` for the repository root), memoised in `roots`, or None
    outside any module."""
    if rel_dir in roots:
        return roots[rel_dir]
    current = PurePosixPath(rel_dir)
    found: str | None = None
    for candidate in (current, *current.parents):
        if (repo_path / candidate / cs.DEP_FILE_GOMOD).is_file():
            found = candidate.as_posix()
            break
    roots[rel_dir] = found
    return found


def import_paths(root: Node) -> list[str]:
    """The import paths a Go file's `import` declarations name, as written:
    each spec of a single declaration and of a parenthesised list. Go allows
    them only at the top of the file, so the root's children hold them all."""
    specs = [
        spec
        for declaration in root.children
        if declaration.type == cs.TS_GO_IMPORT_DECLARATION
        for child in declaration.children
        for spec in (child.children if child.type == "import_spec_list" else (child,))
        if spec.type == cs.TS_IMPORT_SPEC
    ]
    # The literal's text less its quotes, double or back: an escape in an
    # import path is legal but unheard of, and is left as written.
    return [
        text[1:-1]
        for spec in specs
        for literal in spec.children
        if literal.type in _IMPORT_PATH_LITERALS
        and (text := _text(literal)) is not None
    ]


def _declared_variables(root: Node) -> Iterable[tuple[str, str | None]]:
    """Each name a package-level `var` declares, with the function name its
    initializer is (`f`, `pkg.F`) or None."""
    stack = [c for c in root.named_children if c.type == cs.TS_GO_VAR_DECLARATION]
    while stack:
        node = stack.pop()
        if node.type != cs.TS_GO_VAR_SPEC:
            stack.extend(node.named_children)
            continue
        value = node.child_by_field_name(cs.FIELD_VALUE)
        values = value.named_children if value is not None else []
        for at, name in enumerate(node.children_by_field_name(cs.FIELD_NAME)):
            started = values[at] if at < len(values) else None
            yield (
                _text(name) or "",
                _text(started)
                if started is not None and started.type in _FUNCTION_NAMES
                else None,
            )


def _assigned_names(root: Node) -> Iterable[str]:
    """Each bare name a file assigns to with `=`, wherever it stands."""
    stack = [root]
    while stack:
        node = stack.pop()
        stack.extend(node.named_children)
        if node.type != cs.TS_GO_ASSIGNMENT_STATEMENT:
            continue
        left = node.child_by_field_name(cs.TS_FIELD_LEFT)
        for target in left.named_children if left is not None else ():
            if target.type == cs.TS_GO_IDENTIFIER and (name := _text(target)):
                yield name


def exported_functions(
    changed: Mapping[str, bytes],
    unchanged: Mapping[str, bytes],
    parse: Callable[[bytes], Node],
) -> tuple[set[str], bool]:
    """The exported variables of one package that start as a function, and
    whether a changed file declares or assigns to one of them. Another package
    calls `p.Hook()`, and the edge ends at the function, so a sync asks here
    whether such a call may run another function now."""
    held: set[str] = set()
    touched: set[str] = set()
    for source in changed.values():
        root = parse(source)
        variables = _exported_variables(root)
        held |= {name for name, function in variables.items() if function}
        touched |= variables.keys()
        touched.update(_assigned_names(root))
    for source in unchanged.values():
        if _STARTS_AS_A_NAME.search(source) is not None:
            variables = _exported_variables(parse(source))
            held |= {name for name, function in variables.items() if function}
    return held, not held.isdisjoint(touched)


def _exported_variables(root: Node) -> dict[str, bool]:
    """Each exported variable of a file, and whether a declaration starts it
    as a function."""
    found: dict[str, bool] = {}
    for name, function in _declared_variables(root):
        if name[:1].isupper():
            found[name] = found.get(name, False) or function is not None
    return found
