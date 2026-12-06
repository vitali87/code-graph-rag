"""Plan exact `.pyi` stub declaration and re-export sites for Python `rename` (#3333).

When a Python module `x.py` (or `x/__init__.py`) has a sibling stub `x.pyi`
(or `x/__init__.pyi`), the indexer deliberately skips the stub to avoid a
duplicate `Module` node (#2445). `Renamer` therefore parses the sibling stub
with tree-sitter-python to locate matching declarations (including `@overload`
siblings and nested class members) and explicit re-exports in other skipped
stubs, staging them in the same transaction so `edits undo` reverses them too.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from tree_sitter import Node, Parser

from .. import constants as cs
from ..utils import qn_markers
from ..utils.path_utils import is_regular_file, python_stub_has_implementation


class StubSite(NamedTuple):
    path: str
    line: int
    col: int
    owner: str


def _node_text(node: Node | None) -> str:
    if node is None or node.text is None:
        return ""
    return node.text.decode(cs.ENCODING_UTF8, errors="replace")


def _parse_stub(repo_root: Path, rel_path: str, parser: Parser) -> Node | None:
    full = repo_root / rel_path
    if not is_regular_file(full):
        return None
    try:
        raw = full.read_bytes()
    except OSError:
        return None
    return parser.parse(raw).root_node


def _iter_block_statements(container: Node) -> Iterable[Node]:
    """Yield statements directly in `container`, descending into `if`/`try` guards."""
    for child in container.named_children:
        if child.type in (
            "if_statement",
            "elif_clause",
            "else_clause",
            "try_statement",
        ):
            for branch in child.named_children:
                if branch.type in ("block", "elif_clause", "else_clause"):
                    yield from _iter_block_statements(branch)
        elif child.type == "decorated_definition":
            defn = child.child_by_field_name("definition")
            if defn is not None:
                yield defn
        else:
            yield child


def _find_declarations_in_block(
    container: Node, rel_parts: tuple[str, ...]
) -> list[Node]:
    """Find name identifier nodes matching `rel_parts` inside a Python stub block."""
    if not rel_parts:
        return []
    head, tail = rel_parts[0], rel_parts[1:]
    found: list[Node] = []
    for stmt in _iter_block_statements(container):
        if tail:
            if stmt.type == "class_definition":
                name_node = stmt.child_by_field_name(cs.FIELD_NAME)
                body = stmt.child_by_field_name(cs.FIELD_BODY)
                if _node_text(name_node) == head and body is not None:
                    found.extend(_find_declarations_in_block(body, tail))
            continue
        if stmt.type in ("function_definition", "class_definition"):
            name_node = stmt.child_by_field_name(cs.FIELD_NAME)
            if name_node is not None and _node_text(name_node) == head:
                found.append(name_node)
    return found


def stub_declaration_sites(
    repo_root: Path,
    stub_paths: Iterable[str],
    member_qn: str,
    module_qn: str,
    parser: Parser,
) -> list[StubSite]:
    """Locate matching declaration name tokens in sibling `.pyi` stub files."""
    natural = qn_markers.strip_dup_marker(member_qn)
    prefix = f"{module_qn}{cs.SEPARATOR_DOT}"
    if not natural.startswith(prefix):
        return []
    rel_parts = tuple(natural[len(prefix) :].split(cs.SEPARATOR_DOT))
    sites: list[StubSite] = []
    for stub_path in sorted(set(stub_paths)):
        root = _parse_stub(repo_root, stub_path, parser)
        if root is None:
            continue
        for name_node in _find_declarations_in_block(root, rel_parts):
            sites.append(
                StubSite(
                    stub_path,
                    name_node.start_point[0] + 1,
                    name_node.start_point[1],
                    member_qn,
                )
            )
    return sites


def _stub_module_qn(project: str, stub_path: str) -> str:
    posix = PurePosixPath(stub_path)
    if posix.name == "__init__.pyi":
        parts = posix.parent.parts
    else:
        parts = posix.with_suffix("").parts
    return cs.SEPARATOR_DOT.join((project, *parts)) if parts else project


def _resolve_import_from_module(
    project: str, importer_path: str, module_node: Node | None
) -> str | None:
    if module_node is None:
        return None
    if module_node.type == "dotted_name":
        return f"{project}{cs.SEPARATOR_DOT}{_node_text(module_node)}"
    if module_node.type != "relative_import":
        return None
    prefix_text = ""
    dotted: str | None = None
    for child in module_node.children:
        if child.type == "import_prefix":
            prefix_text = _node_text(child)
        elif child.type == "dotted_name":
            dotted = _node_text(child)
    dots = prefix_text.count(".")
    if dots < 1:
        return None
    importer_qn = _stub_module_qn(project, importer_path)
    is_pkg = PurePosixPath(importer_path).name == "__init__.pyi"
    base_parts = importer_qn.split(cs.SEPARATOR_DOT)
    up = dots - 1 if is_pkg else dots
    if up >= len(base_parts):
        return None
    anchor = base_parts[: len(base_parts) - up]
    if dotted:
        anchor.extend(dotted.split(cs.SEPARATOR_DOT))
    return cs.SEPARATOR_DOT.join(anchor)


def _leaf_identifier(node: Node) -> Node:
    if node.type == "dotted_name" and node.named_child_count == 1:
        return node.named_children[0]
    return node


def _matching_import_tokens(stmt: Node, old_name: str) -> list[Node]:
    """Identifier tokens inside `from ... import ...` naming `old_name`."""
    tokens: list[Node] = []
    for child in stmt.children_by_field_name(cs.FIELD_NAME):
        if child.type == "dotted_name" and _node_text(child) == old_name:
            tokens.append(_leaf_identifier(child))
        elif child.type == "aliased_import":
            imported = child.child_by_field_name(cs.FIELD_NAME)
            alias = child.child_by_field_name(cs.FIELD_ALIAS)
            if imported is not None and _node_text(imported) == old_name:
                tokens.append(_leaf_identifier(imported))
                # PEP 484 explicit re-export `from .m import x as x`: rename both.
                if alias is not None and _node_text(alias) == old_name:
                    tokens.append(_leaf_identifier(alias))
    return tokens


def _target_module_qns(
    project: str, target_module_qn: str, module_path: str
) -> set[str]:
    qns = {target_module_qn}
    posix = PurePosixPath(module_path)
    # Handle `src/<pkg>/...` layouts where imports omit the `src.` prefix.
    if len(posix.parts) >= 2 and posix.parts[0] == "src":
        src_prefix = f"{project}{cs.SEPARATOR_DOT}src{cs.SEPARATOR_DOT}"
        if target_module_qn.startswith(src_prefix):
            qns.add(f"{project}{cs.SEPARATOR_DOT}{target_module_qn[len(src_prefix) :]}")
    return qns


def _reexport_sites_in_stub(
    root: Node,
    project: str,
    rel_posix: str,
    targets: set[str],
    member_qn: str,
    old_name: str,
) -> list[StubSite]:
    found: list[StubSite] = []
    for stmt in _iter_block_statements(root):
        if stmt.type != "import_from_statement":
            continue
        resolved = _resolve_import_from_module(
            project, rel_posix, stmt.child_by_field_name("module_name")
        )
        if resolved not in targets:
            continue
        for token in _matching_import_tokens(stmt, old_name):
            found.append(
                StubSite(
                    rel_posix,
                    token.start_point[0] + 1,
                    token.start_point[1],
                    member_qn,
                )
            )
    return found


def _iter_skipped_stubs(repo_root: Path) -> Iterable[str]:
    for path in sorted(repo_root.rglob("*.pyi")):
        if not is_regular_file(path):
            continue
        rel = path.relative_to(repo_root)
        if any(part in cs.IGNORE_PATTERNS for part in rel.parts):
            continue
        if python_stub_has_implementation(path, repo_root):
            yield rel.as_posix()


def stub_reexport_sites(
    repo_root: Path,
    project: str,
    target_module_qn: str,
    module_path: str,
    member_qn: str,
    old_name: str,
    parser: Parser,
) -> tuple[list[StubSite], set[str]]:
    """Find `from ... import old_name` sites in skipped `.pyi` stubs across the repo.

    Returns `(sites, reexporting_stub_paths)` so `__all__` in re-exporting stubs
    can be updated alongside the import statement.
    """
    natural = qn_markers.strip_dup_marker(member_qn)
    if natural != f"{target_module_qn}{cs.SEPARATOR_DOT}{old_name}":
        return [], set()
    targets = _target_module_qns(project, target_module_qn, module_path)
    sites: list[StubSite] = []
    reexporting_paths: set[str] = set()
    for rel_posix in _iter_skipped_stubs(repo_root):
        root = _parse_stub(repo_root, rel_posix, parser)
        if root is None:
            continue
        found = _reexport_sites_in_stub(
            root, project, rel_posix, targets, member_qn, old_name
        )
        if found:
            sites.extend(found)
            reexporting_paths.add(rel_posix)
    return sites, reexporting_paths
