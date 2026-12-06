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
from ..config import load_ignore_patterns
from ..utils import qn_markers
from ..utils.path_utils import (
    is_regular_file,
    python_stub_has_implementation,
    walk_eligible_files,
)

_CONTROL_CONTAINERS = frozenset(
    {
        "if_statement",
        "elif_clause",
        "else_clause",
        "try_statement",
        "except_clause",
        "except_group_clause",
        "finally_clause",
        "with_statement",
    }
)
_PROPERTY_ACCESSOR_ATTRS = frozenset({"getter", "setter", "deleter"})


class StubSite(NamedTuple):
    path: str
    line: int
    col: int
    owner: str
    rebinds_local: bool = True
    preserve_only: bool = False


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
    """Yield statements directly in `container`, descending into `if`/`try`/`with`."""
    for child in container.named_children:
        if child.type == "block":
            yield from _iter_block_statements(child)
        elif child.type in _CONTROL_CONTAINERS:
            for branch in child.named_children:
                if branch.type == "block" or branch.type in _CONTROL_CONTAINERS:
                    yield from _iter_block_statements(branch)
        else:
            yield child


def _property_decorator_targets(decorated: Node, prop_name: str) -> list[Node]:
    """Return `<prop_name>` identifier nodes in `@prop_name.{getter,setter,deleter}`."""
    targets: list[Node] = []
    for child in decorated.named_children:
        if child.type != "decorator":
            continue
        expr = child.named_children[0] if child.named_children else None
        if expr is None or expr.type != "attribute":
            continue
        obj = expr.child_by_field_name("object")
        attr = expr.child_by_field_name("attribute")
        if (
            obj is not None
            and obj.type == "identifier"
            and _node_text(obj) == prop_name
            and _node_text(attr) in _PROPERTY_ACCESSOR_ATTRS
        ):
            targets.append(obj)
    return targets


def _unwrap_stmt(stmt: Node) -> tuple[Node, Node | None]:
    if stmt.type == "decorated_definition":
        defn = stmt.child_by_field_name("definition")
        return (defn, stmt) if defn is not None else (stmt, None)
    return stmt, None


def _find_declarations_in_block(
    container: Node, rel_parts: tuple[str, ...]
) -> list[Node]:
    """Find declaration name (and property decorator) nodes matching `rel_parts`."""
    if not rel_parts:
        return []
    head, tail = rel_parts[0], rel_parts[1:]
    found: list[Node] = []
    for raw_stmt in _iter_block_statements(container):
        stmt, decorated = _unwrap_stmt(raw_stmt)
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
                if decorated is not None and stmt.type == "function_definition":
                    found.extend(_property_decorator_targets(decorated, head))
    return found


_COMPREHENSION_NODES = frozenset(
    {
        "list_comprehension",
        "set_comprehension",
        "dictionary_comprehension",
        "generator_expression",
    }
)
_SKIP_REF_NODES = frozenset(
    {
        "import_statement",
        "import_from_statement",
        "global_statement",
        "nonlocal_statement",
    }
)


def _binding_names(node: Node | None) -> set[str]:
    """Identifiers directly bound by a target pattern (excluding attributes/subscripts)."""
    if node is None:
        return set()
    if node.type == "identifier":
        return {_node_text(node)}
    if node.type in ("attribute", "subscript"):
        return set()
    names: set[str] = set()
    for child in node.named_children:
        names.update(_binding_names(child))
    return names


def _param_names(params: Node | None) -> set[str]:
    if params is None:
        return set()
    names: set[str] = set()
    for child in params.named_children:
        if child.type == "identifier":
            names.add(_node_text(child))
        elif child.type in ("list_splat_pattern", "dictionary_splat_pattern"):
            names.update(_binding_names(child))
        elif child.type in ("default_parameter", "typed_default_parameter"):
            names.update(_binding_names(child.child_by_field_name(cs.FIELD_NAME)))
        elif child.type == "typed_parameter" and child.named_children:
            names.update(_binding_names(child.named_children[0]))
    return names


def _stmt_binds_name(stmt: Node, name: str) -> bool:
    if stmt.type in ("function_definition", "class_definition"):
        return _node_text(stmt.child_by_field_name(cs.FIELD_NAME)) == name
    if stmt.type in ("import_statement", "import_from_statement"):
        return _import_binds_local(stmt, name)
    if stmt.type == "expression_statement" and stmt.named_children:
        inner = stmt.named_children[0]
        if inner.type in ("assignment", "augmented_assignment"):
            return name in _binding_names(inner.child_by_field_name("left"))
    if stmt.type == "for_statement":
        return name in _binding_names(stmt.child_by_field_name("left"))
    return False


def _scope_binds_name(block: Node | None, name: str) -> bool:
    """Whether `block` binds `name` in its own scope (ignoring nested defs/classes)."""
    if block is None:
        return False
    stack = list(block.named_children)
    while stack:
        node = stack.pop()
        stmt, _ = _unwrap_stmt(node)
        if _stmt_binds_name(stmt, name):
            return True
        if stmt.type in ("function_definition", "class_definition", "lambda"):
            continue
        if stmt.type == "as_pattern_target" and name in _binding_names(stmt):
            return True
        if stmt.type == "except_clause":
            for child in stmt.named_children:
                if child.type == "as_pattern" and name in _binding_names(
                    child.child_by_field_name("alias")
                ):
                    return True
        stack.extend(stmt.named_children)
    return False


def _collect_target_expr_refs(node: Node | None, name: str, out: list[Node]) -> None:
    """Collect references inside attribute/subscript targets without collecting bound names."""
    if node is None or node.type == "identifier":
        return
    if node.type == "attribute":
        _collect_ref_tokens(node.child_by_field_name("object"), name, out)
        return
    if node.type == "subscript":
        _collect_ref_tokens(node.child_by_field_name("value"), name, out)
        for sub in node.children_by_field_name("subscript"):
            _collect_ref_tokens(sub, name, out)
        return
    for child in node.named_children:
        _collect_target_expr_refs(child, name, out)


def _collect_param_annotation_refs(
    params: Node | None, name: str, out: list[Node]
) -> None:
    if params is None:
        return
    for child in params.named_children:
        if child.type in (
            "typed_parameter",
            "default_parameter",
            "typed_default_parameter",
        ):
            _collect_ref_tokens(child.child_by_field_name("type"), name, out)
            _collect_ref_tokens(child.child_by_field_name("value"), name, out)


def _collect_func_or_class_refs(node: Node, name: str, out: list[Node]) -> None:
    _collect_ref_tokens(node.child_by_field_name("type_parameters"), name, out)
    body = node.child_by_field_name(cs.FIELD_BODY)
    if node.type == "class_definition":
        _collect_ref_tokens(node.child_by_field_name("superclasses"), name, out)
        if not _scope_binds_name(body, name):
            _collect_ref_tokens(body, name, out)
        return
    params = node.child_by_field_name("parameters")
    _collect_param_annotation_refs(params, name, out)
    _collect_ref_tokens(node.child_by_field_name("return_type"), name, out)
    if name not in _param_names(params) and not _scope_binds_name(body, name):
        _collect_ref_tokens(body, name, out)


def _collect_special_refs(node: Node, name: str, out: list[Node]) -> bool:
    if node.type == "attribute":
        _collect_ref_tokens(node.child_by_field_name("object"), name, out)
        return True
    if node.type == "keyword_argument":
        _collect_ref_tokens(node.child_by_field_name("value"), name, out)
        return True
    if node.type in ("assignment", "augmented_assignment"):
        _collect_target_expr_refs(node.child_by_field_name("left"), name, out)
        _collect_ref_tokens(node.child_by_field_name("type"), name, out)
        _collect_ref_tokens(node.child_by_field_name("right"), name, out)
        return True
    if node.type in ("function_definition", "class_definition"):
        _collect_func_or_class_refs(node, name, out)
        return True
    if node.type == "lambda":
        params = node.child_by_field_name("parameters")
        _collect_param_annotation_refs(params, name, out)
        if name not in _param_names(params):
            _collect_ref_tokens(node.child_by_field_name(cs.FIELD_BODY), name, out)
        return True
    if node.type == "as_pattern":
        _collect_ref_tokens(
            node.named_children[0] if node.named_children else None, name, out
        )
        return True
    if node.type == "for_statement":
        _collect_target_expr_refs(node.child_by_field_name("left"), name, out)
        _collect_ref_tokens(node.child_by_field_name("right"), name, out)
        if name not in _binding_names(node.child_by_field_name("left")):
            _collect_ref_tokens(node.child_by_field_name(cs.FIELD_BODY), name, out)
        _collect_ref_tokens(node.child_by_field_name("alternative"), name, out)
        return True
    return False


def _collect_ref_tokens(node: Node | None, name: str, out: list[Node]) -> None:
    """Collect unshadowed bare identifier references to `name` in a Python stub."""
    if node is None or node.type in _SKIP_REF_NODES:
        return
    if node.type == "identifier":
        if _node_text(node) == name:
            out.append(node)
        return
    if node.type in _COMPREHENSION_NODES:
        if any(
            child.type == "for_in_clause"
            and name in _binding_names(child.child_by_field_name("left"))
            for child in node.named_children
        ):
            return
    elif _collect_special_refs(node, name, out):
        return
    for child in node.named_children:
        _collect_ref_tokens(child, name, out)


def _has_competing_non_decl_binding(root: Node, name: str) -> bool:
    """Whether `root` binds `name` via module-level import or assignment."""
    for raw_stmt in _iter_block_statements(root):
        stmt, _ = _unwrap_stmt(raw_stmt)
        if _assignment_binds_local(stmt, name):
            return True
        if stmt.type in ("import_statement", "import_from_statement") and (
            _import_binds_local(stmt, name)
        ):
            return True
    return False


def stub_declaration_sites(
    repo_root: Path,
    stub_paths: Iterable[str],
    member_qn: str,
    module_qn: str,
    parser: Parser,
) -> list[StubSite]:
    """Locate matching declaration name tokens and in-stub references in sibling `.pyi` files."""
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
        decls = _find_declarations_in_block(root, rel_parts)
        seen_pos: set[tuple[int, int]] = set()
        for name_node in decls:
            pos = (name_node.start_point[0] + 1, name_node.start_point[1])
            seen_pos.add(pos)
            sites.append(StubSite(stub_path, pos[0], pos[1], member_qn))
        if (
            decls
            and len(rel_parts) == 1
            and not _has_competing_non_decl_binding(root, rel_parts[0])
        ):
            refs: list[Node] = []
            _collect_ref_tokens(root, rel_parts[0], refs)
            for ref in refs:
                pos = (ref.start_point[0] + 1, ref.start_point[1])
                if pos not in seen_pos:
                    seen_pos.add(pos)
                    sites.append(StubSite(stub_path, pos[0], pos[1], member_qn))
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


def _matching_import_tokens(
    stmt: Node, old_name: str, *, preserve_local: bool = False
) -> list[tuple[Node, bool, bool]]:
    """Return `(token, rebinds_local, preserve_only)` tuples for `from ... import ...`."""
    tokens: list[tuple[Node, bool, bool]] = []
    for child in stmt.children_by_field_name(cs.FIELD_NAME):
        if child.type == "dotted_name" and _node_text(child) == old_name:
            if not preserve_local:
                tokens.append((_leaf_identifier(child), True, False))
        elif child.type == "aliased_import":
            imported = child.child_by_field_name(cs.FIELD_NAME)
            alias = child.child_by_field_name(cs.FIELD_ALIAS)
            if imported is not None and _node_text(imported) == old_name:
                alias_is_old = alias is not None and _node_text(alias) == old_name
                same_local = not preserve_local and alias_is_old
                tokens.append((_leaf_identifier(imported), same_local, False))
                if alias_is_old and alias is not None:
                    tokens.append((_leaf_identifier(alias), same_local, preserve_local))
    return tokens


def _import_binds_local(stmt: Node, name: str) -> bool:
    for child in stmt.children_by_field_name(cs.FIELD_NAME):
        if child.type == "dotted_name" and _node_text(child) == name:
            return True
        if child.type == "aliased_import":
            alias = child.child_by_field_name(cs.FIELD_ALIAS)
            if alias is not None and _node_text(alias) == name:
                return True
    return False


def _assignment_binds_local(stmt: Node, name: str) -> bool:
    if stmt.type != "expression_statement" or not stmt.named_children:
        return False
    inner = stmt.named_children[0]
    if inner.type != "assignment":
        return False
    left = inner.child_by_field_name("left")
    return left is not None and left.type == "identifier" and _node_text(left) == name


def _has_competing_binding(
    root: Node,
    project: str,
    rel_posix: str,
    targets: set[str],
    old_name: str,
) -> bool:
    """Whether `root` also binds `old_name` from a local def or another module."""
    if _find_declarations_in_block(root, (old_name,)):
        return True
    for raw_stmt in _iter_block_statements(root):
        stmt, _ = _unwrap_stmt(raw_stmt)
        if _assignment_binds_local(stmt, old_name):
            return True
        if stmt.type == "import_statement" and _import_binds_local(stmt, old_name):
            return True
        if stmt.type == "import_from_statement":
            resolved = _resolve_import_from_module(
                project, rel_posix, stmt.child_by_field_name("module_name")
            )
            if resolved not in targets and _import_binds_local(stmt, old_name):
                return True
    return False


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
) -> tuple[list[StubSite], bool]:
    found: list[StubSite] = []
    rebinds_any = False
    competing = _has_competing_binding(root, project, rel_posix, targets, old_name)
    for raw_stmt in _iter_block_statements(root):
        stmt, _ = _unwrap_stmt(raw_stmt)
        if stmt.type != "import_from_statement":
            continue
        resolved = _resolve_import_from_module(
            project, rel_posix, stmt.child_by_field_name("module_name")
        )
        if resolved not in targets:
            continue
        for token, rebinds_local, preserve_only in _matching_import_tokens(
            stmt, old_name, preserve_local=competing
        ):
            if rebinds_local:
                rebinds_any = True
            found.append(
                StubSite(
                    rel_posix,
                    token.start_point[0] + 1,
                    token.start_point[1],
                    member_qn,
                    rebinds_local=rebinds_local,
                    preserve_only=preserve_only,
                )
            )
    if rebinds_any:
        seen_pos = {(item.line, item.col) for item in found}
        refs: list[Node] = []
        _collect_ref_tokens(root, old_name, refs)
        for ref in refs:
            pos = (ref.start_point[0] + 1, ref.start_point[1])
            if pos not in seen_pos:
                seen_pos.add(pos)
                found.append(StubSite(rel_posix, pos[0], pos[1], member_qn))
    return found, rebinds_any


def _iter_skipped_stubs(repo_root: Path) -> Iterable[str]:
    ignore = load_ignore_patterns(repo_root)
    exclude = ignore.exclude or None
    unignore = ignore.unignore or None
    for dirpath, fname, rel_path_str in walk_eligible_files(
        repo_root, exclude, unignore
    ):
        if not fname.endswith(cs.EXT_PYI):
            continue
        full = Path(dirpath) / fname
        if python_stub_has_implementation(
            full, repo_root, exclude_paths=exclude, unignore_paths=unignore
        ):
            yield rel_path_str


def stub_reexport_sites(
    repo_root: Path,
    project: str,
    target_module_qn: str,
    module_path: str,
    member_qn: str,
    old_name: str,
    parser: Parser,
) -> tuple[list[StubSite], set[str]]:
    """Find `from ... import old_name` sites (including transitive re-exports) in skipped stubs."""
    natural = qn_markers.strip_dup_marker(member_qn)
    if natural != f"{target_module_qn}{cs.SEPARATOR_DOT}{old_name}":
        return [], set()
    targets = _target_module_qns(project, target_module_qn, module_path)
    parsed = [
        (rel_posix, root)
        for rel_posix in _iter_skipped_stubs(repo_root)
        if (root := _parse_stub(repo_root, rel_posix, parser)) is not None
    ]
    reexporting_paths: set[str] = set()
    changed = True
    while changed:
        changed = False
        for rel_posix, root in parsed:
            if rel_posix in reexporting_paths:
                continue
            _found, rebinds_any = _reexport_sites_in_stub(
                root, project, rel_posix, targets, member_qn, old_name
            )
            if rebinds_any:
                reexporting_paths.add(rel_posix)
                stub_qn = _stub_module_qn(project, rel_posix)
                before = len(targets)
                targets.update(_target_module_qns(project, stub_qn, rel_posix))
                if len(targets) > before:
                    changed = True

    sites: list[StubSite] = []
    seen_keys: set[tuple[str, int, int]] = set()
    for rel_posix, root in parsed:
        found, _rebinds = _reexport_sites_in_stub(
            root, project, rel_posix, targets, member_qn, old_name
        )
        for item in found:
            key = (item.path, item.line, item.col)
            if key not in seen_keys:
                seen_keys.add(key)
                sites.append(item)
    return sites, reexporting_paths
