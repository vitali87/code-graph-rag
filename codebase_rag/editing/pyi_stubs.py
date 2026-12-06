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
from ..utils.source_encoding import python_source_view
from .patcher import byte_to_line_col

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
    in_string: bool = False
    keep_alias: bool = False


def _node_text(node: Node | None) -> str:
    if node is None or node.text is None:
        return ""
    return node.text.decode(cs.ENCODING_UTF8, errors="replace")


class _ParsedStub(NamedTuple):
    path: str
    root: Node
    view: bytes


def _parse_stub(repo_root: Path, rel_path: str, parser: Parser) -> _ParsedStub | None:
    full = repo_root / rel_path
    if not is_regular_file(full):
        return None
    try:
        raw = full.read_bytes()
    except OSError:
        return None
    view, _codec = python_source_view(raw, cs.SupportedLanguage.PYTHON, full)
    return _ParsedStub(rel_path, parser.parse(view).root_node, view)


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


_TYPING_MODULES = frozenset({"typing", "typing_extensions"})
_LITERAL_HEADS = frozenset({"Literal", "typing.Literal", "typing_extensions.Literal"})
_ANNOTATED_HEADS = frozenset(
    {"Annotated", "typing.Annotated", "typing_extensions.Annotated"}
)
_TYPE_ALIAS_ANNOS = frozenset(
    {"TypeAlias", "typing.TypeAlias", "typing_extensions.TypeAlias"}
)
_STRING_TYPE_PREFIX = b"_: ("
_STRING_TYPE_SUFFIX = b")"


class _TypingHeads(NamedTuple):
    literal: frozenset[str] = _LITERAL_HEADS
    annotated: frozenset[str] = _ANNOTATED_HEADS
    type_alias: frozenset[str] = _TYPE_ALIAS_ANNOS


def _record_typing_import(
    stmt: Node, literal: set[str], annotated: set[str], type_alias: set[str]
) -> None:
    if stmt.type == "import_statement":
        for child in stmt.children_by_field_name(cs.FIELD_NAME):
            if child.type != "aliased_import":
                continue
            mod = _node_text(child.child_by_field_name(cs.FIELD_NAME))
            alias = _node_text(child.child_by_field_name(cs.FIELD_ALIAS))
            if mod in _TYPING_MODULES and alias:
                literal.add(f"{alias}.Literal")
                annotated.add(f"{alias}.Annotated")
                type_alias.add(f"{alias}.TypeAlias")
        return
    if stmt.type != "import_from_statement":
        return
    mod = _node_text(stmt.child_by_field_name("module_name"))
    if mod not in _TYPING_MODULES:
        return
    buckets = {"Literal": literal, "Annotated": annotated, "TypeAlias": type_alias}
    for child in stmt.children_by_field_name(cs.FIELD_NAME):
        if child.type != "aliased_import":
            continue
        imported = _node_text(child.child_by_field_name(cs.FIELD_NAME))
        alias = _node_text(child.child_by_field_name(cs.FIELD_ALIAS))
        if (bucket := buckets.get(imported)) is not None and alias:
            bucket.add(alias)


def _record_typing_alias_assignment(
    stmt: Node, literal: set[str], annotated: set[str], type_alias: set[str]
) -> None:
    if stmt.type != "expression_statement" or not stmt.named_children:
        return
    inner = stmt.named_children[0]
    if inner.type != "assignment":
        return
    left = inner.child_by_field_name("left")
    right = inner.child_by_field_name("right")
    if left is None or left.type != "identifier" or right is None:
        return
    lhs = _node_text(left)
    rhs = _node_text(right)
    for bucket in (literal, annotated, type_alias):
        if rhs in bucket:
            bucket.add(lhs)


def _typing_heads(root: Node) -> _TypingHeads:
    """Resolve `Literal`, `Annotated`, and `TypeAlias` import/module aliases in `root`."""
    literal = set(_LITERAL_HEADS)
    annotated = set(_ANNOTATED_HEADS)
    type_alias = set(_TYPE_ALIAS_ANNOS)
    for raw_stmt in _iter_block_statements(root):
        stmt, _ = _unwrap_stmt(raw_stmt)
        if stmt.type in ("import_statement", "import_from_statement"):
            _record_typing_import(stmt, literal, annotated, type_alias)
        else:
            _record_typing_alias_assignment(stmt, literal, annotated, type_alias)
    return _TypingHeads(
        literal=frozenset(literal),
        annotated=frozenset(annotated),
        type_alias=frozenset(type_alias),
    )


class _RefCollector:
    """Collect unshadowed bare and quoted-type references in a Python `.pyi` stub."""

    def __init__(
        self,
        name: str,
        view: bytes,
        parser: Parser,
        heads: _TypingHeads | None = None,
    ) -> None:
        self.name = name
        self.view = view
        self.parser = parser
        self.heads = heads or _TypingHeads()
        self.refs: list[tuple[int, bool]] = []
        self.preserved: list[tuple[int, int]] = []

    def _add_node(self, node: Node) -> None:
        self.refs.append((node.start_byte, False))

    def resolved_refs(self) -> list[tuple[int, int, bool]]:
        return [
            (*byte_to_line_col(self.view, offset), in_str)
            for offset, in_str in self.refs
        ]

    def _preserve_all_identifiers(self, node: Node) -> None:
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur.type == "identifier" and _node_text(cur) == self.name:
                self.preserved.append((cur.start_point[0] + 1, cur.start_point[1]))
            else:
                stack.extend(cur.named_children)

    def _type_param_names(
        self, type_params: Node | None
    ) -> tuple[set[str], list[Node]]:
        """Return `(bound_names, bound_exprs)` for a PEP 695 `type_parameter` list."""
        if type_params is None:
            return set(), []
        bound_names: set[str] = set()
        bound_exprs: list[Node] = []
        for child in type_params.named_children:
            inner = (
                child.named_children[0]
                if child.type == "type" and child.named_children
                else child
            )
            if inner.type == "identifier":
                bound_names.add(_node_text(inner))
            elif inner.type == "constrained_type" and len(inner.named_children) >= 2:
                bound_names.update(_binding_names(inner.named_children[0]))
                bound_exprs.append(inner.named_children[1])
            elif inner.type in ("splat_type", "dictionary_splat_type"):
                bound_names.update(_binding_names(inner))
            elif inner.type == "default_type" and len(inner.named_children) >= 2:
                bound_names.update(_binding_names(inner.named_children[0]))
                bound_exprs.append(inner.named_children[1])
        return bound_names, bound_exprs

    def _collect_string_type(self, node: Node) -> None:
        if any(c.type == "interpolation" for c in node.named_children):
            return
        start = next((c for c in node.named_children if c.type == "string_start"), None)
        if start is not None and any(
            ch in _node_text(start).lower() for ch in ("b", "f")
        ):
            return
        contents = [c for c in node.named_children if c.type == "string_content"]
        if len(contents) != 1:
            return
        content = contents[0]
        if content.text is None or b"\\" in content.text:
            return
        wrapped = _STRING_TYPE_PREFIX + content.text + _STRING_TYPE_SUFFIX
        inner_root = self.parser.parse(wrapped).root_node
        if inner_root.has_error:
            return
        sub = _RefCollector(self.name, wrapped, self.parser, self.heads)
        sub.visit(inner_root)
        prefix_len = len(_STRING_TYPE_PREFIX)
        content_end = prefix_len + len(content.text)
        for sub_byte, _sub_str in sub.refs:
            if prefix_len <= sub_byte < content_end:
                self.refs.append((content.start_byte + sub_byte - prefix_len, True))

    def _collect_target_expr(self, node: Node | None) -> None:
        if node is None or node.type == "identifier":
            return
        if node.type == "attribute":
            self.visit(node.child_by_field_name("object"))
            return
        if node.type == "subscript":
            self.visit(node.child_by_field_name("value"))
            for sub in node.children_by_field_name("subscript"):
                self.visit(sub)
            return
        for child in node.named_children:
            self._collect_target_expr(child)

    def _collect_param_annotations(self, params: Node | None) -> None:
        if params is None:
            return
        for child in params.named_children:
            if child.type in (
                "typed_parameter",
                "default_parameter",
                "typed_default_parameter",
            ):
                self.visit(child.child_by_field_name("type"), in_type=True)
                self.visit(child.child_by_field_name("value"), in_type=False)

    def _visit_non_type_arg(self, node: Node) -> None:
        if node.type in ("type", "type_parameter"):
            for child in node.named_children:
                self._visit_non_type_arg(child)
            return
        self.visit(node, in_type=False)

    def _visit_generic_type(self, node: Node, in_type: bool) -> None:
        if not node.named_children:
            return
        head = node.named_children[0]
        head_text = _node_text(head)
        self.visit(head, in_type=in_type)
        if len(node.named_children) < 2:
            return
        args = node.named_children[1]
        if head_text in self.heads.literal:
            self._visit_non_type_arg(args)
            return
        if head_text in self.heads.annotated:
            for idx, arg in enumerate(args.named_children):
                if in_type and idx == 0:
                    self.visit(arg, in_type=True)
                else:
                    self._visit_non_type_arg(arg)
            return
        self.visit(args, in_type=in_type)

    def _visit_subscript(self, node: Node, in_type: bool) -> None:
        head = node.child_by_field_name("value")
        head_text = _node_text(head)
        self.visit(head, in_type=in_type)
        subs = node.children_by_field_name("subscript")
        if head_text in self.heads.literal:
            for sub in subs:
                self._visit_non_type_arg(sub)
            return
        if head_text in self.heads.annotated:
            for idx, sub in enumerate(subs):
                if in_type and idx == 0:
                    self.visit(sub, in_type=True)
                else:
                    self._visit_non_type_arg(sub)
            return
        for sub in subs:
            self.visit(sub, in_type=in_type)

    def _visit_func_or_class(self, node: Node) -> None:
        type_params = node.child_by_field_name("type_parameters")
        tp_names, tp_bounds = self._type_param_names(type_params)
        if self.name in tp_names:
            self._preserve_all_identifiers(node)
            return
        for expr in tp_bounds:
            self.visit(expr, in_type=True)
        body = node.child_by_field_name(cs.FIELD_BODY)
        if node.type == "class_definition":
            self.visit(node.child_by_field_name("superclasses"), in_type=True)
            if not _scope_binds_name(body, self.name):
                self.visit(body, in_type=False)
            return
        params = node.child_by_field_name("parameters")
        self._collect_param_annotations(params)
        self.visit(node.child_by_field_name("return_type"), in_type=True)
        if self.name not in _param_names(params) and not _scope_binds_name(
            body, self.name
        ):
            self.visit(body, in_type=False)

    def _visit_type_alias(self, node: Node) -> None:
        left = node.child_by_field_name("left")
        tp_node: Node | None = None
        if left is not None:
            inner = (
                left.named_children[0]
                if left.type == "type" and left.named_children
                else left
            )
            if inner.type == "generic_type" and len(inner.named_children) >= 2:
                tp_node = inner.named_children[1]
        tp_names, tp_bounds = self._type_param_names(tp_node)
        if self.name in tp_names:
            self._preserve_all_identifiers(node)
            return
        for expr in tp_bounds:
            self.visit(expr, in_type=True)
        self.visit(node.child_by_field_name("right"), in_type=True)

    def _visit_expr_node(self, node: Node, in_type: bool) -> bool:
        kind = node.type
        if kind == "attribute":
            self.visit(node.child_by_field_name("object"), in_type=in_type)
            return True
        if kind == "keyword_argument":
            self.visit(node.child_by_field_name("value"), in_type=False)
            return True
        if kind in ("assignment", "augmented_assignment"):
            self._collect_target_expr(node.child_by_field_name("left"))
            ann = node.child_by_field_name("type")
            self.visit(ann, in_type=True)
            self.visit(
                node.child_by_field_name("right"),
                in_type=_node_text(ann) in self.heads.type_alias,
            )
            return True
        if kind == "generic_type":
            self._visit_generic_type(node, in_type)
            return True
        if kind == "subscript" and in_type:
            self._visit_subscript(node, in_type)
            return True
        return False

    def _visit_scope_node(self, node: Node) -> bool:
        kind = node.type
        if kind in ("function_definition", "class_definition"):
            self._visit_func_or_class(node)
            return True
        if kind == "type_alias_statement":
            self._visit_type_alias(node)
            return True
        if kind == "lambda":
            params = node.child_by_field_name("parameters")
            self._collect_param_annotations(params)
            if self.name not in _param_names(params):
                self.visit(node.child_by_field_name(cs.FIELD_BODY), in_type=False)
            return True
        if kind == "as_pattern":
            self.visit(
                node.named_children[0] if node.named_children else None, in_type=False
            )
            return True
        if kind == "for_statement":
            self._collect_target_expr(node.child_by_field_name("left"))
            self.visit(node.child_by_field_name("right"), in_type=False)
            if self.name not in _binding_names(node.child_by_field_name("left")):
                self.visit(node.child_by_field_name(cs.FIELD_BODY), in_type=False)
            self.visit(node.child_by_field_name("alternative"), in_type=False)
            return True
        if kind in _COMPREHENSION_NODES and self._comprehension_shadows(node):
            return True
        return False

    def _comprehension_shadows(self, node: Node) -> bool:
        return any(
            child.type == "for_in_clause"
            and self.name in _binding_names(child.child_by_field_name("left"))
            for child in node.named_children
        )

    def visit(self, node: Node | None, *, in_type: bool = False) -> None:
        if node is None or node.type in _SKIP_REF_NODES:
            return
        if node.type == "identifier":
            if _node_text(node) == self.name:
                self._add_node(node)
            return
        if node.type == "string":
            if in_type:
                self._collect_string_type(node)
            return
        child_in_type = in_type or node.type == "type"
        if self._visit_expr_node(node, child_in_type) or self._visit_scope_node(node):
            return
        for child in node.named_children:
            self.visit(child, in_type=child_in_type)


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


def _append_in_stub_refs(
    sites: list[StubSite],
    seen_pos: set[tuple[int, int]],
    stub: _ParsedStub,
    name: str,
    member_qn: str,
    parser: Parser,
) -> None:
    collector = _RefCollector(name, stub.view, parser, _typing_heads(stub.root))
    collector.visit(stub.root)
    for line, col, in_str in collector.resolved_refs():
        if (line, col) not in seen_pos:
            seen_pos.add((line, col))
            sites.append(StubSite(stub.path, line, col, member_qn, in_string=in_str))
    for line, col in collector.preserved:
        if (line, col) not in seen_pos:
            seen_pos.add((line, col))
            sites.append(
                StubSite(
                    stub.path,
                    line,
                    col,
                    member_qn,
                    rebinds_local=False,
                    preserve_only=True,
                )
            )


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
        stub = _parse_stub(repo_root, stub_path, parser)
        if stub is None:
            continue
        decls = _find_declarations_in_block(stub.root, rel_parts)
        seen_pos: set[tuple[int, int]] = set()
        for name_node in decls:
            pos = (name_node.start_point[0] + 1, name_node.start_point[1])
            seen_pos.add(pos)
            sites.append(StubSite(stub.path, pos[0], pos[1], member_qn))
        if (
            decls
            and len(rel_parts) == 1
            and not _has_competing_non_decl_binding(stub.root, rel_parts[0])
        ):
            _append_in_stub_refs(sites, seen_pos, stub, rel_parts[0], member_qn, parser)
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
) -> list[tuple[Node, bool, bool, bool]]:
    """Return `(token, rebinds_local, preserve_only, keep_alias)` tuples for `from ... import ...`."""
    tokens: list[tuple[Node, bool, bool, bool]] = []
    for child in stmt.children_by_field_name(cs.FIELD_NAME):
        if child.type == "dotted_name" and _node_text(child) == old_name:
            if preserve_local:
                # Preserve the competing local binding by rewriting `import old`
                # to `import new as old` instead of leaving it unplanned.
                tokens.append((_leaf_identifier(child), False, False, True))
            else:
                tokens.append((_leaf_identifier(child), True, False, False))
        elif child.type == "aliased_import":
            imported = child.child_by_field_name(cs.FIELD_NAME)
            alias = child.child_by_field_name(cs.FIELD_ALIAS)
            if imported is not None and _node_text(imported) == old_name:
                alias_is_old = alias is not None and _node_text(alias) == old_name
                same_local = not preserve_local and alias_is_old
                tokens.append((_leaf_identifier(imported), same_local, False, False))
                if alias_is_old and alias is not None:
                    tokens.append(
                        (_leaf_identifier(alias), same_local, preserve_local, False)
                    )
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


def _import_binds_competing_local(stmt: Node, old_name: str, same_target: bool) -> bool:
    if not same_target:
        return _import_binds_local(stmt, old_name)
    for child in stmt.children_by_field_name(cs.FIELD_NAME):
        if child.type == "aliased_import":
            imported = child.child_by_field_name(cs.FIELD_NAME)
            alias = child.child_by_field_name(cs.FIELD_ALIAS)
            if (
                alias is not None
                and _node_text(alias) == old_name
                and (imported is None or _node_text(imported) != old_name)
            ):
                return True
    return False


def _assignment_binds_local(stmt: Node, name: str) -> bool:
    if stmt.type != "expression_statement" or not stmt.named_children:
        return False
    inner = stmt.named_children[0]
    if inner.type != "assignment":
        return False
    left = inner.child_by_field_name("left")
    return left is not None and name in _binding_names(left)


def _has_competing_binding(
    root: Node,
    project: str,
    rel_posix: str,
    targets: set[str],
    old_name: str,
) -> bool:
    """Whether `root` also binds `old_name` from a local def, another module,
    or a different imported symbol aliased to `old_name`."""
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
            if _import_binds_competing_local(stmt, old_name, resolved in targets):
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
    stub: _ParsedStub,
    project: str,
    targets: set[str],
    member_qn: str,
    old_name: str,
    parser: Parser,
) -> tuple[list[StubSite], bool]:
    found: list[StubSite] = []
    rebinds_any = False
    competing = _has_competing_binding(stub.root, project, stub.path, targets, old_name)
    for raw_stmt in _iter_block_statements(stub.root):
        stmt, _ = _unwrap_stmt(raw_stmt)
        if stmt.type != "import_from_statement":
            continue
        resolved = _resolve_import_from_module(
            project, stub.path, stmt.child_by_field_name("module_name")
        )
        if resolved not in targets:
            continue
        for token, rebinds_local, preserve_only, keep_alias in _matching_import_tokens(
            stmt, old_name, preserve_local=competing
        ):
            rebinds_any = rebinds_any or rebinds_local
            found.append(
                StubSite(
                    stub.path,
                    token.start_point[0] + 1,
                    token.start_point[1],
                    member_qn,
                    rebinds_local=rebinds_local,
                    preserve_only=preserve_only,
                    keep_alias=keep_alias,
                )
            )
    if rebinds_any:
        seen_pos = {(item.line, item.col) for item in found}
        _append_in_stub_refs(found, seen_pos, stub, old_name, member_qn, parser)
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
        stub
        for rel_posix in _iter_skipped_stubs(repo_root)
        if (stub := _parse_stub(repo_root, rel_posix, parser)) is not None
    ]
    reexporting_paths: set[str] = set()
    changed = True
    while changed:
        changed = False
        for stub in parsed:
            if stub.path in reexporting_paths:
                continue
            _found, rebinds_any = _reexport_sites_in_stub(
                stub, project, targets, member_qn, old_name, parser
            )
            if rebinds_any:
                reexporting_paths.add(stub.path)
                stub_qn = _stub_module_qn(project, stub.path)
                before = len(targets)
                targets.update(_target_module_qns(project, stub_qn, stub.path))
                if len(targets) > before:
                    changed = True

    sites: list[StubSite] = []
    seen_keys: set[tuple[str, int, int]] = set()
    for stub in parsed:
        found, _rebinds = _reexport_sites_in_stub(
            stub, project, targets, member_qn, old_name, parser
        )
        for item in found:
            key = (item.path, item.line, item.col)
            if key not in seen_keys:
                seen_keys.add(key)
                sites.append(item)
    return sites, reexporting_paths
