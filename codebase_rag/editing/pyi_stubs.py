"""Plan exact `.pyi` stub declaration and re-export sites for Python `rename` (#3333).

When a Python module `x.py` (or `x/__init__.py`) has a sibling stub `x.pyi`
(or `x/__init__.pyi`), the indexer deliberately skips the stub to avoid a
duplicate `Module` node (#2445). `Renamer` therefore parses the sibling stub
with tree-sitter-python to locate matching declarations (including `@overload`
siblings and nested class members) and explicit re-exports in other skipped
stubs, staging them in the same transaction so `edits undo` reverses them too.
"""

from __future__ import annotations

import ast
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


class StubDeclarationScan(NamedTuple):
    sites: list[StubSite]
    unmatched: set[str]
    issues: list[str]


class StubReexportScan(NamedTuple):
    sites: list[StubSite]
    reexporting_paths: set[str]
    issues: list[str]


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


def _matching_class_body(stmt: Node, head: str) -> Node | None:
    if stmt.type != "class_definition":
        return None
    if _node_text(stmt.child_by_field_name(cs.FIELD_NAME)) != head:
        return None
    return stmt.child_by_field_name(cs.FIELD_BODY)


def _leaf_declaration_nodes(
    stmt: Node, decorated: Node | None, head: str
) -> list[Node]:
    if stmt.type not in ("function_definition", "class_definition"):
        return []
    name_node = stmt.child_by_field_name(cs.FIELD_NAME)
    if name_node is None or _node_text(name_node) != head:
        return []
    nodes = [name_node]
    if decorated is not None and stmt.type == "function_definition":
        nodes.extend(_property_decorator_targets(decorated, head))
    return nodes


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
            body = _matching_class_body(stmt, head)
            if body is not None:
                found.extend(_find_declarations_in_block(body, tail))
        else:
            found.extend(_leaf_declaration_nodes(stmt, decorated, head))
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


def _except_clause_binds_name(stmt: Node, name: str) -> bool:
    if stmt.type != "except_clause":
        return False
    return any(
        child.type == "as_pattern"
        and name in _binding_names(child.child_by_field_name("alias"))
        for child in stmt.named_children
    )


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
        if _except_clause_binds_name(stmt, name):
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
    ambiguous_literal: frozenset[str] = frozenset()
    ambiguous_annotated: frozenset[str] = frozenset()
    ambiguous_type_alias: frozenset[str] = frozenset()


def _unbind_head_names(heads: _TypingHeads, names: Iterable[str]) -> _TypingHeads:
    drop = set(names)
    if not drop:
        return heads

    def _keep(entry: str) -> bool:
        return entry.split(cs.SEPARATOR_DOT, 1)[0] not in drop

    return _TypingHeads(
        literal=frozenset(e for e in heads.literal if _keep(e)),
        annotated=frozenset(e for e in heads.annotated if _keep(e)),
        type_alias=frozenset(e for e in heads.type_alias if _keep(e)),
        ambiguous_literal=frozenset(e for e in heads.ambiguous_literal if _keep(e)),
        ambiguous_annotated=frozenset(e for e in heads.ambiguous_annotated if _keep(e)),
        ambiguous_type_alias=frozenset(
            e for e in heads.ambiguous_type_alias if _keep(e)
        ),
    )


def _import_bound_names(stmt: Node) -> set[str]:
    bound: set[str] = set()
    for child in stmt.children_by_field_name(cs.FIELD_NAME):
        if child.type == "dotted_name":
            bound.add(_node_text(child).split(cs.SEPARATOR_DOT, 1)[0])
        elif child.type == "aliased_import":
            alias = _node_text(child.child_by_field_name(cs.FIELD_ALIAS))
            if alias:
                bound.add(alias)
    return bound


def _record_typing_module_import(
    stmt: Node, literal: set[str], annotated: set[str], type_alias: set[str]
) -> None:
    for child in stmt.children_by_field_name(cs.FIELD_NAME):
        if child.type == "dotted_name":
            mod = _node_text(child)
            alias = mod
        elif child.type == "aliased_import":
            mod = _node_text(child.child_by_field_name(cs.FIELD_NAME))
            alias = _node_text(child.child_by_field_name(cs.FIELD_ALIAS))
        else:
            continue
        if mod in _TYPING_MODULES and alias:
            literal.add(f"{alias}.Literal")
            annotated.add(f"{alias}.Annotated")
            type_alias.add(f"{alias}.TypeAlias")


def _record_typing_import(
    stmt: Node, literal: set[str], annotated: set[str], type_alias: set[str]
) -> None:
    if stmt.type == "import_statement":
        _record_typing_module_import(stmt, literal, annotated, type_alias)
        return
    if (
        stmt.type != "import_from_statement"
        or _node_text(stmt.child_by_field_name("module_name")) not in _TYPING_MODULES
    ):
        return
    buckets = {"Literal": literal, "Annotated": annotated, "TypeAlias": type_alias}
    for child in stmt.children_by_field_name(cs.FIELD_NAME):
        if child.type == "dotted_name":
            imported = _node_text(child)
            if (bucket := buckets.get(imported)) is not None:
                bucket.add(imported)
        elif child.type == "aliased_import":
            imported = _node_text(child.child_by_field_name(cs.FIELD_NAME))
            alias = _node_text(child.child_by_field_name(cs.FIELD_ALIAS))
            if (bucket := buckets.get(imported)) is not None and alias:
                bucket.add(alias)


def _all_head_roots(heads: _TypingHeads) -> set[str]:
    return {
        entry.split(cs.SEPARATOR_DOT, 1)[0]
        for bucket in (heads.literal, heads.annotated, heads.type_alias)
        for entry in bucket
    }


def _update_heads_for_stmt(
    stmt: Node, heads: _TypingHeads
) -> tuple[_TypingHeads, set[str]]:
    """Return `(updated_heads, non_typing_bound_names)` after `stmt` executes."""
    stmt, _ = _unwrap_stmt(stmt)
    if stmt.type in ("import_statement", "import_from_statement"):
        bound = _import_bound_names(stmt)
        cleared = _unbind_head_names(heads, bound)
        lit, ann, ta = (
            set(cleared.literal),
            set(cleared.annotated),
            set(cleared.type_alias),
        )
        _record_typing_import(stmt, lit, ann, ta)
        updated = _TypingHeads(
            frozenset(lit),
            frozenset(ann),
            frozenset(ta),
            cleared.ambiguous_literal,
            cleared.ambiguous_annotated,
            cleared.ambiguous_type_alias,
        )
        return updated, bound - _all_head_roots(updated)
    if stmt.type in ("function_definition", "class_definition"):
        name = _node_text(stmt.child_by_field_name(cs.FIELD_NAME))
        return (_unbind_head_names(heads, (name,)), {name}) if name else (heads, set())
    if stmt.type == "type_alias_statement":
        left = stmt.child_by_field_name("left")
        name = _node_text(left).split("[", 1)[0].strip() if left is not None else ""
        return (_unbind_head_names(heads, (name,)), {name}) if name else (heads, set())
    if stmt.type == "expression_statement" and stmt.named_children:
        return _update_heads_for_assignment(stmt.named_children[0], heads)
    return heads, set()


def _update_heads_for_assignment(
    inner: Node, heads: _TypingHeads
) -> tuple[_TypingHeads, set[str]]:
    if inner.type != "assignment":
        return heads, set()
    left = inner.child_by_field_name("left")
    right = inner.child_by_field_name("right")
    bound = _binding_names(left)
    cleared = _unbind_head_names(heads, bound)
    if left is not None and left.type == "identifier" and right is not None:
        lhs, rhs = _node_text(left), _node_text(right)
        lit, ann, ta = (
            set(cleared.literal),
            set(cleared.annotated),
            set(cleared.type_alias),
        )
        rebound_typing = False
        if rhs in heads.literal:
            lit.add(lhs)
            rebound_typing = True
        elif rhs in heads.annotated:
            ann.add(lhs)
            rebound_typing = True
        elif rhs in heads.type_alias:
            ta.add(lhs)
            rebound_typing = True
        updated = _TypingHeads(
            frozenset(lit),
            frozenset(ann),
            frozenset(ta),
            cleared.ambiguous_literal,
            cleared.ambiguous_annotated,
            cleared.ambiguous_type_alias,
        )
        return updated, set() if rebound_typing else bound
    return cleared, bound


def _join_head_bucket(
    incoming: frozenset[str],
    arms: list[frozenset[str]],
    arm_ambiguous: list[frozenset[str]],
    unbound_any: set[str],
) -> tuple[frozenset[str], frozenset[str]]:
    kept = set.intersection(*(set(bucket) for bucket in arms))
    in_any = set().union(*(set(bucket) for bucket in arms))
    added = {
        entry
        for entry in (in_any - incoming)
        if entry.split(cs.SEPARATOR_DOT, 1)[0] not in unbound_any
    }
    definite = kept | added
    ambiguous = (in_any - definite) | set().union(*(set(a) for a in arm_ambiguous))
    return frozenset(definite), frozenset(ambiguous - definite)


def _join_branch_heads(
    incoming: _TypingHeads, arms: list[tuple[_TypingHeads, set[str]]]
) -> tuple[_TypingHeads, set[str]]:
    if not arms:
        return incoming, set()
    unbound_any = set().union(*(unbound for _heads, unbound in arms))
    lit, amb_lit = _join_head_bucket(
        incoming.literal,
        [h.literal for h, _ in arms],
        [h.ambiguous_literal for h, _ in arms],
        unbound_any,
    )
    ann, amb_ann = _join_head_bucket(
        incoming.annotated,
        [h.annotated for h, _ in arms],
        [h.ambiguous_annotated for h, _ in arms],
        unbound_any,
    )
    ta, amb_ta = _join_head_bucket(
        incoming.type_alias,
        [h.type_alias for h, _ in arms],
        [h.ambiguous_type_alias for h, _ in arms],
        unbound_any,
    )
    return (
        _TypingHeads(lit, ann, ta, amb_lit, amb_ann, amb_ta),
        unbound_any,
    )


def _block_local_bindings(block: Node | None) -> set[str]:
    """Identifiers directly bound by statements in `block` (excluding nested defs)."""
    if block is None:
        return set()
    names: set[str] = set()
    for raw_stmt in _iter_block_statements(block):
        stmt, _ = _unwrap_stmt(raw_stmt)
        if stmt.type in ("function_definition", "class_definition"):
            if name := _node_text(stmt.child_by_field_name(cs.FIELD_NAME)):
                names.add(name)
        elif stmt.type in ("import_statement", "import_from_statement"):
            names.update(_import_bound_names(stmt))
        elif stmt.type == "expression_statement" and stmt.named_children:
            inner = stmt.named_children[0]
            if inner.type in ("assignment", "augmented_assignment"):
                names.update(_binding_names(inner.child_by_field_name("left")))
        elif stmt.type == "for_statement":
            names.update(_binding_names(stmt.child_by_field_name("left")))
    return names


def _plain_string_content(node: Node) -> Node | None:
    if node.type != "string" or any(
        c.type == "interpolation" for c in node.named_children
    ):
        return None
    start = next((c for c in node.named_children if c.type == "string_start"), None)
    if start is not None and any(ch in _node_text(start).lower() for ch in ("b", "f")):
        return None
    contents = [c for c in node.named_children if c.type == "string_content"]
    if len(contents) != 1 or contents[0].text is None or b"\\" in contents[0].text:
        return None
    return contents[0]


class _RefCollector:
    """Collect unshadowed bare and quoted-type references in a Python `.pyi` stub."""

    def __init__(
        self,
        name: str,
        view: bytes,
        parser: Parser,
        heads: _TypingHeads | None = None,
        new_name: str | None = None,
        enclosing_bindings: frozenset[str] = frozenset(),
    ) -> None:
        self.name = name
        self.view = view
        self.parser = parser
        self.heads = heads or _TypingHeads()
        self.new_name = new_name
        self.enclosing_bindings = enclosing_bindings
        self.refs: list[tuple[int, bool]] = []
        self.preserved: list[tuple[int, int]] = []
        self.issues: list[tuple[int, str]] = []
        self._arm_unbound: set[str] = set()

    def _record_ref(self, byte_offset: int, *, in_string: bool) -> None:
        if self.new_name is not None and self.new_name in self.enclosing_bindings:
            line, _col = byte_to_line_col(self.view, byte_offset)
            self.issues.append(
                (line, f"would be captured by enclosing binding `{self.new_name}`")
            )
        self.refs.append((byte_offset, in_string))

    def _add_node(self, node: Node) -> None:
        self._record_ref(node.start_byte, in_string=False)

    def resolved_refs(self) -> list[tuple[int, int, bool]]:
        return [
            (*byte_to_line_col(self.view, offset), in_str)
            for offset, in_str in self.refs
        ]

    def _preserve_all_identifiers(
        self, node: Node, *, skip_ids: set[int] | None = None
    ) -> None:
        skipped = skip_ids or set()
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur.id in skipped:
                continue
            if cur.type == "identifier" and _node_text(cur) == self.name:
                self.preserved.append((cur.start_point[0] + 1, cur.start_point[1]))
            else:
                stack.extend(cur.named_children)

    def _visit_param_defaults(self, params: Node | None) -> set[int]:
        visited_ids: set[int] = set()
        if params is None:
            return visited_ids
        for child in params.named_children:
            if child.type in ("default_parameter", "typed_default_parameter"):
                val = child.child_by_field_name("value")
                if val is not None:
                    visited_ids.add(val.id)
                    self.visit(val, in_type=False)
        return visited_ids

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
            elif (
                inner.type in ("constrained_type", "default_type")
                and len(inner.named_children) >= 2
            ):
                bound_names.update(_binding_names(inner.named_children[0]))
                bound_exprs.append(inner.named_children[1])
            elif inner.type in ("splat_type", "dictionary_splat_type"):
                bound_names.update(_binding_names(inner))
        return bound_names, bound_exprs

    def _parse_quoted_type(self, content_bytes: bytes, outer_byte: int) -> list[int]:
        wrapped = _STRING_TYPE_PREFIX + content_bytes + _STRING_TYPE_SUFFIX
        inner_root = self.parser.parse(wrapped).root_node
        if inner_root.has_error:
            return []
        sub = _RefCollector(
            self.name,
            wrapped,
            self.parser,
            self.heads,
            self.new_name,
            self.enclosing_bindings,
        )
        sub.visit(inner_root)
        if sub.issues:
            outer_line, _col = byte_to_line_col(self.view, outer_byte)
            for _sub_line, detail in sub.issues:
                self.issues.append((outer_line, detail))
        prefix_len = len(_STRING_TYPE_PREFIX)
        content_end = prefix_len + len(content_bytes)
        return [
            sub_byte - prefix_len
            for sub_byte, _sub_str in sub.refs
            if prefix_len <= sub_byte < content_end
        ]

    def _collect_string_type(self, node: Node) -> None:
        content = _plain_string_content(node)
        if content is None or content.text is None:
            return
        for rel_byte in self._parse_quoted_type(content.text, content.start_byte):
            self._record_ref(content.start_byte + rel_byte, in_string=True)

    def _collect_concatenated_string_type(self, node: Node) -> None:
        segments: list[tuple[int, int, int]] = []
        chunks: list[bytes] = []
        cursor = 0
        for child in node.named_children:
            content = _plain_string_content(child)
            if content is None or content.text is None:
                return
            end = cursor + len(content.text)
            segments.append((cursor, end, content.start_byte))
            chunks.append(content.text)
            cursor = end
        name_len = len(self.name.encode(cs.ENCODING_UTF8))
        for rel_start in self._parse_quoted_type(b"".join(chunks), node.start_byte):
            rel_end = rel_start + name_len
            hit = next(
                (
                    orig_start + rel_start - seg_start
                    for seg_start, seg_end, orig_start in segments
                    if seg_start <= rel_start and rel_end <= seg_end
                ),
                None,
            )
            if hit is not None:
                self._record_ref(hit, in_string=True)
            else:
                self.issues.append(
                    (
                        node.start_point[0] + 1,
                        "quoted type reference spans concatenated string fragments",
                    )
                )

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

    def _collect_param_annotations(
        self, params: Node | None, *, include_defaults: bool = True
    ) -> None:
        if params is None:
            return
        for child in params.named_children:
            if child.type in (
                "typed_parameter",
                "default_parameter",
                "typed_default_parameter",
            ):
                self.visit(child.child_by_field_name("type"), in_type=True)
                if include_defaults:
                    self.visit(child.child_by_field_name("value"), in_type=False)

    def _visit_non_type_arg(self, node: Node) -> None:
        if node.type in ("type", "type_parameter"):
            for child in node.named_children:
                self._visit_non_type_arg(child)
            return
        self.visit(node, in_type=False)

    def _has_quoted_name_ref(self, *nodes: Node | None) -> bool:
        probe = _RefCollector(
            self.name,
            self.view,
            self.parser,
            self.heads,
            self.new_name,
            self.enclosing_bindings,
        )
        for item in nodes:
            probe.visit(item, in_type=True)
        return any(in_str for _off, in_str in probe.refs) or bool(probe.issues)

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
        if in_type and head_text in self.heads.ambiguous_literal:
            if self._has_quoted_name_ref(args):
                self.issues.append(
                    (
                        node.start_point[0] + 1,
                        f"ambiguous typing alias `{head_text}` across conditional branches",
                    )
                )
            self._visit_non_type_arg(args)
            return
        if head_text in self.heads.annotated:
            self._visit_annotated_args(args.named_children, in_type, ambiguous=False)
            return
        if in_type and head_text in self.heads.ambiguous_annotated:
            self._visit_annotated_args(
                args.named_children, in_type, ambiguous=True, head_text=head_text
            )
            return
        self.visit(args, in_type=in_type)

    def _visit_annotated_args(
        self,
        items: list[Node],
        in_type: bool,
        *,
        ambiguous: bool,
        head_text: str = "",
    ) -> None:
        for idx, arg in enumerate(items):
            if in_type and idx == 0:
                self.visit(arg, in_type=True)
                continue
            if ambiguous and self._has_quoted_name_ref(arg):
                self.issues.append(
                    (
                        arg.start_point[0] + 1,
                        f"ambiguous typing alias `{head_text}` across conditional branches",
                    )
                )
            self._visit_non_type_arg(arg)

    def _visit_subscript(self, node: Node, in_type: bool) -> None:
        head = node.child_by_field_name("value")
        head_text = _node_text(head)
        self.visit(head, in_type=in_type)
        subs = node.children_by_field_name("subscript")
        if head_text in self.heads.literal:
            for sub in subs:
                self._visit_non_type_arg(sub)
            return
        if in_type and head_text in self.heads.ambiguous_literal:
            if self._has_quoted_name_ref(*subs):
                self.issues.append(
                    (
                        node.start_point[0] + 1,
                        f"ambiguous typing alias `{head_text}` across conditional branches",
                    )
                )
            for sub in subs:
                self._visit_non_type_arg(sub)
            return
        if head_text in self.heads.annotated:
            self._visit_annotated_args(subs, in_type, ambiguous=False)
            return
        if in_type and head_text in self.heads.ambiguous_annotated:
            self._visit_annotated_args(
                subs, in_type, ambiguous=True, head_text=head_text
            )
            return
        for sub in subs:
            self.visit(sub, in_type=in_type)

    def _visit_class_def(
        self, node: Node, tp_names: set[str], tp_bounds: list[Node]
    ) -> None:
        if self.name in tp_names:
            self._preserve_all_identifiers(node)
            return
        saved_heads, saved_bindings = self.heads, self.enclosing_bindings
        self.heads = _unbind_head_names(saved_heads, tp_names)
        self.enclosing_bindings = saved_bindings | tp_names
        try:
            for expr in tp_bounds:
                self.visit(expr, in_type=True)
            self.visit(node.child_by_field_name("superclasses"), in_type=True)
            body = node.child_by_field_name(cs.FIELD_BODY)
            if not _scope_binds_name(body, self.name):
                body_bindings = _block_local_bindings(body)
                self.enclosing_bindings = self.enclosing_bindings | body_bindings
                self._visit_scoped_block(body)
        finally:
            self.heads, self.enclosing_bindings = saved_heads, saved_bindings

    def _visit_func_def(
        self, node: Node, tp_names: set[str], tp_bounds: list[Node]
    ) -> None:
        params = node.child_by_field_name("parameters")
        # PEP 695: parameter defaults evaluate in the enclosing scope, outside
        # the function's type-parameter scope.
        default_ids = self._visit_param_defaults(params)
        if self.name in tp_names:
            self._preserve_all_identifiers(node, skip_ids=default_ids)
            return
        saved_heads, saved_bindings = self.heads, self.enclosing_bindings
        self.heads = _unbind_head_names(saved_heads, tp_names)
        self.enclosing_bindings = saved_bindings | tp_names
        try:
            for expr in tp_bounds:
                self.visit(expr, in_type=True)
            self._collect_param_annotations(params, include_defaults=False)
            self.visit(node.child_by_field_name("return_type"), in_type=True)
            body = node.child_by_field_name(cs.FIELD_BODY)
            p_names = _param_names(params)
            if self.name not in p_names and not _scope_binds_name(body, self.name):
                body_bindings = p_names | _block_local_bindings(body)
                self.heads = _unbind_head_names(self.heads, p_names)
                self.enclosing_bindings = self.enclosing_bindings | body_bindings
                self._visit_scoped_block(body)
        finally:
            self.heads, self.enclosing_bindings = saved_heads, saved_bindings

    def _visit_func_or_class(self, node: Node) -> None:
        type_params = node.child_by_field_name("type_parameters")
        tp_names, tp_bounds = self._type_param_names(type_params)
        if node.type == "class_definition":
            self._visit_class_def(node, tp_names, tp_bounds)
        else:
            self._visit_func_def(node, tp_names, tp_bounds)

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
        saved_heads, saved_bindings = self.heads, self.enclosing_bindings
        self.heads = _unbind_head_names(saved_heads, tp_names)
        self.enclosing_bindings = saved_bindings | tp_names
        try:
            for expr in tp_bounds:
                self.visit(expr, in_type=True)
            self.visit(node.child_by_field_name("right"), in_type=True)
        finally:
            self.heads, self.enclosing_bindings = saved_heads, saved_bindings

    def _visit_scoped_block(self, container: Node | None) -> None:
        if container is None:
            return
        for child in container.named_children:
            stmt, _ = _unwrap_stmt(child)
            if stmt.type in ("import_statement", "import_from_statement"):
                self.heads, unbound = _update_heads_for_stmt(stmt, self.heads)
                self._arm_unbound.update(unbound)
                continue
            self.visit(child, in_type=False)
            self.heads, unbound = _update_heads_for_stmt(stmt, self.heads)
            self._arm_unbound.update(unbound)

    def _run_branch(
        self, incoming: _TypingHeads, *nodes: Node | None
    ) -> tuple[_TypingHeads, set[str]]:
        self.heads = incoming
        self._arm_unbound = set()
        for node in nodes:
            self.visit(node, in_type=False)
        return self.heads, self._arm_unbound

    def _visit_if_statement(self, node: Node) -> None:
        incoming = self.heads
        outer_unbound = self._arm_unbound
        self.visit(node.child_by_field_name("condition"), in_type=False)
        arms: list[tuple[_TypingHeads, set[str]]] = [
            self._run_branch(incoming, node.child_by_field_name("consequence"))
        ]
        has_else = False
        for alt in node.children_by_field_name("alternative"):
            if alt.type == "elif_clause":
                arms.append(
                    self._run_branch(
                        incoming,
                        alt.child_by_field_name("condition"),
                        alt.child_by_field_name("consequence"),
                    )
                )
            elif alt.type == "else_clause":
                has_else = True
                arms.append(
                    self._run_branch(incoming, alt.child_by_field_name(cs.FIELD_BODY))
                )
        if not has_else:
            arms.append((incoming, set()))
        self.heads, merged_unbound = _join_branch_heads(incoming, arms)
        self._arm_unbound = outer_unbound | merged_unbound

    def _visit_try_statement(self, node: Node) -> None:
        incoming = self.heads
        outer_unbound = self._arm_unbound
        try_heads, try_unbound = self._run_branch(
            incoming, node.child_by_field_name(cs.FIELD_BODY)
        )
        arms: list[tuple[_TypingHeads, set[str]]] = []
        else_node: Node | None = None
        finally_node: Node | None = None
        for child in node.named_children:
            if child.type in ("except_clause", "except_group_clause"):
                arms.append(self._run_branch(incoming, *child.named_children))
            elif child.type == "else_clause":
                else_node = child
            elif child.type == "finally_clause":
                finally_node = child
        if else_node is not None:
            else_heads, else_unbound = self._run_branch(
                try_heads, else_node.child_by_field_name(cs.FIELD_BODY)
            )
            arms.append((else_heads, try_unbound | else_unbound))
        else:
            arms.append((try_heads, try_unbound))
        self.heads, merged_unbound = _join_branch_heads(incoming, arms)
        self._arm_unbound = outer_unbound | merged_unbound
        if finally_node is not None:
            for child in finally_node.named_children:
                self.visit(child, in_type=False)

    def _visit_match_statement(self, node: Node) -> None:
        incoming = self.heads
        outer_unbound = self._arm_unbound
        self.visit(node.child_by_field_name("subject"), in_type=False)
        arms: list[tuple[_TypingHeads, set[str]]] = []
        body = node.child_by_field_name(cs.FIELD_BODY)
        if body is not None:
            for clause in body.named_children:
                if clause.type == "case_clause":
                    arms.append(self._run_branch(incoming, *clause.named_children))
        self.heads, merged_unbound = _join_branch_heads(incoming, arms)
        self._arm_unbound = outer_unbound | merged_unbound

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
            ann_text = _node_text(ann)
            right = node.child_by_field_name("right")
            if (
                ann_text in self.heads.ambiguous_type_alias
                and self._has_quoted_name_ref(right)
            ):
                self.issues.append(
                    (
                        node.start_point[0] + 1,
                        f"ambiguous typing alias `{ann_text}` across conditional branches",
                    )
                )
            self.visit(right, in_type=ann_text in self.heads.type_alias)
            return True
        if kind == "generic_type":
            self._visit_generic_type(node, in_type)
            return True
        if kind == "subscript" and in_type:
            self._visit_subscript(node, in_type)
            return True
        return False

    def _visit_branch_node(self, node: Node) -> bool:
        kind = node.type
        if kind == "if_statement":
            self._visit_if_statement(node)
            return True
        if kind == "try_statement":
            self._visit_try_statement(node)
            return True
        if kind == "match_statement":
            self._visit_match_statement(node)
            return True
        return False

    def _visit_scope_node(self, node: Node) -> bool:
        if self._visit_branch_node(node):
            return True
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

    def _visit_leaf(self, node: Node, in_type: bool) -> bool:
        kind = node.type
        if kind == "identifier":
            if _node_text(node) == self.name:
                self._add_node(node)
            return True
        if kind == "string":
            if in_type:
                self._collect_string_type(node)
            return True
        if kind == "concatenated_string":
            if in_type:
                self._collect_concatenated_string_type(node)
            return True
        return False

    def visit(self, node: Node | None, *, in_type: bool = False) -> None:
        if node is None or node.type in _SKIP_REF_NODES:
            return
        if node.type in ("module", "block"):
            self._visit_scoped_block(node)
            return
        if self._visit_leaf(node, in_type):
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
    *,
    new_name: str | None = None,
) -> list[str]:
    collector = _RefCollector(name, stub.view, parser, new_name=new_name)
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
    return [f"{stub.path}:{line}: {detail}" for line, detail in collector.issues]


def _block_has_non_decl_binding(container: Node, name: str) -> bool:
    """Whether `container` binds `name` via assignment, annotation, import, or type alias."""
    if _has_competing_non_decl_binding(container, name):
        return True
    for raw_stmt in _iter_block_statements(container):
        stmt, _ = _unwrap_stmt(raw_stmt)
        if stmt.type == "type_alias_statement":
            left = stmt.child_by_field_name("left")
            lhs = _node_text(left).split("[", 1)[0].strip() if left is not None else ""
            if lhs == name:
                return True
    return False


def _scope_has_non_decl_binding(container: Node, rel_parts: tuple[str, ...]) -> bool:
    """Whether the target scope for `rel_parts` binds `rel_parts[-1]` non-def/class."""
    if not rel_parts:
        return False
    head, tail = rel_parts[0], rel_parts[1:]
    if not tail:
        return _block_has_non_decl_binding(container, head)
    for raw_stmt in _iter_block_statements(container):
        stmt, _ = _unwrap_stmt(raw_stmt)
        if stmt.type != "class_definition":
            continue
        name_node = stmt.child_by_field_name(cs.FIELD_NAME)
        body = stmt.child_by_field_name(cs.FIELD_BODY)
        if _node_text(name_node) == head and body is not None:
            if _scope_has_non_decl_binding(body, tail):
                return True
    return False


def _is_private_name(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _stub_intentionally_omits(root: Node, rel_parts: tuple[str, ...]) -> bool:
    """Whether `root` is a public-only stub that intentionally omits `rel_parts`."""
    if _find_declarations_in_block(root, (*rel_parts[:-1], "__getattr__")):
        return False
    if _scope_has_non_decl_binding(root, rel_parts):
        return False
    if len(rel_parts) > 1 and not _find_declarations_in_block(root, rel_parts[:-1]):
        for idx in range(1, len(rel_parts)):
            if _scope_has_non_decl_binding(root, rel_parts[:idx]):
                return False
        return any(_is_private_name(part) for part in rel_parts[:-1])
    leaf = rel_parts[-1]
    if len(rel_parts) == 1:
        has_all, static_names = _extract_static_all(root)
        if has_all:
            return static_names is not None and leaf not in static_names
    return _is_private_name(leaf)


def _stub_decl_collision_issue(
    stub: _ParsedStub,
    rel_parts: tuple[str, ...],
    decls: list[Node],
    new_name: str | None,
) -> str | None:
    if new_name is None or new_name == rel_parts[-1]:
        return None
    colliding = _find_declarations_in_block(stub.root, (*rel_parts[:-1], new_name)) or (
        len(rel_parts) == 1 and _has_competing_non_decl_binding(stub.root, new_name)
    )
    if not colliding:
        return None
    return (
        f"{stub.path}:{decls[0].start_point[0] + 1}: "
        f"replacement `{new_name}` collides with existing binding in stub"
    )


def _scan_stub_declarations(
    stub: _ParsedStub,
    rel_parts: tuple[str, ...],
    member_qn: str,
    parser: Parser,
    new_name: str | None,
) -> tuple[list[StubSite], bool, list[str]]:
    decls = _find_declarations_in_block(stub.root, rel_parts)
    if not decls:
        return [], not _stub_intentionally_omits(stub.root, rel_parts), []
    issues: list[str] = []
    if collision := _stub_decl_collision_issue(stub, rel_parts, decls, new_name):
        issues.append(collision)
    sites: list[StubSite] = []
    seen_pos: set[tuple[int, int]] = set()
    for name_node in decls:
        pos = (name_node.start_point[0] + 1, name_node.start_point[1])
        seen_pos.add(pos)
        sites.append(StubSite(stub.path, pos[0], pos[1], member_qn))
    if len(rel_parts) == 1 and not _has_competing_non_decl_binding(
        stub.root, rel_parts[0]
    ):
        issues.extend(
            _append_in_stub_refs(
                sites,
                seen_pos,
                stub,
                rel_parts[0],
                member_qn,
                parser,
                new_name=new_name,
            )
        )
    return sites, False, issues


def stub_declaration_sites(
    repo_root: Path,
    stub_paths: Iterable[str],
    member_qn: str,
    module_qn: str,
    parser: Parser,
    *,
    new_name: str | None = None,
) -> StubDeclarationScan:
    """Locate matching declaration name tokens and in-stub references in sibling `.pyi` files."""
    natural = qn_markers.strip_dup_marker(member_qn)
    prefix = f"{module_qn}{cs.SEPARATOR_DOT}"
    if not natural.startswith(prefix):
        return StubDeclarationScan([], set(), [])
    rel_parts = tuple(natural[len(prefix) :].split(cs.SEPARATOR_DOT))
    sites: list[StubSite] = []
    unmatched: set[str] = set()
    issues: list[str] = []
    for stub_path in sorted(set(stub_paths)):
        stub = _parse_stub(repo_root, stub_path, parser)
        if stub is None:
            continue
        stub_sites, is_unmatched, stub_issues = _scan_stub_declarations(
            stub, rel_parts, member_qn, parser, new_name
        )
        if is_unmatched:
            unmatched.add(stub.path)
        sites.extend(stub_sites)
        issues.extend(stub_issues)
    return StubDeclarationScan(sites, unmatched, issues)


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


def _aliased_import_tokens(
    child: Node, old_name: str, preserve_local: bool
) -> list[tuple[Node, bool, bool, bool]]:
    imported = child.child_by_field_name(cs.FIELD_NAME)
    if imported is None or _node_text(imported) != old_name:
        return []
    alias = child.child_by_field_name(cs.FIELD_ALIAS)
    alias_is_old = alias is not None and _node_text(alias) == old_name
    same_local = not preserve_local and alias_is_old
    tokens: list[tuple[Node, bool, bool, bool]] = [
        (_leaf_identifier(imported), same_local, False, False)
    ]
    if alias_is_old and alias is not None:
        tokens.append((_leaf_identifier(alias), same_local, preserve_local, False))
    return tokens


def _matching_import_tokens(
    stmt: Node, old_name: str, *, preserve_local: bool = False
) -> list[tuple[Node, bool, bool, bool]]:
    """Return `(token, rebinds_local, preserve_only, keep_alias)` tuples for `from ... import ...`."""
    tokens: list[tuple[Node, bool, bool, bool]] = []
    for child in stmt.children_by_field_name(cs.FIELD_NAME):
        if child.type == "dotted_name" and _node_text(child) == old_name:
            # When preserving a competing local binding, rewrite `import old`
            # to `import new as old` instead of leaving it unplanned.
            tokens.append(
                (_leaf_identifier(child), not preserve_local, False, preserve_local)
            )
        elif child.type == "aliased_import":
            tokens.extend(_aliased_import_tokens(child, old_name, preserve_local))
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


class _ReexportContext(NamedTuple):
    repo_root: Path
    project: str
    member_qn: str
    old_name: str
    parser: Parser
    new_name: str | None = None


def _string_literal_value(node: Node) -> str | None:
    if node.type not in ("string", "concatenated_string"):
        return None
    try:
        val = ast.literal_eval(_node_text(node))
    except (SyntaxError, ValueError):
        return None
    return val if isinstance(val, str) else None


def _string_literals_from_seq(node: Node | None) -> list[str] | None:
    if node is None or node.type not in ("list", "tuple"):
        return None
    out: list[str] = []
    for child in node.named_children:
        if child.type == "comment":
            continue
        val = _string_literal_value(child)
        if val is None:
            return None
        out.append(val)
    return out


def _apply_all_call(inner: Node, names: set[str]) -> tuple[bool, bool]:
    fn = inner.child_by_field_name("function")
    if fn is None or fn.type != "attribute":
        return False, True
    if _node_text(fn.child_by_field_name("object")) != "__all__":
        return False, True
    method = _node_text(fn.child_by_field_name("attribute"))
    arg_list = inner.child_by_field_name("arguments")
    args = [
        c
        for c in (arg_list.named_children if arg_list is not None else ())
        if c.type != "comment"
    ]
    if method == "append" and len(args) == 1:
        val = _string_literal_value(args[0])
        if val is None:
            return True, False
        names.add(val)
        return True, True
    if method == "extend" and len(args) == 1:
        vals = _string_literals_from_seq(args[0])
        if vals is None:
            return True, False
        names.update(vals)
        return True, True
    return True, False


def _apply_all_assignment(
    inner: Node, names: set[str], *, conditional: bool
) -> tuple[bool, bool]:
    left = inner.child_by_field_name("left")
    if "__all__" not in _binding_names(left):
        return False, True
    if left is None or left.type != "identifier":
        return True, False
    vals = _string_literals_from_seq(inner.child_by_field_name("right"))
    if vals is None:
        return True, False
    if not conditional:
        names.clear()
    names.update(vals)
    return True, True


def _apply_all_augmented(inner: Node, names: set[str]) -> tuple[bool, bool]:
    if _node_text(inner.child_by_field_name("left")) != "__all__":
        return False, True
    vals = _string_literals_from_seq(inner.child_by_field_name("right"))
    if vals is None:
        return True, False
    names.update(vals)
    return True, True


def _apply_all_stmt(
    stmt: Node, names: set[str], *, conditional: bool
) -> tuple[bool, bool]:
    stmt, _ = _unwrap_stmt(stmt)
    if stmt.type == "delete_statement":
        deletes_all = any(
            c.type == "identifier" and _node_text(c) == "__all__"
            for c in stmt.named_children
        )
        return (True, False) if deletes_all else (False, True)
    if stmt.type != "expression_statement" or not stmt.named_children:
        return False, True
    inner = stmt.named_children[0]
    if inner.type == "assignment":
        return _apply_all_assignment(inner, names, conditional=conditional)
    if inner.type == "augmented_assignment":
        return _apply_all_augmented(inner, names)
    if inner.type == "call":
        return _apply_all_call(inner, names)
    return False, True


def _iter_module_statements_with_cond(
    container: Node, *, conditional: bool = False
) -> Iterable[tuple[Node, bool]]:
    for child in container.named_children:
        if child.type == "block":
            yield from _iter_module_statements_with_cond(child, conditional=conditional)
        elif child.type in _CONTROL_CONTAINERS:
            for branch in child.named_children:
                if branch.type == "block" or branch.type in _CONTROL_CONTAINERS:
                    yield from _iter_module_statements_with_cond(
                        branch, conditional=True
                    )
        else:
            yield child, conditional


def _extract_static_all(root: Node) -> tuple[bool, frozenset[str] | None]:
    """Return `(defines_all, static_names)` for top-level `__all__` in `root`."""
    saw_all = False
    names: set[str] = set()
    for stmt, conditional in _iter_module_statements_with_cond(root):
        touched, static_ok = _apply_all_stmt(stmt, names, conditional=conditional)
        if not touched:
            continue
        saw_all = True
        if not static_ok:
            return True, None
    return saw_all, (frozenset(names) if saw_all else None)


def _sibling_pair(rel_path: str) -> tuple[str, str]:
    posix = PurePosixPath(rel_path)
    return posix.with_suffix(cs.EXT_PYI).as_posix(), posix.with_suffix(
        cs.EXT_PY
    ).as_posix()


class _ReexportSets(NamedTuple):
    targets: set[str]
    wildcard_targets: set[str]
    unknown_wildcard_targets: set[str]
    no_all_wildcard_targets: set[str]


def _module_wildcard_status(
    repo_root: Path, rel_path: str, old_name: str, parser: Parser
) -> tuple[str, bool]:
    """Return `(status, has_explicit_all)` where status is `'yes' | 'no' | 'unknown'`."""
    stub_rel, py_rel = _sibling_pair(rel_path)
    for cand in (stub_rel, py_rel):
        parsed = _parse_stub(repo_root, cand, parser)
        if parsed is None:
            continue
        has_all, static_names = _extract_static_all(parsed.root)
        if has_all:
            if static_names is None:
                return "unknown", True
            return ("yes" if old_name in static_names else "no"), True
    return ("no" if old_name.startswith("_") else "yes"), False


def _record_wildcard_status(
    sets: _ReexportSets,
    qns: set[str],
    status: str,
    has_explicit_all: bool,
) -> None:
    if status == "yes":
        sets.wildcard_targets.update(qns)
        if not has_explicit_all:
            sets.no_all_wildcard_targets.update(qns)
    elif status == "unknown":
        sets.unknown_wildcard_targets.update(qns)


def _module_qn_candidate_paths(
    repo_root: Path, project: str, module_qn: str
) -> list[str]:
    prefix = f"{project}{cs.SEPARATOR_DOT}"
    if not module_qn.startswith(prefix):
        return []
    sub = module_qn[len(prefix) :].replace(cs.SEPARATOR_DOT, "/")
    candidates: list[str] = []
    for root_prefix in ("", "src/"):
        for suffix in (
            cs.EXT_PYI,
            cs.EXT_PY,
            f"/__init__{cs.EXT_PYI}",
            f"/__init__{cs.EXT_PY}",
        ):
            rel = f"{root_prefix}{sub}{suffix}"
            if is_regular_file(repo_root / rel):
                candidates.append(rel)
    return candidates


def _iter_wildcard_import_modules(
    root: Node, project: str, rel_path: str
) -> Iterable[str]:
    for raw_stmt in _iter_block_statements(root):
        stmt, _ = _unwrap_stmt(raw_stmt)
        if stmt.type == "import_from_statement" and any(
            c.type == "wildcard_import" for c in stmt.named_children
        ):
            if nested := _resolve_import_from_module(
                project, rel_path, stmt.child_by_field_name("module_name")
            ):
                yield nested


def _module_qn_exports_via_wildcard(
    ctx: _ReexportContext,
    module_qn: str,
    seen: set[str] | None = None,
) -> bool:
    """Whether non-target project module `module_qn` may export `ctx.old_name` via `*`."""
    visited = seen if seen is not None else set()
    if module_qn in visited:
        return False
    visited.add(module_qn)
    candidates = _module_qn_candidate_paths(ctx.repo_root, ctx.project, module_qn)
    if not candidates:
        return False
    primary = candidates[0]
    status, _has_all = _module_wildcard_status(
        ctx.repo_root, primary, ctx.old_name, ctx.parser
    )
    if status != "yes":
        return status == "unknown"
    parsed = _parse_stub(ctx.repo_root, primary, ctx.parser)
    if parsed is None:
        return False
    has_all, static_names = _extract_static_all(parsed.root)
    if has_all:
        return static_names is None or ctx.old_name in static_names
    if _find_declarations_in_block(parsed.root, (ctx.old_name,)) or (
        _has_competing_non_decl_binding(parsed.root, ctx.old_name)
    ):
        return True
    return any(
        _module_qn_exports_via_wildcard(ctx, nested, visited)
        for nested in _iter_wildcard_import_modules(
            parsed.root, ctx.project, parsed.path
        )
    )


def _import_from_competes(
    stmt: Node,
    stub_path: str,
    ctx: _ReexportContext,
    targets: set[str],
) -> bool:
    resolved = _resolve_import_from_module(
        ctx.project, stub_path, stmt.child_by_field_name("module_name")
    )
    if _import_binds_competing_local(stmt, ctx.old_name, resolved in targets):
        return True
    return bool(
        resolved
        and resolved not in targets
        and any(c.type == "wildcard_import" for c in stmt.named_children)
        and _module_qn_exports_via_wildcard(ctx, resolved)
    )


def _has_competing_binding(
    stub: _ParsedStub,
    ctx: _ReexportContext,
    targets: set[str],
) -> bool:
    """Whether `stub` also binds `old_name` from a local def, another module,
    a different imported symbol aliased to `old_name`, or another wildcard import."""
    if _find_declarations_in_block(stub.root, (ctx.old_name,)):
        return True
    for raw_stmt in _iter_block_statements(stub.root):
        stmt, _ = _unwrap_stmt(raw_stmt)
        if _assignment_binds_local(stmt, ctx.old_name):
            return True
        if stmt.type == "import_statement" and _import_binds_local(stmt, ctx.old_name):
            return True
        if stmt.type == "import_from_statement" and _import_from_competes(
            stmt, stub.path, ctx, targets
        ):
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


def _append_preserved_bare_refs(
    found: list[StubSite],
    seen_pos: set[tuple[int, int]],
    stub: _ParsedStub,
    ctx: _ReexportContext,
) -> None:
    collector = _RefCollector(ctx.old_name, stub.view, ctx.parser)
    collector.visit(stub.root)
    for line, col, in_str in collector.resolved_refs():
        if (line, col) in seen_pos or in_str:
            continue
        seen_pos.add((line, col))
        found.append(
            StubSite(
                stub.path,
                line,
                col,
                ctx.member_qn,
                rebinds_local=False,
                preserve_only=True,
            )
        )


def _check_wildcard_reexport_stmt(
    stmt: Node,
    stub: _ParsedStub,
    ctx: _ReexportContext,
    resolved: str,
    sets: _ReexportSets,
    competing: bool,
) -> tuple[bool, bool, str | None]:
    """Return `(rebinds, known_non_exporting, refusal_issue)` for a wildcard import."""
    line = stmt.start_point[0] + 1
    if resolved in sets.unknown_wildcard_targets:
        return (
            False,
            False,
            f"{stub.path}:{line}: wildcard import from `{resolved}` has non-static "
            f"`__all__`; cannot verify whether `{ctx.old_name}` is re-exported",
        )
    if resolved not in sets.wildcard_targets:
        return False, True, None
    if competing:
        return False, False, None
    if (
        ctx.new_name is not None
        and ctx.new_name.startswith("_")
        and resolved in sets.no_all_wildcard_targets
    ):
        return (
            True,
            False,
            f"{stub.path}:{line}: wildcard import from `{resolved}` will not "
            f"re-export private replacement `{ctx.new_name}`",
        )
    return True, False, None


def _reexport_collision_issue(stub: _ParsedStub, ctx: _ReexportContext) -> str | None:
    if ctx.new_name is None or ctx.new_name == ctx.old_name:
        return None
    if _find_declarations_in_block(
        stub.root, (ctx.new_name,)
    ) or _has_competing_non_decl_binding(stub.root, ctx.new_name):
        return (
            f"{stub.path}:1: replacement `{ctx.new_name}` collides with "
            "existing binding in re-exporting stub"
        )
    return None


def _collect_stmt_reexports(
    stmt: Node,
    stub: _ParsedStub,
    ctx: _ReexportContext,
    sets: _ReexportSets,
    competing: bool,
) -> tuple[list[StubSite], bool, bool, str | None]:
    resolved = _resolve_import_from_module(
        ctx.project, stub.path, stmt.child_by_field_name("module_name")
    )
    if resolved not in sets.targets:
        return [], False, False, None
    rebinds = False
    excluded_wc = False
    issue: str | None = None
    if any(child.type == "wildcard_import" for child in stmt.named_children):
        rebinds, excluded_wc, issue = _check_wildcard_reexport_stmt(
            stmt, stub, ctx, resolved, sets, competing
        )
    sites: list[StubSite] = []
    for token, rebinds_local, preserve_only, keep_alias in _matching_import_tokens(
        stmt, ctx.old_name, preserve_local=competing
    ):
        rebinds = rebinds or rebinds_local
        sites.append(
            StubSite(
                stub.path,
                token.start_point[0] + 1,
                token.start_point[1],
                ctx.member_qn,
                rebinds_local=rebinds_local,
                preserve_only=preserve_only,
                keep_alias=keep_alias,
            )
        )
    return sites, rebinds, excluded_wc, issue


def _reexport_sites_in_stub(
    stub: _ParsedStub,
    ctx: _ReexportContext,
    sets: _ReexportSets,
) -> tuple[list[StubSite], bool, list[str]]:
    found: list[StubSite] = []
    issues: list[str] = []
    rebinds_any = False
    non_exporting_wildcard = False
    competing = _has_competing_binding(stub, ctx, sets.targets)
    for raw_stmt in _iter_block_statements(stub.root):
        stmt, _ = _unwrap_stmt(raw_stmt)
        if stmt.type != "import_from_statement":
            continue
        stmt_sites, stmt_rebinds, stmt_excl, stmt_issue = _collect_stmt_reexports(
            stmt, stub, ctx, sets, competing
        )
        found.extend(stmt_sites)
        rebinds_any = rebinds_any or stmt_rebinds
        non_exporting_wildcard = non_exporting_wildcard or stmt_excl
        if stmt_issue is not None:
            issues.append(stmt_issue)
    seen_pos = {(item.line, item.col) for item in found}
    if rebinds_any:
        if collision := _reexport_collision_issue(stub, ctx):
            issues.append(collision)
        issues.extend(
            _append_in_stub_refs(
                found,
                seen_pos,
                stub,
                ctx.old_name,
                ctx.member_qn,
                ctx.parser,
                new_name=ctx.new_name,
            )
        )
    elif non_exporting_wildcard:
        _append_preserved_bare_refs(found, seen_pos, stub, ctx)
    return found, rebinds_any, issues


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


def _expand_reexport_targets(
    parsed: list[_ParsedStub],
    ctx: _ReexportContext,
    sets: _ReexportSets,
) -> set[str]:
    reexporting_paths: set[str] = set()
    changed = True
    while changed:
        changed = False
        for stub in parsed:
            if stub.path in reexporting_paths:
                continue
            _found, rebinds_any, _issues = _reexport_sites_in_stub(stub, ctx, sets)
            if not rebinds_any:
                continue
            reexporting_paths.add(stub.path)
            stub_qn = _stub_module_qn(ctx.project, stub.path)
            stub_targets = _target_module_qns(ctx.project, stub_qn, stub.path)
            before = (
                len(sets.targets),
                len(sets.wildcard_targets),
                len(sets.unknown_wildcard_targets),
            )
            sets.targets.update(stub_targets)
            status, has_all = _module_wildcard_status(
                ctx.repo_root, stub.path, ctx.old_name, ctx.parser
            )
            _record_wildcard_status(sets, stub_targets, status, has_all)
            after = (
                len(sets.targets),
                len(sets.wildcard_targets),
                len(sets.unknown_wildcard_targets),
            )
            if after != before:
                changed = True
    return reexporting_paths


def stub_reexport_sites(
    repo_root: Path,
    project: str,
    target_module_qn: str,
    module_path: str,
    member_qn: str,
    old_name: str,
    parser: Parser,
    *,
    new_name: str | None = None,
) -> StubReexportScan:
    """Find `from ... import old_name` and star re-export sites in skipped stubs."""
    natural = qn_markers.strip_dup_marker(member_qn)
    if natural != f"{target_module_qn}{cs.SEPARATOR_DOT}{old_name}":
        return StubReexportScan([], set(), [])
    ctx = _ReexportContext(repo_root, project, member_qn, old_name, parser, new_name)
    initial_targets = _target_module_qns(project, target_module_qn, module_path)
    sets = _ReexportSets(initial_targets, set(), set(), set())
    status, has_all = _module_wildcard_status(repo_root, module_path, old_name, parser)
    _record_wildcard_status(sets, initial_targets, status, has_all)
    parsed = [
        stub
        for rel_posix in _iter_skipped_stubs(repo_root)
        if (stub := _parse_stub(repo_root, rel_posix, parser)) is not None
    ]
    reexporting_paths = _expand_reexport_targets(parsed, ctx, sets)
    sites: list[StubSite] = []
    issues: list[str] = []
    seen_keys: set[tuple[str, int, int]] = set()
    for stub in parsed:
        found, _rebinds, stub_issues = _reexport_sites_in_stub(stub, ctx, sets)
        issues.extend(stub_issues)
        for item in found:
            key = (item.path, item.line, item.col)
            if key not in seen_keys:
                seen_keys.add(key)
                sites.append(item)
    return StubReexportScan(sites, reexporting_paths, issues)
