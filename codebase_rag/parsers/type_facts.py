"""Return and parameter types as graph facts (issue #1527).

`parameters`-shaped facts existed only as inference caches; "what does this
return / what can I pass" was a source read. Each function or method node
now carries the annotation text as written (`return_type`, `param_types`),
read from the tree-sitter node already in hand, and a deferred pass turns the
names inside those annotations into `RETURNS` / `ACCEPTS` edges when they
resolve to a type defined in the project.

Contract for the two properties:

- `return_type` is absent when the definition carries no return annotation
  (a Python `def f():`, a JS function), so "unknown" and "annotated as None"
  stay distinguishable.
- `param_types` is parallel to the declared parameters in source order, one
  entry per parameter, `""` for an unannotated one. It is absent, not empty,
  for languages this module does not read, so a consumer can tell "no
  parameters" from "kinds unknown" (the `positional_params` rule).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Container, Iterable, Mapping
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from ..services import IngestorProtocol
from ..types_defs import (
    AnnotationSpan,
    FunctionRegistryTrieProtocol,
    NodeType,
    PendingTypeFact,
    PropertyDict,
    SiteSpan,
)
from . import param_slots as ps
from .cpp import utils as cpp_utils
from .csharp import arity as csharp_arity
from .csharp import utils as csharp_utils
from .dart.utils import dart_return_type_node
from .utils import safe_decode_with_fallback

# Identifiers, dotted paths and Rust `::` paths inside an annotation. Generic
# brackets, pointers, arrays and unions fall away; every candidate is then
# checked against the registry, so builtins simply resolve to nothing. The
# identifier start is any word character but a digit, so a Unicode class
# name (`class Δ`) is a candidate exactly as an ASCII one is.
_TYPE_NAME_RE = re.compile(r"[^\W\d]\w*(?:(?:\.|::)[^\W\d]\w*)*")
# C# permits whitespace around `::` and `.` (e.g. `global :: Shop . Store`).
_CSHARP_TYPE_NAME_RE = re.compile(r"[^\W\d]\w*(?:\s*(?:\.|::)\s*[^\W\d]\w*)*")

# A Rust path from the crate root. The registry keys modules by their file
# path under the project (`proj.src.model.Item`), never by `crate`, so the
# marker is dropped and the rest resolves by scope and unique suffix.
_RUST_CRATE_ROOT = "crate" + cs.SEPARATOR_DOT
# A C# path anchored at the global namespace (`global::Store`,
# `global::Shop.Store`): bypasses enclosing scopes, `using` aliases and suffix
# fallback, matching only exact declared global-namespace forms.
_CSHARP_GLOBAL_ROOT = "global" + cs.SEPARATOR_DOUBLE_COLON

TYPE_NODE_TYPES = frozenset(
    {
        cs.NodeLabel.CLASS.value,
        cs.NodeLabel.INTERFACE.value,
        cs.NodeLabel.ENUM.value,
        cs.NodeLabel.TYPE.value,
        cs.NodeLabel.UNION.value,
    }
)


class TypeFacts(NamedTuple):
    return_type: str | None
    param_types: list[str] | None
    return_span: AnnotationSpan | None = None
    param_spans: list[AnnotationSpan | None] | None = None


NO_TYPE_FACTS = TypeFacts(None, None)


def _text(node: Node | None) -> str:
    return safe_decode_with_fallback(node).strip() if node is not None else ""


_DECLARED_NAME_NODE_TYPES = frozenset(
    {
        "property_identifier",
        "field_identifier",
        "shorthand_property_identifier",
        "lifetime",
        "string_fragment",
    }
)
_DECLARED_NAME_FIELDS: dict[str, tuple[str, ...]] = {
    "required_parameter": ("pattern", "name"),
    "optional_parameter": ("pattern", "name"),
    "rest_parameter": ("pattern", "name"),
    "index_signature": ("name",),
    "parameter_declaration": ("name",),
    "parameter": ("pattern",),
    "type_binding": ("name",),
    "tuple_element": ("name",),
    "type_parameter": ("name",),
    "mapped_type_clause": ("name",),
}
_SCOPED_TYPE_PARAM_PARENTS = frozenset(
    {
        "function_type",
        "constructor_type",
        "construct_signature",
        "call_signature",
        "method_signature",
    }
)
_QUALIFIED_PARENT_TYPES = frozenset(
    {
        "nested_type_identifier",
        "scoped_type_identifier",
        "qualified_type",
        "qualified_name",
        "alias_qualified_name",
        "attribute",
        "type_query",
    }
)


_PY_QUOTED_IDENT_RE = re.compile(r"[^\W\d]\w*")


def _blank_byte_range(buf: bytearray, start: int, end: int) -> None:
    for i in range(max(0, start), min(len(buf), end)):
        if buf[i] != 0x0A:
            buf[i] = 0x20


def _blank_bytes(buf: bytearray, base: int, target: Node | None) -> None:
    if target is None:
        return
    _blank_byte_range(buf, target.start_byte - base, target.end_byte - base)


def _has_adjacent_dot(text: str, start: int, end: int) -> bool:
    left = start - 1
    while left >= 0 and text[left].isspace():
        left -= 1
    if left >= 0 and text[left] == cs.SEPARATOR_DOT:
        return True
    right = end
    while right < len(text) and text[right].isspace():
        right += 1
    return right < len(text) and text[right] == cs.SEPARATOR_DOT


def _blank_shadowed_quoted_names(
    cur: Node, shadowed: frozenset[str], buf: bytearray, base: int
) -> None:
    for child in cur.named_children:
        if child.type != "string_content" or child.text is None:
            continue
        try:
            text = child.text.decode(cs.ENCODING_UTF8)
        except UnicodeDecodeError:
            continue
        child_start = child.start_byte - base
        for match in _PY_QUOTED_IDENT_RE.finditer(text):
            if match.group(0) not in shadowed or _has_adjacent_dot(
                text, match.start(), match.end()
            ):
                continue
            rel_start = len(text[: match.start()].encode(cs.ENCODING_UTF8))
            rel_end = rel_start + len(match.group(0).encode(cs.ENCODING_UTF8))
            _blank_byte_range(buf, child_start + rel_start, child_start + rel_end)


def _extract_py_type_param_name(param: Node) -> str:
    cur: Node | None = param
    while cur is not None:
        if cur.type == cs.TS_IDENTIFIER:
            return _text(cur)
        if cur.type in ("type", "list_splat_pattern", "dictionary_splat_pattern"):
            cur = cur.named_children[0] if cur.named_children else None
        elif cur.type in ("constrained_type", "default_type"):
            cur = cur.named_children[0] if cur.named_children else None
        else:
            return ""
    return ""


def _type_param_entry_names(param: Node) -> list[str]:
    if param.type == "type_parameter":
        target = param.child_by_field_name(cs.FIELD_NAME) or next(
            (c for c in param.named_children if c.type == "type_identifier"),
            None,
        )
        return [text] if (text := _text(target)) else []
    if param.type == "type_parameter_declaration":
        return [
            text
            for nm in param.children_by_field_name(cs.FIELD_NAME)
            if (text := _text(nm))
        ]
    if param.type == "type":
        return [text] if (text := _extract_py_type_param_name(param)) else []
    return []


def _type_param_names_from_list(tp: Node | None) -> set[str]:
    if tp is None:
        return set()
    return {
        name for param in tp.named_children for name in _type_param_entry_names(param)
    }


_TYPE_PARAMETER_LISTS = ("type_parameter_list", "type_parameters")


def _enclosing_type_params(node: Node) -> frozenset[str]:
    names: set[str] = set()
    cur = node.parent
    while cur is not None:
        tp = cur.child_by_field_name("type_parameters")
        if tp is None:
            # C# lists them outside any field, and so does a Dart function.
            tp = next(
                (c for c in cur.named_children if c.type in _TYPE_PARAMETER_LISTS),
                None,
            )
        names.update(_type_param_names_from_list(tp))
        cur = cur.parent
    return frozenset(names)


def _collect_infer_names(node: Node | None) -> set[str]:
    if node is None:
        return set()
    names: set[str] = set()
    stack = [node]
    while stack:
        cur = stack.pop()
        if cur.type == "conditional_type":
            continue
        if cur.type == "infer_type":
            if cur.named_children:
                if name := _text(cur.named_children[0]):
                    names.add(name)
                stack.extend(cur.named_children[1:])
            continue
        stack.extend(cur.named_children)
    return names


def _child_shadowed_names(
    cur: Node, child: Node, shadowed: frozenset[str]
) -> frozenset[str]:
    if cur.type in _SCOPED_TYPE_PARAM_PARENTS:
        extra = _type_param_names_from_list(cur.child_by_field_name("type_parameters"))
        if extra:
            return shadowed | extra
    elif cur.type == "index_signature":
        mapped = next(
            (c for c in cur.named_children if c.type == "mapped_type_clause"), None
        )
        if (
            mapped is not None
            and child != mapped
            and (name := _text(mapped.child_by_field_name(cs.FIELD_NAME)))
        ):
            return shadowed | {name}
    elif cur.type == "mapped_type_clause" and child == cur.child_by_field_name("alias"):
        if name := _text(cur.child_by_field_name(cs.FIELD_NAME)):
            return shadowed | {name}
    elif cur.type == "conditional_type" and child == cur.child_by_field_name(
        "consequence"
    ):
        extra = _collect_infer_names(cur.child_by_field_name("right"))
        if extra:
            return shadowed | extra
    return shadowed


def _is_shadowed_type_ref(cur: Node, shadowed: frozenset[str]) -> bool:
    if not shadowed or cur.type not in ("type_identifier", cs.TS_IDENTIFIER):
        return False
    parent = cur.parent
    if parent is not None and parent.type in _QUALIFIED_PARENT_TYPES:
        return False
    return _text(cur) in shadowed


def _blank_declared_fields(cur: Node, buf: bytearray, base: int) -> set[int]:
    skip_ids: set[int] = set()
    for field in _DECLARED_NAME_FIELDS.get(cur.type, ()):
        for target in cur.children_by_field_name(field):
            _blank_bytes(buf, base, target)
            skip_ids.add(target.id)
    return skip_ids


def _mask_annotation_step(
    cur: Node,
    shadowed: frozenset[str],
    buf: bytearray,
    base: int,
    stack: list[tuple[Node, frozenset[str]]],
) -> None:
    if cur.type in _DECLARED_NAME_NODE_TYPES or _is_shadowed_type_ref(cur, shadowed):
        _blank_bytes(buf, base, cur)
        return
    if cur.type == "infer_type":
        if cur.named_children:
            _blank_bytes(buf, base, cur.named_children[0])
            stack.extend((c, shadowed) for c in cur.named_children[1:])
        return
    if cur.type == "string" and shadowed:
        _blank_shadowed_quoted_names(cur, shadowed, buf, base)
    skip_ids = _blank_declared_fields(cur, buf, base)
    for child in cur.named_children:
        if child.id not in skip_ids:
            stack.append((child, _child_shadowed_names(cur, child, shadowed)))


def _mask_annotation_ast(node: Node) -> str:
    """Decode `node` with non-type declared names blanked in place (byte-exact)."""
    raw_bytes = node.text
    if raw_bytes is None:
        return safe_decode_with_fallback(node)
    buf = bytearray(raw_bytes)
    base = node.start_byte
    stack: list[tuple[Node, frozenset[str]]] = [(node, _enclosing_type_params(node))]
    while stack:
        cur, shadowed = stack.pop()
        _mask_annotation_step(cur, shadowed, buf, base, stack)
    return buf.decode(cs.ENCODING_UTF8, errors="replace")


def _node_span(node: Node | None) -> AnnotationSpan | None:
    if node is None or not safe_decode_with_fallback(node).strip():
        return None
    raw = _mask_annotation_ast(node)
    return (raw, node.start_point[0], node.start_point[1])


def _span_of_slice(
    raw_text: str, start_row: int, start_col: int, begin: int, end: int
) -> SiteSpan:
    """1-based line, 0-based UTF-8 byte column span for `raw_text[begin:end]`."""
    prefix = raw_text[:begin]
    nl_before = prefix.count(cs.LINE_FEED)
    line = start_row + 1 + nl_before
    col = (
        len(prefix.rsplit(cs.LINE_FEED, 1)[1].encode(cs.ENCODING_UTF8))
        if nl_before
        else start_col + len(prefix.encode(cs.ENCODING_UTF8))
    )
    matched = raw_text[begin:end]
    nl_inside = matched.count(cs.LINE_FEED)
    end_line = line + nl_inside
    end_col = (
        len(matched.rsplit(cs.LINE_FEED, 1)[1].encode(cs.ENCODING_UTF8))
        if nl_inside
        else col + len(matched.encode(cs.ENCODING_UTF8))
    )
    return (line, col, end_line, end_col)


def _site_props(site: SiteSpan) -> PropertyDict:
    return {
        cs.KEY_LINE: site[0],
        cs.KEY_COL: site[1],
        cs.KEY_END_LINE: site[2],
        cs.KEY_END_COL: site[3],
    }


def _annotation_text(node: Node | None) -> str:
    # A JS/TS `type_annotation` is `: T`; the type is what follows the colon.
    text = _text(node)
    if node is not None and node.type == cs.TS_TYPE_ANNOTATION:
        text = text.lstrip(cs.CHAR_COLON).strip()
    return text


def _field_type(node: Node) -> str:
    return _text(node.child_by_field_name(cs.FIELD_TYPE))


def _type_facts_from_slots(
    ret_node: Node | None,
    slots: list[ps.ParamSlot] | None,
    *,
    ret_text: Callable[[Node | None], str] = _text,
    param_text: Callable[[ps.ParamSlot], str] | None = None,
) -> TypeFacts:
    ret = ret_text(ret_node) or None
    ret_span = _node_span(ret_node) if ret else None
    if slots is None:
        return TypeFacts(ret, None, ret_span, None)
    types = [
        param_text(slot) if param_text is not None else _text(slot.type_node)
        for slot in slots
    ]
    spans = [_node_span(slot.type_node) for slot in slots]
    return TypeFacts(ret, types, ret_span, spans)


def _extract_python_type_facts(node: Node) -> TypeFacts:
    return _type_facts_from_slots(
        node.child_by_field_name(cs.FIELD_RETURN_TYPE),
        ps.python_param_slots(node),
    )


def _js_ts_param_type_text(slot: ps.ParamSlot) -> str:
    return _annotation_text(slot.type_node)


def _extract_js_ts_type_facts(node: Node) -> TypeFacts:
    return _type_facts_from_slots(
        node.child_by_field_name(cs.FIELD_RETURN_TYPE),
        ps.js_ts_param_slots(node, include_single_param=False, include_comments=True),
        ret_text=_annotation_text,
        param_text=_js_ts_param_type_text,
    )


def _go_param_type_text(slot: ps.ParamSlot) -> str:
    text = _text(slot.type_node)
    return f"{cs.LANG_ELLIPSIS}{text}" if slot.is_variadic else text


def _extract_go_type_facts(node: Node) -> TypeFacts:
    raw = ps.go_param_slots(node)
    slots = [s for s in raw if not s.is_unreadable] if raw is not None else None
    return _type_facts_from_slots(
        node.child_by_field_name(cs.FIELD_RESULT),
        slots,
        param_text=_go_param_type_text,
    )


def _java_param_type_text(slot: ps.ParamSlot) -> str:
    text = _text(slot.type_node)
    return f"{text}{cs.LANG_ELLIPSIS}" if slot.is_variadic else text


def _extract_java_type_facts(node: Node) -> TypeFacts:
    raw = ps.java_param_slots(node)
    slots = (
        [s for s in raw if not s.is_receiver and not s.is_unreadable]
        if raw is not None
        else None
    )
    return _type_facts_from_slots(
        node.child_by_field_name(cs.FIELD_TYPE),
        slots,
        param_text=_java_param_type_text,
    )


def _extract_rust_type_facts(node: Node) -> TypeFacts:
    raw = ps.rust_param_slots(node)
    slots = (
        [
            s
            for s in raw
            if s.raw_node.type in (cs.TS_RS_PARAMETER, cs.TS_RS_SELF_PARAMETER)
        ]
        if raw is not None
        else None
    )
    return _type_facts_from_slots(
        node.child_by_field_name(cs.FIELD_RETURN_TYPE),
        slots,
    )


def _csharp_param_type_text(slot: ps.ParamSlot) -> str:
    text = _text(slot.type_node)
    return f"{cs.CSHARP_PARAMS_PREFIX}{text}" if slot.is_variadic else text


def _extract_csharp_type_facts(node: Node) -> TypeFacts:
    returns = node.child_by_field_name(cs.TS_CSHARP_FIELD_RETURNS)
    if returns is None:
        returns = node.child_by_field_name(cs.FIELD_TYPE)
    raw = ps.csharp_param_slots(node)
    slots = [s for s in raw if not s.is_unreadable] if raw is not None else None
    return _type_facts_from_slots(
        returns,
        slots,
        param_text=_csharp_param_type_text,
    )


def _extract_c_cpp_type_facts(node: Node) -> TypeFacts:
    # Best effort: the declared type specifier, without declarator-level
    # pointers or references; parameters are left to the C++ frontend.
    ret_node = node.child_by_field_name(cs.FIELD_TYPE)
    ret = _text(ret_node) or None
    return TypeFacts(ret, None, _node_span(ret_node) if ret else None, None)


def _extract_c_type_facts(node: Node) -> TypeFacts:
    # A macro-split definition's `type` field holds its NAME; the return type
    # stayed on the declaration recovery closed before it (issue #2528).
    split = cpp_utils.c_macro_split_declaration(node)
    return _extract_c_cpp_type_facts(node if split is None else split)


def _extract_dart_type_facts(node: Node) -> TypeFacts:
    # A Dart constructor produces its owning class, including a factory
    # whose implementation returns a subtype.
    returned = dart_return_type_node(node)
    return TypeFacts(_text(returned) or None, None, _node_span(returned), None)


_EXTRACTORS = {
    cs.SupportedLanguage.DART: _extract_dart_type_facts,
    cs.SupportedLanguage.PYTHON: _extract_python_type_facts,
    cs.SupportedLanguage.JS: _extract_js_ts_type_facts,
    cs.SupportedLanguage.TS: _extract_js_ts_type_facts,
    cs.SupportedLanguage.TSX: _extract_js_ts_type_facts,
    cs.SupportedLanguage.GO: _extract_go_type_facts,
    cs.SupportedLanguage.JAVA: _extract_java_type_facts,
    cs.SupportedLanguage.RUST: _extract_rust_type_facts,
    cs.SupportedLanguage.CSHARP: _extract_csharp_type_facts,
    cs.SupportedLanguage.C: _extract_c_type_facts,
    cs.SupportedLanguage.CPP: _extract_c_cpp_type_facts,
}


def extract_type_facts(node: Node, language: cs.SupportedLanguage | None) -> TypeFacts:
    """The annotation text on a function or method definition node."""
    extractor = _EXTRACTORS.get(language) if language is not None else None
    if extractor is None:
        return NO_TYPE_FACTS
    try:
        return extractor(node)
    except (AttributeError, ValueError):
        return NO_TYPE_FACTS


def recover_type_facts_at_line(
    root_node: Node,
    language: cs.SupportedLanguage,
    fact: PendingTypeFact,
) -> TypeFacts | None:
    """Recover AST annotation spans for a requeued unchanged definition."""
    if language not in _EXTRACTORS or fact.start_line is None:
        return None
    target_row = fact.start_line - 1
    matches: list[TypeFacts] = []
    stack = [root_node]
    while stack:
        cur = stack.pop()
        if cur.end_point[0] < target_row or cur.start_point[0] > target_row:
            continue
        if cur.start_point[0] == target_row and (
            fact.start_col is None or cur.start_point[1] == fact.start_col
        ):
            facts = extract_type_facts(cur, language)
            if (
                facts.return_type == fact.return_type
                and facts.param_types == fact.param_types
            ):
                matches.append(facts)
        stack.extend(reversed(cur.named_children))
    return matches[0] if len(matches) == 1 else None


def type_facts_props(facts: TypeFacts) -> dict[str, str | list[str]]:
    props: dict[str, str | list[str]] = {}
    if facts.return_type is not None:
        props[cs.KEY_RETURN_TYPE] = facts.return_type
    if facts.param_types is not None:
        props[cs.KEY_PARAM_TYPES] = facts.param_types
    return props


def type_reference_names(annotation: str) -> list[str]:
    """Distinct dotted names an annotation mentions, in order of appearance.

    `Optional[list[pkg.Item]]` yields `Optional`, `list`, `pkg.Item`; Rust
    `crate::model::Item` yields `crate.model.Item`. Resolution decides which
    of them name a project type.
    """
    seen: dict[str, None] = {}
    for match in _TYPE_NAME_RE.finditer(annotation):
        seen.setdefault(
            match.group(0).replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT), None
        )
    return list(seen)


def _normalize_type_ref_name(raw: str, *, is_csharp: bool) -> str:
    if is_csharp:
        compact = "".join(raw.split())
        if compact.startswith(_CSHARP_GLOBAL_ROOT):
            rest = compact[len(_CSHARP_GLOBAL_ROOT) :].replace(
                cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT
            )
            return f"{_CSHARP_GLOBAL_ROOT}{rest}"
        return compact.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT)
    return raw.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT)


def csharp_type_reference_names(annotation: str) -> list[tuple[str, int]]:
    """`type_reference_names` for C#, each name with its written arity.

    `Dictionary<string, PB<int>>` yields `Dictionary` 2, `string` 0, `PB` 1
    and `int` 0: `PB` and `PB<T>` are two types (issue #2579).
    """
    seen: dict[tuple[str, int], None] = {}
    for match in _CSHARP_TYPE_NAME_RE.finditer(annotation):
        name = _normalize_type_ref_name(match.group(0), is_csharp=True)
        arity = csharp_utils.type_argument_count(annotation[match.end() :])
        seen.setdefault((name, arity), None)
    return list(seen)


def queue_type_facts(
    sink: list[PendingTypeFact] | None,
    label: str,
    qualified_name: str,
    module_qn: str | None,
    facts: TypeFacts,
    path: str | None = None,
) -> None:
    """Hold a definition's annotations until every file's types are registered.

    A return type may name a class the pass has not reached yet, so the
    edges resolve after Pass 2 (the deferred-parent-link precedent).
    """
    if sink is None or module_qn is None:
        return
    if facts.return_type is None and not facts.param_types:
        return
    sink.append(
        PendingTypeFact(
            label,
            qualified_name,
            module_qn,
            facts.return_type,
            facts.param_types,
            path,
            return_span=facts.return_span,
            param_spans=(
                tuple(facts.param_spans) if facts.param_spans is not None else None
            ),
        )
    )


def _resolved_by(
    name: str,
    resolved_targets: frozenset[str],
    csharp_class_namespaced: Mapping[str, str] | None = None,
    csharp_arity: Mapping[str, int] | None = None,
    arity: int | None = None,
) -> list[str]:
    # The targets a name was already bound to through its file's imports at
    # the last parse; see PendingTypeFact.resolved_returns (issue #3007). A
    # bare `Match` is one binding in its file, so a target of that name is
    # it; a qualified `crate::later::Match` is bound only by a target it
    # spells the tail of, never by an edge to `matcher::Match`. A C#
    # `global::` path is bound only by a target whose exact global-namespace
    # form (and written generic arity, when known) equals what follows `global::`.
    if name.startswith(_CSHARP_GLOBAL_ROOT):
        if not csharp_class_namespaced:
            return []
        target_ns = name[len(_CSHARP_GLOBAL_ROOT) :]
        return [
            target
            for target in resolved_targets
            if csharp_class_namespaced.get(target) == target_ns
            and (
                arity is None
                or (csharp_arity.get(target, 0) if csharp_arity is not None else 0)
                == arity
            )
        ]
    tail = name.removeprefix(_RUST_CRATE_ROOT)
    return [
        target
        for target in resolved_targets
        if target == tail or target.endswith(f"{cs.SEPARATOR_DOT}{tail}")
    ]


class TypeReferenceResolver:
    """Resolve the names an annotation mentions to project type nodes."""

    def __init__(
        self,
        function_registry: FunctionRegistryTrieProtocol,
        import_mapping: Mapping[str, Mapping[str, str]],
        project_name: str,
        csharp_generic_arity: Mapping[str, int] | None = None,
        resolve_java_type: Callable[[str, str, str], str | None] | None = None,
    ) -> None:
        self._resolve_java_type = resolve_java_type
        self._registry = function_registry
        self._partial_groups: Mapping[str, list[str]] = {}
        self._imports = import_mapping
        self._prefix = f"{project_name}{cs.SEPARATOR_DOT}"
        # Only generic C# types are recorded: an absent qn declares none.
        self._csharp_arity = csharp_generic_arity or {}
        self._unparsed: Container[str] = frozenset()
        self._restore_imports: Callable[[str], None] | None = None
        self._recover_facts: Callable[[PendingTypeFact], TypeFacts | None] | None = None
        self._imports_tried: set[str] = set()
        self._csharp_namespaced_qns: Mapping[str, Iterable[str]] = {}
        self._csharp_class_namespaced: Mapping[str, str] = {}

    def _is_type(self, qn: str) -> bool:
        # An annotation is a type position: a TS `type`/`interface` sharing
        # its name with a function answers here, not the function that holds
        # the registry entry (issue #2520).
        node_type = self._registry.type_kind(qn)
        return node_type is not None and str(node_type) in TYPE_NODE_TYPES

    def join_partial_groups(self, partial_groups: Mapping[str, list[str]]) -> None:
        """Count the parts of each C# partial type as one candidate.

        Every file declaring a `partial` type registers its own node, so a
        name matching the parts read as two equally near candidates and the
        reference got no edge at all (issue #2469). `partial_groups` maps
        each part to its group, as parsing builds them.
        """
        self._partial_groups = partial_groups

    def join_csharp_namespaces(
        self,
        namespaced_qns: Mapping[str, Iterable[str]],
        class_namespaced: Mapping[str, str],
    ) -> None:
        """Authoritative C# declared-namespace maps for `global::` resolution."""
        self._csharp_namespaced_qns = namespaced_qns
        self._csharp_class_namespaced = class_namespaced

    def join_unparsed(
        self,
        unparsed: Container[str],
        restore_imports: Callable[[str], None] | None = None,
        recover_facts: Callable[[PendingTypeFact], TypeFacts | None] | None = None,
    ) -> None:
        """The definitions an incremental run restored from the graph rather
        than parsed: those of every file it left unchanged. `restore_imports`
        loads the imports of such a file, which that run did not parse, by
        its module qn. `recover_facts` extracts AST annotation spans on demand
        when a requeued definition first resolves a newly added type."""
        self._unparsed = unparsed
        self._restore_imports = restore_imports
        self._recover_facts = recover_facts

    def recover_type_facts(self, fact: PendingTypeFact) -> TypeFacts | None:
        if self._recover_facts is None:
            return None
        return self._recover_facts(fact)

    def _imports_loaded(self, module_qn: str) -> bool:
        """Whether `module_qn`'s imports were missing and are held now."""
        if (
            self._restore_imports is None
            or module_qn in self._imports
            or module_qn in self._imports_tried
        ):
            return False
        self._imports_tried.add(module_qn)
        self._restore_imports(module_qn)
        return module_qn in self._imports

    def is_unparsed(self, qn: str) -> bool:
        return qn in self._unparsed

    def has_imports(self, module_qn: str) -> bool:
        return module_qn in self._imports

    def imports_for(self, module_qn: str) -> Mapping[str, str]:
        return self._imports.get(module_qn, {})

    def ensure_imports(self, module_qn: str) -> Mapping[str, str]:
        self._imports_loaded(module_qn)
        return self._imports.get(module_qn, {})

    def defines_in_module(self, module_qn: str, name: str) -> bool:
        qn = f"{module_qn}{cs.SEPARATOR_DOT}{name}"
        return self._registry.get(qn) is not None or self._is_type(qn)

    def _every_part(self, types: Mapping[str, None]) -> list[str]:
        # A reference to a partial type names every part, not one chosen
        # part. Which part comes first changes when a sync adds or drops one,
        # and the edges an unchanged file already holds would keep naming the
        # old choice beside the new one, a graph no clean index produces
        # (review on #2829). Every part needs no such migration: a new part
        # gains its edges from the requeued facts, a dropped one loses them
        # with its node.
        found: dict[str, None] = {}
        for qn in types:
            for part in sorted(self._partial_groups.get(qn) or (qn,)):
                if part == qn or self._is_type(part):
                    found.setdefault(part, None)
        return list(found)

    def _scoped_candidates(self, name: str, module_qn: str) -> list[str]:
        head, _sep, rest = name.partition(cs.SEPARATOR_DOT)
        imports = self._imports.get(module_qn, {})
        # 1. Through the module's imports: `Item` -> pkg.models.Item, or
        #    `models.Item` when `models` is an imported module.
        candidates: list[str] = []
        if head in imports:
            bound = imports[head]
            candidates.append(f"{bound}{cs.SEPARATOR_DOT}{rest}" if rest else bound)
        # 2. Defined in the same module, or an enclosing module of it.
        scope = module_qn
        while scope.startswith(self._prefix):
            candidates.append(f"{scope}{cs.SEPARATOR_DOT}{name}")
            scope = scope.rsplit(cs.SEPARATOR_DOT, 1)[0]
        return candidates

    def _nearest_unique(self, matches: list[str], module_qn: str) -> str | None:
        # 3. A unique project type with that name, preferring the nearest
        #    package; two equally near candidates stay unresolved rather
        #    than guessed. The parts of a C# partial type are one candidate,
        #    as near as its nearest part; `_every_part` then names them all.
        module_parts = module_qn.split(cs.SEPARATOR_DOT)

        def shared(qn: str) -> int:
            n = 0
            for a, b in zip(module_parts, qn.split(cs.SEPARATOR_DOT), strict=False):
                if a != b:
                    break
                n += 1
            return n

        types: dict[str, list[str]] = {}
        for qn in matches:
            group = self._partial_groups.get(qn)
            types.setdefault(min(group) if group else qn, []).append(qn)
        nearness = {min(parts): max(map(shared, parts)) for parts in types.values()}
        if len(nearness) == 1:
            return next(iter(nearness))
        ranked = sorted(nearness, key=lambda qn: (-nearness[qn], len(qn), qn))
        if nearness[ranked[0]] > nearness[ranked[1]]:
            return ranked[0]
        return None

    def resolve(
        self,
        name: str,
        module_qn: str,
        arity: int | None = None,
        scope_qn: str | None = None,
    ) -> str | None:
        """The project type `name` names from `module_qn`, or None.

        `scope_qn` is the declaration a Java annotation stands in
        (`java_annotation_scope`): the types around it come first.

        `arity` is a C# reference's written type-argument count: `PB` and
        `PB<T>` are two types (issue #2579), so a declaration of that arity
        is looked for first. None of that arity is no reason to drop the name,
        so the search then runs as for any other language — except for a
        C# `global::` reference, which is exact at the written arity so an
        external `global::Store<T>` never hijacks a local non-generic `Store`.
        """
        if name.startswith(_CSHARP_GLOBAL_ROOT):
            return self._resolve_csharp_global(name[len(_CSHARP_GLOBAL_ROOT) :], arity)
        if (
            scope_qn is not None
            and self._resolve_java_type is not None
            and (visible := self._resolve_java_type(name, module_qn, scope_qn))
        ):
            return visible
        if arity is not None:
            found = self._resolve(name, module_qn, arity)
            if found is not None:
                return found
        return self._resolve(name, module_qn, None)

    def _fits(self, qn: str, arity: int | None) -> bool:
        if not self._is_type(qn):
            return False
        return arity is None or self._csharp_arity.get(qn, 0) == arity

    def _resolve_csharp_global(self, target: str, arity: int | None) -> str | None:
        matches = [
            qn
            for qn in self._csharp_namespaced_qns.get(target, ())
            if qn.startswith(self._prefix) and self._fits(qn, arity)
        ]
        if not matches:
            return None
        groups = {
            min(group) if (group := self._partial_groups.get(qn)) else qn
            for qn in matches
        }
        return next(iter(groups)) if len(groups) == 1 else None

    def _resolve(self, name: str, module_qn: str, arity: int | None) -> str | None:
        if name.startswith(_CSHARP_GLOBAL_ROOT):
            return self._resolve_csharp_global(name[len(_CSHARP_GLOBAL_ROOT) :], arity)
        # A crate-root path is absolute: it must not bind to a nearer module
        # that happens to share the tail, so the scoped walk is skipped and
        # only the unique-suffix match below decides.
        absolute = name.startswith(_RUST_CRATE_ROOT)
        if absolute:
            name = name[len(_RUST_CRATE_ROOT) :]
        for candidate in () if absolute else self._scoped_candidates(name, module_qn):
            for spelled in csharp_arity.spellings(candidate, arity):
                if self._fits(spelled, arity):
                    return spelled
        matches = [
            qn
            for spelled in csharp_arity.spellings(name, arity)
            for qn in self._registry.find_ending_with(spelled)
            if qn.startswith(self._prefix) and self._fits(qn, arity)
        ]
        if not matches:
            return None
        if absolute:
            return self._root_nearest_unique(matches)
        return self._nearest_unique(matches, module_qn)

    @staticmethod
    def _root_nearest_unique(matches: list[str]) -> str | None:
        # An absolute path names the type closest to the crate root: the
        # shortest matching qn wins, and two at the same depth stay
        # unresolved rather than guessed.
        ranked = sorted(matches, key=lambda qn: (qn.count(cs.SEPARATOR_DOT), qn))
        if len(ranked) > 1 and ranked[0].count(cs.SEPARATOR_DOT) == ranked[1].count(
            cs.SEPARATOR_DOT
        ):
            return None
        return ranked[0]

    def resolve_one_name(
        self,
        name: str,
        arity: int | None,
        module_qn: str,
        resolved_targets: frozenset[str] = frozenset(),
        requeued: bool = False,
        scope_qn: str | None = None,
    ) -> list[str]:
        found: dict[str, None] = {}
        if bound := _resolved_by(
            name,
            resolved_targets,
            self._csharp_class_namespaced,
            self._csharp_arity,
            arity,
        ):
            # The binding stands, but a partial type's parts come and go
            # with their files: `_every_part` names the ones there are now.
            found.update(
                dict.fromkeys(
                    qn
                    for qn in bound
                    if qn in self._partial_groups and self._is_type(qn)
                )
            )
            return self._every_part(found)
        qn = self.resolve(name, module_qn, arity, scope_qn)
        # A requeued annotation's file was not parsed, so its imports may
        # not be held, and without them the type reached is only the
        # nearest same-named guess: `from matcher.core import Match as
        # Bar` reached another file's `Bar` (#3007 review). They are
        # loaded once such a name reaches a type, and the name resolved
        # again as a fresh index resolves it.
        if qn is not None and requeued and self._imports_loaded(module_qn):
            qn = self.resolve(name, module_qn, arity, scope_qn)
        if qn is not None:
            found.setdefault(qn, None)
        return self._every_part(found)

    def _tag_aliases(self, matches: list[str]) -> dict[str, list[str]]:
        """The typedefs among `matches`, by the struct, enum or union tag they share
        a name with."""
        aliases: dict[str, list[str]] = {}
        for qn in matches:
            tag, marker, line = qn.rpartition(cs.DUP_QN_MARKER)
            if (
                marker
                and line.isdecimal()
                and self._registry.type_kind(qn) == NodeType.TYPE
                and self._registry.type_kind(tag)
                in (NodeType.CLASS, NodeType.ENUM, NodeType.UNION)
            ):
                aliases.setdefault(tag, []).append(qn)
        return aliases

    def c_pointer_alias(
        self, written: str, module_qn: str, path: str | None
    ) -> str | None:
        # A bare typedef and an explicit struct tag use separate C namespaces.
        # libclang gives the distinct alias a line suffix when they collide.
        if (
            not path
            or not path.endswith(cs.C_EXTENSIONS + cs.CPP_EXTENSIONS)
            or not written.isidentifier()
        ):
            return None
        matches = [
            qn
            for qn in self._registry.find_ending_with(written)
            if qn.startswith(self._prefix) and self._is_type(qn)
        ]
        aliases = self._tag_aliases(matches)
        if not aliases:
            return None
        for candidate in self._scoped_candidates(written, module_qn):
            if self._is_type(candidate):
                nearby = aliases.get(candidate, [])
                return nearby[0] if len(nearby) == 1 else None
        # Collapse only the tag/alias pair, preserving ties across headers.
        winner = self._nearest_unique(
            [qn for qn in matches if qn not in aliases], module_qn
        )
        return (
            winner
            if winner and winner.rpartition(cs.DUP_QN_MARKER)[0] in aliases
            else None
        )

    def resolve_annotation(
        self,
        annotation: str,
        module_qn: str,
        path: str | None = None,
        resolved_targets: frozenset[str] = frozenset(),
        requeued: bool = False,
        scope_qn: str | None = None,
    ) -> list[str]:
        if not resolved_targets and (
            alias := self.c_pointer_alias(annotation, module_qn, path)
        ):
            return [alias]
        # A C# annotation's type arguments decide which of two same-named
        # types it means; elsewhere the name alone is looked up, as ever.
        written: list[tuple[str, int | None]] = (
            list(csharp_type_reference_names(annotation))
            if path is not None and path.endswith(cs.EXT_CS)
            else [(name, None) for name in type_reference_names(annotation)]
        )
        found: dict[str, None] = {}
        for name, arity in written:
            for qn in self.resolve_one_name(
                name, arity, module_qn, resolved_targets, requeued, scope_qn
            ):
                found.setdefault(qn, None)
        return list(found)

    def label_for(self, qn: str) -> str:
        return str(self._registry.type_kind(qn))


def _target_spec(
    resolver: TypeReferenceResolver, target_qn: str
) -> tuple[str, str, str]:
    return (resolver.label_for(target_qn), cs.KEY_QUALIFIED_NAME, target_qn)


def java_annotation_scope(qn: str, module_qn: str, path: str | None) -> str | None:
    """The declaration around the Java member `qn`, whose types its annotation
    reads first: its class, or the method its local class stands in.

    None for another language, whose names are looked up by module.
    """
    if path is None or not path.endswith(cs.EXT_JAVA):
        return None
    # A parameter's name follows its method's signature: `C.m(int).p`.
    member = qn[len(module_qn) + 1 :].partition(cs.CHAR_PAREN_OPEN)[0]
    owner = member.rpartition(cs.SEPARATOR_DOT)[0]
    return f"{module_qn}{cs.SEPARATOR_DOT}{owner}" if owner else module_qn


type _TypeEdgeMemo = dict[
    tuple[str, str, str | None, frozenset[str], bool, bool, str | None], list[str]
]
type _NameMemo = dict[
    tuple[str, int | None, str, frozenset[str], bool, bool, str | None], list[str]
]


def _resolve_name_cached(
    resolver: TypeReferenceResolver,
    name_memo: _NameMemo,
    name: str,
    arity: int | None,
    module_qn: str,
    resolved_targets: frozenset[str],
    requeued: bool,
    scope_qn: str | None,
) -> list[str]:
    key = (
        name,
        arity,
        module_qn,
        resolved_targets,
        requeued,
        resolver.has_imports(module_qn),
        scope_qn,
    )
    targets = name_memo.get(key)
    if targets is None:
        targets = resolver.resolve_one_name(
            name, arity, module_qn, resolved_targets, requeued, scope_qn
        )
        name_memo[key] = targets
    return targets


_JS_TS_STRING_LITERAL_RE = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"")
_GO_STRING_LITERAL_RE = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|`[^`]*`")
_PY_SPECIAL_SUBSCRIPT_RE = re.compile(r"\b(Literal|Annotated)\s*\[")


def _blank_span(chars: list[str], start: int, end: int) -> None:
    for idx in range(start, end):
        if chars[idx] != "\n":
            chars[idx] = " "


def _advance_string(text: str, idx: int) -> int:
    quote = text[idx]
    idx += 1
    while idx < len(text):
        ch = text[idx]
        if ch == "\\":
            idx += 2
            continue
        if ch == quote:
            return idx + 1
        idx += 1
    return idx


def _find_matching_bracket(text: str, open_idx: int) -> int:
    depth = 1
    idx = open_idx + 1
    while idx < len(text):
        ch = text[idx]
        if ch in ("'", '"'):
            idx = _advance_string(text, idx)
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return idx
        idx += 1
    return len(text)


def _first_top_level_comma(text: str, start: int, end: int) -> int | None:
    depth = 0
    idx = start
    while idx < end:
        ch = text[idx]
        if ch in ("'", '"'):
            idx = _advance_string(text, idx)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}" and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            return idx
        idx += 1
    return None


_JS_TS_SUFFIXES = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts")


def _blank_regex_matches(pattern: re.Pattern[str], raw_text: str) -> str:
    return pattern.sub(
        lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)),
        raw_text,
    )


_PY_SUBSCRIPT_HEAD_RE = re.compile(r"\b([A-Za-z_]\w*(?:\s*\.\s*[A-Za-z_]\w*)*)\s*\[")
_PY_TYPING_MODULES = frozenset({"typing", "typing_extensions"})
_PY_LITERAL_TARGETS = frozenset({"typing.Literal", "typing_extensions.Literal"})
_PY_ANNOTATED_TARGETS = frozenset({"typing.Annotated", "typing_extensions.Annotated"})


def _record_python_special_import(
    local: str,
    target: str,
    imports: Mapping[str, str],
    literal: set[str],
    annotated: set[str],
) -> None:
    if local.startswith("*"):
        if target in _PY_TYPING_MODULES:
            if "Literal" not in imports:
                literal.add("Literal")
            if "Annotated" not in imports:
                annotated.add("Annotated")
        return
    if target in _PY_LITERAL_TARGETS:
        literal.add(local)
    elif target in _PY_ANNOTATED_TARGETS:
        annotated.add(local)
    elif target in _PY_TYPING_MODULES:
        literal.add(f"{local}.Literal")
        annotated.add(f"{local}.Annotated")


def _python_special_subscript_heads(
    resolver: TypeReferenceResolver,
    module_qn: str,
    imports: Mapping[str, str] | None,
) -> tuple[frozenset[str], frozenset[str]]:
    literal: set[str] = set()
    annotated: set[str] = set()
    if imports:
        for local, target in imports.items():
            _record_python_special_import(local, target, imports, literal, annotated)
    literal = {
        h
        for h in literal
        if not resolver.defines_in_module(module_qn, h.split(cs.SEPARATOR_DOT, 1)[0])
    }
    annotated = {
        h
        for h in annotated
        if not resolver.defines_in_module(module_qn, h.split(cs.SEPARATOR_DOT, 1)[0])
    }
    return frozenset(literal), frozenset(annotated)


def _mask_python_special_subscripts(
    raw_text: str,
    literal_heads: frozenset[str],
    annotated_heads: frozenset[str],
) -> str:
    chars = list(raw_text)
    for match in _PY_SUBSCRIPT_HEAD_RE.finditer(raw_text):
        if chars[match.start()] == " " or chars[match.end() - 1] == " ":
            continue
        head = re.sub(r"\s+", "", match.group(1))
        if head not in literal_heads and head not in annotated_heads:
            continue
        open_idx = match.end() - 1
        close_idx = _find_matching_bracket(raw_text, open_idx)
        if head in literal_heads:
            _blank_span(chars, open_idx + 1, close_idx)
        elif (
            comma := _first_top_level_comma(raw_text, open_idx + 1, close_idx)
        ) is not None:
            _blank_span(chars, comma, close_idx)
    return "".join(chars)


def _mask_non_type_spans(
    raw_text: str,
    path: str | None,
    resolver: TypeReferenceResolver,
    module_qn: str,
    imports: Mapping[str, str] | None = None,
) -> str:
    """Blank literal values and annotation metadata while preserving offsets."""
    if path is not None:
        if path.endswith(_JS_TS_SUFFIXES):
            return _blank_regex_matches(_JS_TS_STRING_LITERAL_RE, raw_text)
        if path.endswith(cs.EXT_GO):
            return _blank_regex_matches(_GO_STRING_LITERAL_RE, raw_text)
        if not path.endswith((cs.EXT_PY, cs.EXT_PYI)):
            return raw_text
    literal_heads, annotated_heads = _python_special_subscript_heads(
        resolver, module_qn, imports
    )
    if not literal_heads and not annotated_heads:
        return raw_text
    return _mask_python_special_subscripts(raw_text, literal_heads, annotated_heads)


def _resolve_span_sites(
    resolver: TypeReferenceResolver,
    name_memo: _NameMemo,
    span: AnnotationSpan,
    module_qn: str,
    path: str | None,
    resolved_targets: frozenset[str],
    requeued: bool,
    scope_qn: str | None,
) -> list[tuple[str, SiteSpan]]:
    raw_text, start_row, start_col = span
    if not resolved_targets and (
        alias := resolver.c_pointer_alias(raw_text, module_qn, path)
    ):
        return [
            (alias, _span_of_slice(raw_text, start_row, start_col, 0, len(raw_text)))
        ]
    is_csharp = path is not None and path.endswith(cs.EXT_CS)
    imports = (
        resolver.ensure_imports(module_qn)
        if requeued
        else resolver.imports_for(module_qn)
    )
    searchable = _mask_non_type_spans(raw_text, path, resolver, module_qn, imports)
    found: list[tuple[str, SiteSpan]] = []
    pattern = _CSHARP_TYPE_NAME_RE if is_csharp else _TYPE_NAME_RE
    for match in pattern.finditer(searchable):
        name = _normalize_type_ref_name(match.group(0), is_csharp=is_csharp)
        arity = (
            csharp_utils.type_argument_count(raw_text[match.end() :])
            if is_csharp
            else None
        )
        targets = _resolve_name_cached(
            resolver,
            name_memo,
            name,
            arity,
            module_qn,
            resolved_targets,
            requeued,
            scope_qn,
        )
        if not targets:
            continue
        site = _span_of_slice(
            raw_text, start_row, start_col, match.start(), match.end()
        )
        for target_qn in targets:
            found.append((target_qn, site))
    return found


def _resolve_annotation_cached(
    resolver: TypeReferenceResolver,
    memo: _TypeEdgeMemo,
    annotation: str,
    module_qn: str,
    path: str | None,
    resolved_targets: frozenset[str],
    requeued: bool,
    scope_qn: str | None,
) -> list[str]:
    key = (
        annotation,
        module_qn,
        path,
        resolved_targets,
        requeued,
        resolver.has_imports(module_qn),
        scope_qn,
    )
    targets = memo.get(key)
    if targets is None:
        targets = resolver.resolve_annotation(
            annotation, module_qn, path, resolved_targets, requeued, scope_qn
        )
        # Store under the pre-call lookup key, not the post-call `has_imports`
        # state: resolving a compound annotation like `Alias | Trigger` while
        # imports are unloaded can miss `Alias` and then load imports while
        # resolving `Trigger` without revisiting `Alias`. Caching that partial
        # result under `has_imports=True` would hide `Alias` from later facts.
        memo[key] = targets
    return targets


class _EmitContext(NamedTuple):
    resolver: TypeReferenceResolver
    ingestor: IngestorProtocol
    memo: _TypeEdgeMemo
    name_memo: _NameMemo


def _fact_scope(fact: PendingTypeFact) -> str | None:
    return java_annotation_scope(fact.qualified_name, fact.module_qn, fact.path)


def _recover_once(
    resolver: TypeReferenceResolver,
    fact: PendingTypeFact,
    cache: list[TypeFacts | None],
) -> TypeFacts | None:
    if not cache:
        cache.append(resolver.recover_type_facts(fact))
    return cache[0]


def _emit_located_edges(
    ctx: _EmitContext,
    fact: PendingTypeFact,
    rel_type: cs.RelationshipType,
    spans: Iterable[AnnotationSpan | None],
    resolved_targets: frozenset[str],
) -> int:
    requeued = ctx.resolver.is_unparsed(fact.qualified_name)
    scope_qn = _fact_scope(fact)
    located: list[tuple[str, SiteSpan]] = []
    seen_located: set[tuple[str, SiteSpan]] = set()
    for span in spans:
        if span is None:
            continue
        for target_qn, site in _resolve_span_sites(
            ctx.resolver,
            ctx.name_memo,
            span,
            fact.module_qn,
            fact.path,
            resolved_targets,
            requeued,
            scope_qn,
        ):
            if requeued and target_qn in resolved_targets:
                continue
            entry = (target_qn, site)
            if entry not in seen_located:
                seen_located.add(entry)
                located.append(entry)
    source = (fact.label, cs.KEY_QUALIFIED_NAME, fact.qualified_name)
    for target_qn, site in located:
        ctx.ingestor.ensure_relationship_batch(
            source,
            rel_type,
            _target_spec(ctx.resolver, target_qn),
            _site_props(site),
        )
    return len(located)


def _emit_returns(
    fact: PendingTypeFact,
    ctx: _EmitContext,
    recovered: list[TypeFacts | None],
) -> int:
    if fact.return_type is None:
        return 0
    if fact.return_span is not None:
        return _emit_located_edges(
            ctx,
            fact,
            cs.RelationshipType.RETURNS,
            (fact.return_span,),
            fact.resolved_returns,
        )
    requeued = ctx.resolver.is_unparsed(fact.qualified_name)
    targets = [
        target_qn
        for target_qn in _resolve_annotation_cached(
            ctx.resolver,
            ctx.memo,
            fact.return_type,
            fact.module_qn,
            fact.path,
            fact.resolved_returns,
            requeued,
            _fact_scope(fact),
        )
        if not (requeued and target_qn in fact.resolved_returns)
    ]
    if not targets:
        return 0
    if (facts := _recover_once(ctx.resolver, fact, recovered)) is not None and (
        facts.return_span is not None
    ):
        return _emit_located_edges(
            ctx,
            fact,
            cs.RelationshipType.RETURNS,
            (facts.return_span,),
            fact.resolved_returns,
        )
    source = (fact.label, cs.KEY_QUALIFIED_NAME, fact.qualified_name)
    for target_qn in targets:
        ctx.ingestor.ensure_relationship_batch(
            source,
            cs.RelationshipType.RETURNS,
            _target_spec(ctx.resolver, target_qn),
        )
    return len(targets)


def _emit_accepts(
    fact: PendingTypeFact,
    ctx: _EmitContext,
    recovered: list[TypeFacts | None],
) -> int:
    if fact.param_spans is not None:
        return _emit_located_edges(
            ctx,
            fact,
            cs.RelationshipType.ACCEPTS,
            fact.param_spans,
            fact.resolved_accepts,
        )
    requeued = ctx.resolver.is_unparsed(fact.qualified_name)
    scope_qn = _fact_scope(fact)
    accepted: dict[str, None] = {}
    for annotation in fact.param_types or ():
        if not annotation:
            continue
        for target_qn in _resolve_annotation_cached(
            ctx.resolver,
            ctx.memo,
            annotation,
            fact.module_qn,
            fact.path,
            fact.resolved_accepts,
            requeued,
            scope_qn,
        ):
            if requeued and target_qn in fact.resolved_accepts:
                continue
            accepted.setdefault(target_qn, None)
    if not accepted:
        return 0
    if (facts := _recover_once(ctx.resolver, fact, recovered)) is not None and (
        facts.param_spans is not None
    ):
        return _emit_located_edges(
            ctx,
            fact,
            cs.RelationshipType.ACCEPTS,
            facts.param_spans,
            fact.resolved_accepts,
        )
    source = (fact.label, cs.KEY_QUALIFIED_NAME, fact.qualified_name)
    for target_qn in accepted:
        ctx.ingestor.ensure_relationship_batch(
            source,
            cs.RelationshipType.ACCEPTS,
            _target_spec(ctx.resolver, target_qn),
        )
    return len(accepted)


def emit_type_edges(
    pending: list[PendingTypeFact],
    resolver: TypeReferenceResolver,
    ingestor: IngestorProtocol,
) -> int:
    """RETURNS / ACCEPTS edges for every queued fact.

    Runs after Pass 2 with the full registry, so an annotation naming a type
    defined in a later file still resolves. Memoises distinct annotations per
    module just as `emit_of_type_edges` does (issue #3823). Returns the number
    of edges.
    """
    ctx = _EmitContext(resolver, ingestor, {}, {})
    emitted = 0
    for fact in pending:
        recovered: list[TypeFacts | None] = []
        emitted += _emit_returns(fact, ctx, recovered)
        emitted += _emit_accepts(fact, ctx, recovered)
    pending.clear()
    return emitted


def emit_of_type_edges[F: tuple[str, str, str, str]](
    label: cs.NodeLabel,
    pending: list[F],
    resolver: TypeReferenceResolver,
    ingestor: IngestorProtocol,
    requeued: Container[str] = frozenset(),
) -> int:
    """OF_TYPE edges for every queued Parameter, Field or Constant, after Pass 2.

    Each fact is (qn, module_qn, type_name, path). One resolve per DISTINCT
    (annotation, module) rather than per member: measured on this repo, 7,868
    annotated parameters carry 575 distinct annotation strings, so the memo
    is where the cost goes, not the dedup `_emit_accepts` does per function
    (which saves 13%); the same annotation also recurs across a class's fields.

    A qn in `requeued` was read back from the graph for a file this run did
    not parse, so its module's imports are loaded before its annotation
    resolves, as a requeued RETURNS/ACCEPTS fact's are (#3007 review).
    """
    memo: dict[tuple[str, str, bool, str | None], list[str]] = {}
    emitted = 0
    for qn, module_qn, type_name, path in pending:
        was_requeued = qn in requeued
        scope_qn = java_annotation_scope(qn, module_qn, path)
        key = (type_name, module_qn, was_requeued, scope_qn)
        targets = memo.get(key)
        if targets is None:
            targets = memo[key] = resolver.resolve_annotation(
                type_name, module_qn, path, requeued=was_requeued, scope_qn=scope_qn
            )
        source = (label.value, cs.KEY_QUALIFIED_NAME, qn)
        for target_qn in targets:
            ingestor.ensure_relationship_batch(
                source, cs.RelationshipType.OF_TYPE, _target_spec(resolver, target_qn)
            )
            emitted += 1
    # Emptied like the sibling passes: a reused updater (watch mode) would
    # otherwise re-resolve every old fact each run and re-emit OF_TYPE from a
    # member that no longer exists (local review P1).
    pending.clear()
    return emitted
