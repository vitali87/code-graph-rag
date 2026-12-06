"""Prototype and out-of-line declaration updates for C/C++ `change_signature` (#1908)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from tree_sitter import Node, Parser

from .. import constants as cs
from ..config import load_ignore_patterns
from ..utils.path_utils import walk_eligible_files
from .patcher import Patcher, PatcherError
from .signature_bind import _text
from .signature_c import (
    declarator_name_node,
    is_void_only_params,
    param_declarator_name,
    unwrap_function_declarator,
)
from .signature_spec import (
    ParamSpec,
    SignatureRefused,
    SignatureSite,
    _Edit,
    _Header,
    _Source,
)

_C_CPP_EXTENSIONS = frozenset(
    {
        ".c",
        ".h",
        ".cpp",
        ".cc",
        ".cxx",
        ".hpp",
        ".hh",
        ".hxx",
        ".h++",
        ".c++",
        ".H",
        ".inl",
        ".tpp",
        ".inc",
    }
)
_DECL_TYPES = frozenset({"declaration", "field_declaration"})
_PARAM_TYPES = frozenset({"parameter_declaration", "optional_parameter_declaration"})
_QUAL_TYPES = frozenset({"type_qualifier", "ref_qualifier"})
_SEP_WS = re.compile(r"\s*([*&\[\]<>,]|::)\s*")
_DEFINITION = "definition"


class _ProtoMatch(NamedTuple):
    path: str
    params_node: Node
    source: bytes
    param_texts: tuple[str, ...]
    param_optional: tuple[bool, ...]
    is_file_local: bool


class _DeclIdentity(NamedTuple):
    name: str
    scope: tuple[str, ...]
    qualifiers: tuple[str, ...]
    param_types: tuple[str, ...]
    is_file_local: bool


class _ScanTarget(NamedTuple):
    header: _Header
    identity: _DeclIdentity
    new_types: tuple[str, ...] | None
    is_cpp: bool
    tu_paths: frozenset[str]


class PrototypePlan(NamedTuple):
    repo_root: Path
    new: Sequence[ParamSpec]
    sources: Sequence[_Source | None]
    parsers: dict[cs.SupportedLanguage, Parser]
    patcher: Patcher


def _strip_param_default(child: Node, source: bytes) -> str:
    raw = source[child.start_byte : child.end_byte]
    if child.type == "optional_parameter_declaration":
        default_node = child.child_by_field_name("default_value")
        if default_node is not None:
            prefix = source[child.start_byte : default_node.start_byte]
            eq_idx = prefix.rfind(b"=")
            if eq_idx >= 0:
                raw = prefix[:eq_idx]
    return raw.decode(cs.ENCODING_UTF8, errors="replace").strip()


def _param_end_before_default(child: Node, source: bytes) -> int:
    if child.type != "optional_parameter_declaration":
        return child.end_byte
    default_node = child.child_by_field_name("default_value")
    if default_node is None:
        return child.end_byte
    prefix = source[child.start_byte : default_node.start_byte]
    eq_idx = prefix.rfind(b"=")
    return child.start_byte + eq_idx if eq_idx >= 0 else child.end_byte


def _normalized_param_type(child: Node, source: bytes) -> str:
    end = _param_end_before_default(child, source)
    ident = param_declarator_name(child)
    if (
        ident is not None
        and child.start_byte <= ident.start_byte
        and ident.end_byte <= end
    ):
        raw = (
            source[child.start_byte : ident.start_byte]
            + b" "
            + source[ident.end_byte : end]
        )
    else:
        raw = source[child.start_byte : end]
    collapsed = " ".join(raw.decode(cs.ENCODING_UTF8, errors="replace").split())
    return _SEP_WS.sub(r"\1", collapsed).strip()


def _normalized_param_types(params: Node, source: bytes) -> tuple[str, ...] | None:
    if params.has_error:
        return None
    if is_void_only_params(params, source):
        return ()
    types: list[str] = []
    for child in params.named_children:
        if child.type not in _PARAM_TYPES:
            return None
        types.append(_normalized_param_type(child, source))
    return tuple(types)


def _qualifiers_of(func_decl: Node, source: bytes) -> tuple[str, ...]:
    return tuple(_text(c, source) for c in func_decl.children if c.type in _QUAL_TYPES)


def _split_scope(text: str) -> list[str]:
    return [seg.strip() for seg in text.split(cs.SEPARATOR_DOUBLE_COLON) if seg.strip()]


def _declarator_scope(func_decl: Node, source: bytes) -> tuple[str, ...]:
    inner = func_decl.child_by_field_name("declarator")
    parts: list[str] = []
    while inner is not None:
        if inner.type == "parenthesized_declarator":
            inner = inner.named_children[0] if inner.named_children else None
            continue
        if inner.type != "qualified_identifier":
            break
        scope_node = inner.child_by_field_name("scope")
        if scope_node is not None:
            parts.extend(_split_scope(_text(scope_node, source)))
        inner = inner.child_by_field_name(cs.FIELD_NAME)
    return tuple(parts)


def _ancestor_scope(node: Node, source: bytes) -> tuple[tuple[str, ...], bool, bool]:
    parts: list[str] = []
    in_anon_ns = False
    in_class = False
    cur = node.parent
    while cur is not None:
        if cur.type == "namespace_definition":
            name_node = cur.child_by_field_name(cs.FIELD_NAME)
            if name_node is None:
                in_anon_ns = True
                parts.insert(0, "<anon>")
            else:
                parts[0:0] = _split_scope(_text(name_node, source))
        elif cur.type in ("class_specifier", "struct_specifier"):
            in_class = True
            name_node = cur.child_by_field_name(cs.FIELD_NAME)
            if name_node is not None:
                parts[0:0] = _split_scope(_text(name_node, source))
        cur = cur.parent
    return tuple(parts), in_anon_ns, in_class


def _is_file_local_node(
    node: Node,
    source: bytes,
    in_anon_ns: bool,
    in_class: bool,
    decl_scope: tuple[str, ...],
) -> bool:
    if in_anon_ns:
        return True
    if in_class or decl_scope:
        return False
    return any(
        c.type == "storage_class_specifier" and _text(c, source) == "static"
        for c in node.children
    )


def _identity_of(header: _Header) -> _DeclIdentity | None:
    func_decl = unwrap_function_declarator(header.function)
    if func_decl is None:
        return None
    ident = declarator_name_node(func_decl)
    params = func_decl.child_by_field_name(cs.FIELD_PARAMETERS)
    if ident is None or params is None:
        return None
    param_types = _normalized_param_types(params, header.source)
    if param_types is None:
        return None
    anc_scope, in_anon_ns, in_class = _ancestor_scope(header.function, header.source)
    decl_scope = _declarator_scope(func_decl, header.source)
    is_file_local = _is_file_local_node(
        header.function, header.source, in_anon_ns, in_class, decl_scope
    )
    return _DeclIdentity(
        name=_text(ident, header.source),
        scope=(*anc_scope, *decl_scope),
        qualifiers=_qualifiers_of(func_decl, header.source),
        param_types=param_types,
        is_file_local=is_file_local,
    )


def _eligible_c_cpp_paths(repo_root: Path, header_path: str) -> set[str]:
    ignore = load_ignore_patterns(repo_root)
    paths: set[str] = {header_path}
    for _directory, name, rel in walk_eligible_files(
        repo_root, ignore.exclude or None, ignore.unignore or None
    ):
        if Path(name).suffix in _C_CPP_EXTENSIONS:
            paths.add(rel)
    return paths


def _resolve_include(
    repo_root: Path, current_path: str, target: str, eligible: set[str]
) -> str | None:
    norm = target.replace("\\", "/")
    root_resolved = repo_root.resolve()
    for base in ((repo_root / current_path).parent, repo_root):
        try:
            rel = (base / norm).resolve().relative_to(root_resolved).as_posix()
        except (OSError, ValueError):
            continue
        if rel in eligible:
            return rel
    suffix = f"/{norm}"
    matches = [p for p in eligible if p == norm or p.endswith(suffix)]
    return matches[0] if len(matches) == 1 else None


def _include_targets_in_ast(root: Node, source: bytes) -> list[str]:
    """Header paths from real `preproc_include` AST nodes (ignores comments/strings)."""
    targets: list[str] = []
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type == "preproc_include":
            path_node = node.child_by_field_name("path")
            if path_node is not None:
                raw_path = _text(path_node, source).strip()
                if len(raw_path) >= 2 and raw_path[0] in ('"', "<"):
                    targets.append(raw_path[1:-1])
            continue
        stack.extend(reversed(node.named_children))
    return targets


def _translation_unit_paths(
    repo_root: Path,
    header_path: str,
    eligible: set[str],
    patcher: Patcher,
    parser: Parser,
) -> frozenset[str]:
    """`header_path` plus every repo-local header it transitively `#include`s."""
    tu: set[str] = {header_path}
    queue: list[str] = [header_path]
    while queue:
        cur = queue.pop()
        try:
            raw = patcher.source(cur)
        except PatcherError:
            continue
        if b"include" not in raw:
            continue
        root = parser.parse(raw).root_node
        for inc in _include_targets_in_ast(root, raw):
            resolved = _resolve_include(repo_root, cur, inc, eligible)
            if resolved is not None and resolved not in tu:
                tu.add(resolved)
                queue.append(resolved)
    return frozenset(tu)


def _other_includer_of(
    shared_header: str,
    own_tu: frozenset[str],
    eligible: set[str],
    plan: PrototypePlan,
    parser: Parser,
) -> str | None:
    """First file outside `own_tu` that transitively includes `shared_header`, or None."""
    for other in sorted(eligible - own_tu):
        other_tu = _translation_unit_paths(
            plan.repo_root, other, eligible, plan.patcher, parser
        )
        if shared_header in other_tu:
            return other
    return None


def _probe_func_params(rendered: str, parser: Parser) -> tuple[Node, bytes] | None:
    probe = f"void _{rendered} {{}}\n".encode(cs.ENCODING_UTF8)
    root = parser.parse(probe).root_node
    if root.has_error:
        return None
    for child in root.named_children:
        if child.type == "function_definition":
            decl = unwrap_function_declarator(child)
            params = (
                decl.child_by_field_name(cs.FIELD_PARAMETERS)
                if decl is not None
                else None
            )
            if params is not None:
                return params, probe
    return None


def _new_param_types(
    new: Sequence[ParamSpec], parser: Parser
) -> tuple[str, ...] | None:
    if not new:
        return ()
    rendered = f"({cs.SEPARATOR_COMMA_SPACE.join(spec.text for spec in new)})"
    probed = _probe_func_params(rendered, parser)
    return _normalized_param_types(probed[0], probed[1]) if probed is not None else None


def _strip_spec_default(spec: ParamSpec, parser: Parser) -> str:
    if not spec.has_default:
        return spec.text
    probed = _probe_func_params(f"({spec.text})", parser)
    if probed is not None and len(probed[0].named_children) == 1:
        return _strip_param_default(probed[0].named_children[0], probed[1])
    return spec.text


def _same_node(path: str, node: Node, header: _Header) -> bool:
    return path == header.path and (node.start_byte, node.end_byte) == (
        header.function.start_byte,
        header.function.end_byte,
    )


def _extract_proto_match(
    path: str, params: Node, source: bytes, *, is_file_local: bool
) -> _ProtoMatch:
    if is_void_only_params(params, source):
        return _ProtoMatch(path, params, source, (), (), is_file_local)
    texts = tuple(_text(c, source) for c in params.named_children)
    opts = tuple(
        c.type == "optional_parameter_declaration" for c in params.named_children
    )
    return _ProtoMatch(path, params, source, texts, opts, is_file_local)


def _refuse_unsafe_proto(
    header: _Header, path: str, params: Node, source: bytes
) -> None:
    raise SignatureRefused(
        cs.SIGNATURE_C_PROTOTYPE_UNSAFE.format(
            qn=header.qn,
            path=path,
            line=params.start_point[0] + 1,
            text=_text(params, source),
        )
    )


def _matching_decl_params(
    path: str, node: Node, source: bytes, target: _ScanTarget
) -> tuple[Node, bool] | None:
    if _same_node(path, node, target.header):
        return None
    func_decl = unwrap_function_declarator(node)
    if func_decl is None:
        return None
    ident = declarator_name_node(func_decl)
    if ident is None or _text(ident, source) != target.identity.name:
        return None
    anc_scope, in_anon_ns, in_class = _ancestor_scope(node, source)
    decl_scope = _declarator_scope(func_decl, source)
    if (*anc_scope, *decl_scope) != target.identity.scope:
        return None
    is_local = _is_file_local_node(node, source, in_anon_ns, in_class, decl_scope)
    if path not in target.tu_paths and is_local:
        return None
    if (
        target.is_cpp
        and _qualifiers_of(func_decl, source) != target.identity.qualifiers
    ):
        return None
    params = func_decl.child_by_field_name(cs.FIELD_PARAMETERS)
    return (params, is_local) if params is not None else None


def _classify_decl_node(
    path: str,
    node: Node,
    source: bytes,
    target: _ScanTarget,
) -> _ProtoMatch | None:
    matched = _matching_decl_params(path, node, source, target)
    if matched is None:
        return None
    params, is_local = matched
    decl_types = _normalized_param_types(params, source)
    if decl_types is None:
        _refuse_unsafe_proto(target.header, path, params, source)
        return None
    if node.type == "function_definition":
        _check_cpp_collision(target, decl_types)
        return None
    if decl_types == target.identity.param_types:
        return _extract_proto_match(path, params, source, is_file_local=is_local)
    if not target.is_cpp:
        _refuse_unsafe_proto(target.header, path, params, source)
    _check_cpp_collision(target, decl_types)
    return None


def _check_cpp_collision(target: _ScanTarget, decl_types: tuple[str, ...]) -> None:
    if (
        target.is_cpp
        and target.new_types is not None
        and decl_types == target.new_types
    ):
        raise SignatureRefused(
            cs.SIGNATURE_OVERLOAD_COLLISION.format(
                qn=target.header.qn,
                target=f"{target.identity.name}({', '.join(target.new_types)})",
            )
        )


def _scan_file_decls(
    path: str, root: Node, source: bytes, target: _ScanTarget
) -> list[_ProtoMatch]:
    matches: list[_ProtoMatch] = []
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type in _DECL_TYPES or (
            target.is_cpp and node.type == "function_definition"
        ):
            if (found := _classify_decl_node(path, node, source, target)) is not None:
                matches.append(found)
        stack.extend(reversed(node.named_children))
    return matches


def _find_prototypes(
    header: _Header, plan: PrototypePlan, parser: Parser, is_cpp: bool
) -> list[_ProtoMatch]:
    identity = _identity_of(header)
    if identity is None:
        return []
    eligible = _eligible_c_cpp_paths(plan.repo_root, header.path)
    tu_paths = _translation_unit_paths(
        plan.repo_root, header.path, eligible, plan.patcher, parser
    )
    new_types = _new_param_types(plan.new, parser) if is_cpp else None
    target = _ScanTarget(header, identity, new_types, is_cpp, tu_paths)
    name_bytes = identity.name.encode(cs.ENCODING_UTF8)
    scan_paths = sorted(tu_paths if identity.is_file_local else eligible)
    found: list[_ProtoMatch] = []
    for rel_path in scan_paths:
        try:
            raw = plan.patcher.source(rel_path)
        except PatcherError:
            continue
        if name_bytes not in raw:
            continue
        root = parser.parse(raw).root_node
        found.extend(_scan_file_decls(rel_path, root, raw, target))
    for proto in found:
        if proto.is_file_local and proto.path != header.path:
            if (
                other := _other_includer_of(
                    proto.path, tu_paths, eligible, plan, parser
                )
            ) is not None:
                raise SignatureRefused(
                    cs.SIGNATURE_C_SHARED_PRIVATE_PROTO.format(
                        qn=header.qn, path=proto.path, other=other
                    )
                )
    return found


def _render_proto_params(
    proto: _ProtoMatch,
    new: Sequence[ParamSpec],
    sources: Sequence[_Source | None],
    is_cpp: bool,
) -> str:
    if not new:
        return (
            "(void)" if is_void_only_params(proto.params_node, proto.source) else "()"
        )
    parts: list[str] = []
    seen_default = False
    for spec, source in zip(new, sources, strict=True):
        if source is not None and source.index is not None:
            text = proto.param_texts[source.index]
            has_default = proto.param_optional[source.index]
        else:
            text = spec.text
            has_default = spec.has_default
        if is_cpp:
            if has_default:
                seen_default = True
            elif seen_default:
                raise SignatureRefused(
                    cs.SIGNATURE_REQUIRED_AFTER_DEFAULT.format(name=spec.name)
                )
        parts.append(text)
    return f"({cs.SEPARATOR_COMMA_SPACE.join(parts)})"


def _strip_added_defaults_on_def(
    header: _Header,
    plan: PrototypePlan,
    parser: Parser,
    edits: list[_Edit],
) -> None:
    own = {p.name: p for p in header.params}
    parts = [
        own[spec.name].text
        if source is not None and source.index is not None and spec.name in own
        else _strip_spec_default(spec, parser)
        for spec, source in zip(plan.new, plan.sources, strict=True)
    ]
    def_text = f"({cs.SEPARATOR_COMMA_SPACE.join(parts)})"
    for idx, edit in enumerate(edits):
        if edit.path == header.path and edit.span == header.span:
            edits[idx] = _Edit(edit.path, edit.span, def_text)
            return


def _apply_header_prototypes(
    header: _Header,
    plan: PrototypePlan,
    seen_spans: set[tuple[str, int, int]],
    edits: list[_Edit],
    sites: list[SignatureSite],
) -> None:
    parser = plan.parsers[header.language]
    is_cpp = header.language == cs.SupportedLanguage.CPP
    found = _find_prototypes(header, plan, parser, is_cpp)
    if not found:
        return
    added_default = is_cpp and any(
        spec.has_default and (src is None or src.index is None)
        for spec, src in zip(plan.new, plan.sources, strict=True)
    )
    if added_default and len(found) > 1:
        raise SignatureRefused(
            cs.SIGNATURE_CPP_MULTIPLE_DEFAULT_PROTOS.format(qn=header.qn)
        )
    if added_default and header.function.type == "function_definition":
        _strip_added_defaults_on_def(header, plan, parser, edits)
    for proto in found:
        span = (proto.params_node.start_byte, proto.params_node.end_byte)
        key = (proto.path, span[0], span[1])
        if key in seen_spans:
            continue
        seen_spans.add(key)
        rendered = _render_proto_params(proto, plan.new, plan.sources, is_cpp)
        if _probe_func_params(rendered, parser) is None:
            raise SignatureRefused(
                cs.SIGNATURE_DIALECT_INVALID_HEADER.format(
                    qn=header.qn,
                    language="C++" if is_cpp else "C",
                    text=rendered,
                )
            )
        edits.append(_Edit(proto.path, span, rendered))
        sites.append(
            SignatureSite(
                _DEFINITION,
                proto.path,
                proto.params_node.start_point[0] + 1,
                proto.params_node.start_point[1],
                header.qn,
                cs.EdgeResolution.EXACT,
            )
        )


def apply_c_cpp_prototype_edits(
    headers: Sequence[_Header],
    plan: PrototypePlan,
    edits: list[_Edit],
    sites: list[SignatureSite],
) -> None:
    """Update matching C/C++ prototypes and out-of-line declarations alongside definitions."""
    seen_spans: set[tuple[str, int, int]] = {
        (e.path, e.span[0], e.span[1]) for e in edits
    }
    for header in headers:
        if header.language in (cs.SupportedLanguage.C, cs.SupportedLanguage.CPP):
            _apply_header_prototypes(header, plan, seen_spans, edits, sites)
