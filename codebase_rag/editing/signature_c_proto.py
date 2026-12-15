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
    has_identifier_skipping,
    is_void_only_params,
    param_declarator_name,
    refuse_param_order_dependencies,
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
_CV_TOKENS = frozenset({"const", "volatile"})
_IDENT_TYPES = frozenset({"identifier"})
_TYPE_IDENT_TYPES = frozenset({"type_identifier"})
_SEP_WS = re.compile(r" ?([*&\[\]<>,]|::) ?")
_DEFINITION = "definition"
_LONG_LONG = "long long"
_CPP_INT_CANONICAL: dict[tuple[str, ...], str] = {
    ("signed",): "int",
    ("int", "signed"): "int",
    ("unsigned",): "unsigned int",
    ("int", "short"): "short",
    ("short", "signed"): "short",
    ("int", "short", "signed"): "short",
    ("int", "short", "unsigned"): "unsigned short",
    ("int", "long"): "long",
    ("long", "signed"): "long",
    ("int", "long", "signed"): "long",
    ("int", "long", "unsigned"): "unsigned long",
    ("int", "long", "long"): _LONG_LONG,
    ("long", "long", "signed"): _LONG_LONG,
    ("int", "long", "long", "signed"): _LONG_LONG,
    ("int", "long", "long", "unsigned"): "unsigned long long",
}


class _ProtoMatch(NamedTuple):
    path: str
    params_node: Node
    source: bytes
    param_texts: tuple[str, ...]
    param_optional: tuple[bool, ...]
    param_names: tuple[str | None, ...]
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
    carried: set[str]
    parsers: dict[cs.SupportedLanguage, Parser]
    patcher: Patcher


def _param_end_before_default(child: Node, source: bytes) -> int:
    if child.type != "optional_parameter_declaration":
        return child.end_byte
    default_node = child.child_by_field_name("default_value")
    if default_node is None:
        return child.end_byte
    prefix = source[child.start_byte : default_node.start_byte]
    eq_idx = prefix.rfind(b"=")
    return child.start_byte + eq_idx if eq_idx >= 0 else child.end_byte


def _strip_param_default(child: Node, source: bytes) -> str:
    end = _param_end_before_default(child, source)
    return (
        source[child.start_byte : end]
        .decode(cs.ENCODING_UTF8, errors="replace")
        .strip()
    )


def _canonical_cpp_base(base: str) -> str:
    words = base.split()
    key = tuple(sorted(words))
    return _CPP_INT_CANONICAL.get(key, base)


def _slice_omitting(
    source: bytes, start: int, end: int, omit: Sequence[tuple[int, int]]
) -> bytes:
    if not omit:
        return source[start:end]
    out = bytearray()
    cursor = start
    for lo, hi in sorted(omit):
        eff_lo = max(lo, cursor)
        eff_hi = min(hi, end)
        if eff_lo >= eff_hi:
            continue
        if eff_lo > cursor:
            out.extend(source[cursor:eff_lo])
            out.extend(b" ")
        cursor = eff_hi
    out.extend(source[cursor:end])
    return bytes(out)


def _direct_cv_nodes(node: Node, source: bytes) -> list[Node]:
    return [
        c
        for c in node.children
        if c.type == "type_qualifier" and _text(c, source) in _CV_TOKENS
    ]


def _unwrap_parens(node: Node | None) -> Node | None:
    cur = node
    while cur is not None and cur.type in (
        "parenthesized_declarator",
        "abstract_parenthesized_declarator",
    ):
        cur = cur.named_children[0] if cur.named_children else None
    return cur


def _top_level_param_pointer(decl: Node | None) -> Node | None:
    """Return the parameter's own outermost pointer declarator (wrapping only the name)."""
    cur = _unwrap_parens(decl)
    while cur is not None and cur.type in (
        "pointer_declarator",
        "abstract_pointer_declarator",
    ):
        inner = _unwrap_parens(cur.child_by_field_name("declarator"))
        if inner is None or inner.type == "identifier":
            return cur
        cur = inner
    return None


def _cpp_param_omissions(
    child: Node,
    decl: Node | None,
    type_node: Node | None,
    source: bytes,
    end: int,
) -> tuple[list[tuple[int, int]], list[Node]]:
    omit: list[tuple[int, int]] = []
    outer = child.child_by_field_name("declarator")
    while outer is not None and outer.type in (
        "parenthesized_declarator",
        "abstract_parenthesized_declarator",
    ):
        if outer.end_byte <= end:
            omit.append((outer.start_byte, outer.start_byte + 1))
            omit.append((outer.end_byte - 1, outer.end_byte))
        outer = outer.named_children[0] if outer.named_children else None
    ident = param_declarator_name(child)
    while (
        ident is not None
        and ident.parent is not None
        and ident.parent.type == "parenthesized_declarator"
        and len(ident.parent.named_children) == 1
    ):
        ident = ident.parent
    if (
        ident is not None
        and child.start_byte <= ident.start_byte
        and ident.end_byte <= end
    ):
        omit.append((ident.start_byte, ident.end_byte))
    top_cv = _direct_cv_nodes(child, source)
    if type_node is not None and type_node.type == "sized_type_specifier":
        top_cv.extend(_direct_cv_nodes(type_node, source))
    omit.extend((c.start_byte, c.end_byte) for c in top_cv if c.end_byte <= end)
    if (top_ptr := _top_level_param_pointer(decl)) is not None:
        omit.extend(
            (c.start_byte, c.end_byte)
            for c in _direct_cv_nodes(top_ptr, source)
            if c.end_byte <= end
        )
    return omit, top_cv


def _canonical_cpp_param_type(child: Node, source: bytes, end: int) -> str:
    """Canonicalize a C++ parameter AST node while preserving nested template cv."""
    decl = _unwrap_parens(child.child_by_field_name("declarator"))
    by_value = decl is None or decl.type == "identifier"
    type_node = child.child_by_field_name("type")
    omit, top_cv = _cpp_param_omissions(child, decl, type_node, source, end)
    raw = _slice_omitting(source, child.start_byte, end, omit)
    collapsed = " ".join(raw.decode(cs.ENCODING_UTF8, errors="replace").split())
    norm = _SEP_WS.sub(r"\1", collapsed).strip()
    if type_node is not None and type_node.type in (
        "primitive_type",
        "sized_type_specifier",
    ):
        if by_value:
            return _canonical_cpp_base(norm)
        type_raw = _slice_omitting(
            source, type_node.start_byte, type_node.end_byte, omit
        )
        type_str = " ".join(type_raw.decode(cs.ENCODING_UTF8, errors="replace").split())
        canon = _canonical_cpp_base(type_str)
        if type_str and canon != type_str and norm.startswith(type_str):
            norm = f"{canon}{norm[len(type_str) :]}"
    if by_value:
        return norm
    cv_words = sorted({_text(c, source) for c in top_cv if c.end_byte <= end})
    return f"{' '.join(cv_words)} {norm}" if cv_words else norm


def _normalized_param_type(child: Node, source: bytes, *, is_cpp: bool) -> str:
    end = _param_end_before_default(child, source)
    if is_cpp:
        return _canonical_cpp_param_type(child, source, end)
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


def _normalized_param_types(
    params: Node, source: bytes, *, is_cpp: bool
) -> tuple[str, ...] | None:
    if params.has_error:
        return None
    if is_void_only_params(params, source):
        return ()
    types: list[str] = []
    for child in params.named_children:
        if child.type not in _PARAM_TYPES:
            return None
        types.append(_normalized_param_type(child, source, is_cpp=is_cpp))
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


def _identity_of(header: _Header, *, is_cpp: bool) -> _DeclIdentity | None:
    func_decl = unwrap_function_declarator(header.function)
    if func_decl is None:
        return None
    ident = declarator_name_node(func_decl)
    params = func_decl.child_by_field_name(cs.FIELD_PARAMETERS)
    if ident is None or params is None:
        return None
    param_types = _normalized_param_types(params, header.source, is_cpp=is_cpp)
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
    repo_root: Path,
    current_path: str,
    target: str,
    is_quoted: bool,
    eligible: set[str],
) -> tuple[str | None, tuple[str, ...]]:
    norm = target.replace("\\", "/")
    root_resolved = repo_root.resolve()
    if is_quoted:
        try:
            rel = (
                ((repo_root / current_path).parent / norm)
                .resolve()
                .relative_to(root_resolved)
                .as_posix()
            )
        except (OSError, ValueError):
            rel = ""
        if rel in eligible:
            return rel, ()
    suffix = f"/{norm}"
    matches = sorted(p for p in eligible if p == norm or p.endswith(suffix))
    if len(matches) == 1:
        return matches[0], ()
    if len(matches) > 1:
        return None, tuple(matches)
    return None, ()


def _include_targets_in_ast(root: Node, source: bytes) -> list[tuple[str, bool]]:
    """`(path, is_quoted)` from real `preproc_include` AST nodes."""
    targets: list[tuple[str, bool]] = []
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type == "preproc_include":
            path_node = node.child_by_field_name("path")
            if path_node is not None:
                raw_path = _text(path_node, source).strip()
                if len(raw_path) >= 2 and raw_path[0] in ('"', "<"):
                    targets.append((raw_path[1:-1], raw_path[0] == '"'))
            continue
        stack.extend(reversed(node.named_children))
    return targets


def _translation_unit_paths(
    repo_root: Path,
    header_path: str,
    eligible: set[str],
    patcher: Patcher,
    parser: Parser,
) -> tuple[frozenset[str], frozenset[str]]:
    """`(tu_paths, ambiguous_include_candidates)` for `header_path`."""
    tu: set[str] = {header_path}
    ambiguous: set[str] = set()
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
        for inc, is_quoted in _include_targets_in_ast(root, raw):
            resolved, multi = _resolve_include(repo_root, cur, inc, is_quoted, eligible)
            if multi:
                ambiguous.update(multi)
            elif resolved is not None and resolved not in tu:
                tu.add(resolved)
                queue.append(resolved)
    return frozenset(tu), frozenset(ambiguous)


def _other_includer_of(
    shared_header: str,
    own_tu: frozenset[str],
    eligible: set[str],
    plan: PrototypePlan,
    parser: Parser,
) -> str | None:
    """First file outside `own_tu` that transitively includes `shared_header`, or None."""
    for other in sorted(eligible - own_tu):
        other_tu, other_amb = _translation_unit_paths(
            plan.repo_root, other, eligible, plan.patcher, parser
        )
        if shared_header in other_tu or shared_header in other_amb:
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
    return (
        _normalized_param_types(probed[0], probed[1], is_cpp=True)
        if probed is not None
        else None
    )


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
        return _ProtoMatch(path, params, source, (), (), (), is_file_local)
    texts = tuple(_text(c, source) for c in params.named_children)
    opts = tuple(
        c.type == "optional_parameter_declaration" for c in params.named_children
    )
    names = tuple(
        _text(ident, source)
        if (ident := param_declarator_name(c)) is not None
        else None
        for c in params.named_children
    )
    return _ProtoMatch(path, params, source, texts, opts, names, is_file_local)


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


def _node_matches_symbol(
    node: Node, source: bytes, identity: _DeclIdentity
) -> tuple[Node, bool] | None:
    func_decl = unwrap_function_declarator(node)
    if func_decl is None:
        return None
    ident = declarator_name_node(func_decl)
    if ident is None or _text(ident, source) != identity.name:
        return None
    anc_scope, in_anon_ns, in_class = _ancestor_scope(node, source)
    decl_scope = _declarator_scope(func_decl, source)
    if (*anc_scope, *decl_scope) != identity.scope:
        return None
    is_local = _is_file_local_node(node, source, in_anon_ns, in_class, decl_scope)
    return func_decl, is_local


def _decl_matches_cpp_overload(
    func_decl: Node,
    source: bytes,
    identity: _DeclIdentity,
    *,
    fail_closed: bool,
) -> bool:
    if _qualifiers_of(func_decl, source) != identity.qualifiers:
        return False
    params = func_decl.child_by_field_name(cs.FIELD_PARAMETERS)
    decl_types = (
        _normalized_param_types(params, source, is_cpp=True)
        if params is not None
        else None
    )
    if decl_types is None:
        return fail_closed
    return decl_types == identity.param_types


def _file_declares_private(
    root: Node,
    source: bytes,
    identity: _DeclIdentity,
    *,
    is_cpp: bool,
    fail_closed: bool,
) -> bool:
    """True when `root` declares a file-local (`static`/anon-ns) symbol matching `identity`."""
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type in _DECL_TYPES or node.type == "function_definition":
            found = _node_matches_symbol(node, source, identity)
            if (
                found is not None
                and found[1]
                and (
                    not is_cpp
                    or _decl_matches_cpp_overload(
                        found[0], source, identity, fail_closed=fail_closed
                    )
                )
            ):
                return True
        stack.extend(reversed(node.named_children))
    return False


def _matching_decl_params(
    path: str, node: Node, source: bytes, target: _ScanTarget
) -> tuple[Node, bool] | None:
    if _same_node(path, node, target.header):
        return None
    found = _node_matches_symbol(node, source, target.identity)
    if found is None:
        return None
    func_decl, is_local = found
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
    *,
    skip_exact_match: bool = False,
) -> _ProtoMatch | None:
    matched = _matching_decl_params(path, node, source, target)
    if matched is None:
        return None
    params, is_local = matched
    decl_types = _normalized_param_types(params, source, is_cpp=target.is_cpp)
    if decl_types is None:
        _refuse_unsafe_proto(target.header, path, params, source)
        return None
    if node.type == "function_definition":
        _check_cpp_collision(target, decl_types)
        return None
    if decl_types == target.identity.param_types:
        if skip_exact_match:
            return None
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
    has_private = path not in target.tu_paths and _file_declares_private(
        root, source, target.identity, is_cpp=target.is_cpp, fail_closed=False
    )
    if has_private and not target.is_cpp:
        # An `extern` redeclaration after a file-local `static` declaration in
        # another translation unit inherits internal linkage to that unit.
        return []
    matches: list[_ProtoMatch] = []
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if (
            node.type in _DECL_TYPES
            or (target.is_cpp and node.type == "function_definition")
        ) and (
            found := _classify_decl_node(
                path, node, source, target, skip_exact_match=has_private
            )
        ) is not None:
            matches.append(found)
        stack.extend(reversed(node.named_children))
    return matches


def _check_ambiguous_private_headers(
    ambiguous: frozenset[str],
    header: _Header,
    identity: _DeclIdentity,
    plan: PrototypePlan,
    parser: Parser,
    *,
    is_cpp: bool,
) -> None:
    name_bytes = identity.name.encode(cs.ENCODING_UTF8)
    for rel_path in sorted(ambiguous):
        try:
            raw = plan.patcher.source(rel_path)
        except PatcherError:
            continue
        if name_bytes not in raw:
            continue
        root = parser.parse(raw).root_node
        if _file_declares_private(root, raw, identity, is_cpp=is_cpp, fail_closed=True):
            raise SignatureRefused(
                cs.SIGNATURE_C_PROTOTYPE_UNSAFE.format(
                    qn=header.qn,
                    path=rel_path,
                    line=1,
                    text=f"ambiguous include for private declaration `{identity.name}`",
                )
            )


def _find_prototypes(
    header: _Header, plan: PrototypePlan, parser: Parser, is_cpp: bool
) -> list[_ProtoMatch]:
    identity = _identity_of(header, is_cpp=is_cpp)
    if identity is None:
        return []
    eligible = _eligible_c_cpp_paths(plan.repo_root, header.path)
    tu_paths, ambiguous = _translation_unit_paths(
        plan.repo_root, header.path, eligible, plan.patcher, parser
    )
    _check_ambiguous_private_headers(
        ambiguous, header, identity, plan, parser, is_cpp=is_cpp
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
        if (
            proto.is_file_local
            and proto.path != header.path
            and (
                other := _other_includer_of(
                    proto.path, tu_paths, eligible, plan, parser
                )
            )
            is not None
        ):
            raise SignatureRefused(
                cs.SIGNATURE_C_SHARED_PRIVATE_PROTO.format(
                    qn=header.qn, path=proto.path, other=other
                )
            )
    return found


def _retarget_param_name(
    param_text: str, proto_name: str | None, parser: Parser
) -> str:
    probed = _probe_func_params(f"({param_text})", parser)
    if probed is None or len(probed[0].named_children) != 1:
        return param_text
    child = probed[0].named_children[0]
    ident = param_declarator_name(child)
    if ident is None:
        return param_text
    probe = probed[1]
    if proto_name is not None:
        if _text(ident, probe) == proto_name:
            return param_text
        candidate = (
            probe[child.start_byte : ident.start_byte].decode(cs.ENCODING_UTF8)
            + proto_name
            + probe[ident.end_byte : child.end_byte].decode(cs.ENCODING_UTF8)
        )
    else:
        prefix = (
            probe[child.start_byte : ident.start_byte].decode(cs.ENCODING_UTF8).rstrip()
        )
        suffix = (
            probe[ident.end_byte : child.end_byte].decode(cs.ENCODING_UTF8).lstrip()
        )
        if not suffix:
            candidate = prefix
        elif suffix.startswith("="):
            candidate = f"{prefix} {suffix}"
        else:
            candidate = f"{prefix}{suffix}"
    return (
        candidate
        if _probe_func_params(f"({candidate})", parser) is not None
        else param_text
    )


class _ProtoRenderCtx(NamedTuple):
    header: _Header
    proto: _ProtoMatch
    plan: PrototypePlan
    parser: Parser
    renamed_def_names: frozenset[str]
    strip_defaults: bool


def _refuse_renamed_param_ref(
    ctx: _ProtoRenderCtx,
    param_text: str,
) -> None:
    if not ctx.renamed_def_names:
        return
    probed = _probe_func_params(f"({param_text})", ctx.parser)
    if probed is None or len(probed[0].named_children) != 1:
        return
    child = probed[0].named_children[0]
    ident = param_declarator_name(child)
    skip = frozenset({ident.id}) if ident is not None else frozenset()
    ident_types = frozenset({"identifier"})
    for name in sorted(ctx.renamed_def_names):
        if has_identifier_skipping(child, name, ident_types, skip):
            _refuse_unsafe_proto(
                ctx.header, ctx.proto.path, ctx.proto.params_node, ctx.proto.source
            )


def _render_proto_slot(
    ctx: _ProtoRenderCtx,
    spec: ParamSpec,
    source: _Source | None,
) -> tuple[str, bool]:
    if (
        source is not None
        and source.index is not None
        and spec.name in ctx.plan.carried
    ):
        text = ctx.proto.param_texts[source.index]
        has_default = ctx.proto.param_optional[source.index]
        if ctx.strip_defaults and has_default:
            text = _strip_spec_default(
                spec._replace(text=text, has_default=True), ctx.parser
            )
            has_default = False
        return text, has_default
    raw_text = (
        _strip_spec_default(spec, ctx.parser) if ctx.strip_defaults else spec.text
    )
    _refuse_renamed_param_ref(ctx, raw_text)
    if source is not None and source.index is not None:
        raw_text = _retarget_param_name(
            raw_text, ctx.proto.param_names[source.index], ctx.parser
        )
    return raw_text, False if ctx.strip_defaults else spec.has_default


def _proto_param_has_conflict_ref(
    child: Node,
    seen: set[str],
    dropped_names: frozenset[str],
    skip: frozenset[int],
) -> bool:
    return any(
        has_identifier_skipping(child, prev, _TYPE_IDENT_TYPES, skip) for prev in seen
    ) or any(
        has_identifier_skipping(child, dropped, _IDENT_TYPES, skip)
        for dropped in dropped_names
    )


def _refuse_proto_param_conflicts(
    header: _Header,
    proto: _ProtoMatch,
    plan: PrototypePlan,
    pnode: Node,
    source: bytes,
) -> None:
    """Refuse duplicate param names, typedef-shadowing names, and refs to dropped proto params."""
    kept_indices = {
        s.index for s in plan.sources if s is not None and s.index is not None
    }
    dropped_names = frozenset(
        name
        for idx, name in enumerate(proto.param_names)
        if idx not in kept_indices and name is not None
    )
    seen: set[str] = set()
    for child in pnode.named_children:
        ident = param_declarator_name(child)
        skip = frozenset({ident.id}) if ident is not None else frozenset()
        if _proto_param_has_conflict_ref(child, seen, dropped_names, skip):
            _refuse_unsafe_proto(header, proto.path, proto.params_node, proto.source)
        if ident is None:
            continue
        name = _text(ident, source)
        if name in seen:
            raise SignatureRefused(
                cs.SIGNATURE_C_DUPLICATE_PROTO_PARAM.format(
                    qn=header.qn,
                    path=proto.path,
                    line=proto.params_node.start_point[0] + 1,
                    name=name,
                )
            )
        seen.add(name)


def _render_proto_params(
    header: _Header,
    proto: _ProtoMatch,
    plan: PrototypePlan,
    parser: Parser,
    *,
    is_cpp: bool,
    strip_defaults: bool = False,
) -> str:
    if not plan.new:
        return (
            "(void)" if is_void_only_params(proto.params_node, proto.source) else "()"
        )
    renamed_def_names = frozenset(
        old_spec.name
        for idx, old_spec in enumerate(header.params)
        if idx < len(proto.param_names) and proto.param_names[idx] != old_spec.name
    )
    ctx = _ProtoRenderCtx(
        header, proto, plan, parser, renamed_def_names, strip_defaults
    )
    parts: list[str] = []
    seen_default = False
    for spec, source in zip(plan.new, plan.sources, strict=True):
        text, has_default = _render_proto_slot(ctx, spec, source)
        if is_cpp:
            if has_default:
                seen_default = True
            elif seen_default:
                raise SignatureRefused(
                    cs.SIGNATURE_REQUIRED_AFTER_DEFAULT.format(name=spec.name)
                )
        parts.append(text)
    return f"({cs.SEPARATOR_COMMA_SPACE.join(parts)})"


def _strip_defaults_on_def(
    header: _Header,
    plan: PrototypePlan,
    parser: Parser,
    edits: list[_Edit],
) -> None:
    own = {p.name: p for p in header.params}
    parts = [
        own[spec.name].text
        if spec.name in plan.carried and spec.name in own
        else _strip_spec_default(spec, parser)
        for spec in plan.new
    ]
    def_text = f"({cs.SEPARATOR_COMMA_SPACE.join(parts)})"
    for idx, edit in enumerate(edits):
        if edit.path == header.path and edit.span == header.span:
            edits[idx] = _Edit(edit.path, edit.span, def_text)
            return


def _prepare_cpp_default_protos(
    header: _Header,
    plan: PrototypePlan,
    found: list[_ProtoMatch],
    parser: Parser,
    edits: list[_Edit],
) -> bool:
    if header.language != cs.SupportedLanguage.CPP:
        return False
    requested_default = any(
        spec.has_default and spec.name not in plan.carried for spec in plan.new
    )
    if not requested_default:
        return False
    if len(found) > 1:
        raise SignatureRefused(
            cs.SIGNATURE_CPP_MULTIPLE_DEFAULT_PROTOS.format(qn=header.qn)
        )
    trailing_only = (
        header.function.type == "function_definition"
        and found[0].path == header.path
        and found[0].params_node.start_byte > header.function.start_byte
    )
    if trailing_only:
        if any(found[0].param_optional):
            raise SignatureRefused(
                cs.SIGNATURE_CPP_MULTIPLE_DEFAULT_PROTOS.format(qn=header.qn)
            )
        return True
    if header.function.type == "function_definition":
        _strip_defaults_on_def(header, plan, parser, edits)
    return False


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
    trailing_only = _prepare_cpp_default_protos(header, plan, found, parser, edits)
    for proto in found:
        span = (proto.params_node.start_byte, proto.params_node.end_byte)
        key = (proto.path, span[0], span[1])
        if key in seen_spans:
            continue
        seen_spans.add(key)
        rendered = _render_proto_params(
            header, proto, plan, parser, is_cpp=is_cpp, strip_defaults=trailing_only
        )
        probed = _probe_func_params(rendered, parser)
        if probed is None:
            raise SignatureRefused(
                cs.SIGNATURE_DIALECT_INVALID_HEADER.format(
                    qn=header.qn,
                    language="C++" if is_cpp else "C",
                    text=rendered,
                )
            )
        _refuse_proto_param_conflicts(header, proto, plan, probed[0], probed[1])
        refuse_param_order_dependencies(header.qn, probed[0], probed[1])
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
