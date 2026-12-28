import ntpath
import posixpath
import re
from collections.abc import Iterable, Iterator, Sequence

from tree_sitter import Node, Parser

from ... import constants as cs
from ...types_defs import FunctionRegistryTrieProtocol, PropertyDict
from ..utils import NameBinding, NameBindings, safe_decode_text

# `#[path = "support/helpers.rs"]` redirects the mod declaration it sits on
# to an arbitrary file. Only the plain string form is read: a cfg_attr
# wrapper is conditional and no single target speaks for it.
_RS_PATH_ATTRIBUTE = re.compile(r'^#\[\s*path\s*=\s*"([^"]+)"\s*\]$')

# A lifetime, a path or number, or one mark of punctuation.
_TYPE_TOKEN = re.compile(r"'\w+|[\w:]+|[^\w\s]")


def path_attribute_target(decorators: Iterable[object]) -> str | None:
    """The file a `#[path = "..."]` attribute points the declaration at."""
    for decorator in decorators:
        if match := _RS_PATH_ATTRIBUTE.match(str(decorator).strip()):
            return match.group(1)
    return None


def path_attribute_qn_parts(
    dir_parts: Sequence[str], redirect: str
) -> list[str] | None:
    """Qn segments for a `#[path]` target, or None when none can be named.

    `dir_parts` is the directory the path counts from, and a `mod.rs`
    target names that directory rather than a file beside it. An absolute
    path, a Windows separator, a non-`.rs` target, or a climb above the
    repository root names a file the qn scheme never keys, so nothing is
    claimed rather than a spelling guessed at.
    """
    if (
        not redirect.endswith(cs.EXT_RS)
        or redirect.startswith("/")
        or ntpath.splitdrive(redirect)[0]
        or "\\" in redirect
    ):
        # Only a `.rs` file backs a module, and a rooted path names one the
        # qn scheme never keys. Both rooted forms are spelled out here: a
        # leading slash, and a `C:` drive that `ntpath` is what recognises
        # whatever platform the indexer itself runs on. `ntpath.isabs` is
        # not the check, since 3.13 changed it to call a single leading
        # slash relative (to the current drive), which is true of Windows
        # but says nothing about whether the repository holds the file.
        return None
    parts = posixpath.normpath(posixpath.join(*dir_parts, redirect)).split("/")
    stem = parts.pop()[: -len(cs.EXT_RS)]
    if not stem:
        return None
    if stem != cs.INDEX_MOD:
        parts.append(stem)
    cleaned = [part for part in parts if part not in ("", ".")]
    return None if not cleaned or ".." in cleaned else cleaned


def _collect_path_parts(node: Node, parts: list[str]) -> None:
    match node.type:
        case cs.TS_IDENTIFIER | cs.TS_TYPE_IDENTIFIER:
            if part := safe_decode_text(node):
                parts.append(part)
        case cs.TS_SCOPED_IDENTIFIER | cs.TS_RS_SCOPED_TYPE_IDENTIFIER:
            for child in node.children:
                if child.type != cs.SEPARATOR_DOUBLE_COLON:
                    _collect_path_parts(child, parts)
        case cs.TS_RS_CRATE | cs.KEYWORD_SUPER | cs.KEYWORD_SELF:
            if part := safe_decode_text(node):
                parts.append(part)


def _extract_path_from_node(node: Node) -> str:
    match node.type:
        case cs.TS_IDENTIFIER | cs.TS_TYPE_IDENTIFIER:
            return safe_decode_text(node) or ""
        case cs.TS_SCOPED_IDENTIFIER | cs.TS_RS_SCOPED_TYPE_IDENTIFIER:
            parts: list[str] = []
            _collect_path_parts(node, parts)
            return cs.SEPARATOR_DOUBLE_COLON.join(parts)
        case cs.TS_RS_CRATE | cs.KEYWORD_SUPER | cs.KEYWORD_SELF:
            return safe_decode_text(node) or ""
        case _:
            return ""


def _process_use_tree(node: Node, base_path: str, imports: dict[str, str]) -> None:
    match node.type:
        case cs.TS_IDENTIFIER | cs.TS_TYPE_IDENTIFIER:
            if name := safe_decode_text(node):
                imports[name] = _join_use_path(base_path, name)

        case cs.TS_SCOPED_IDENTIFIER | cs.TS_RS_SCOPED_TYPE_IDENTIFIER:
            # Inside a brace list the scoped path is RELATIVE to the
            # list's base (`use crate::flags::{hiargs::HiArgs}` names
            # crate::flags::hiargs::HiArgs); stored bare it can never be
            # followed, and every consumer of the re-export silently
            # loses resolution (ripgrep's HiArgs surface, issue #1039).
            if path := _extract_path_from_node(node):
                full_path = _join_use_path(base_path, path)
                imports[full_path.split(cs.SEPARATOR_DOUBLE_COLON)[-1]] = full_path

        case "use_as_clause":
            _process_use_as_clause(node, base_path, imports)

        case "use_wildcard":
            _process_use_wildcard(node, base_path, imports)

        case cs.TS_RS_USE_LIST:
            for child in node.children:
                if child.type not in cs.RS_USE_LIST_DELIMITERS:
                    _process_use_tree(child, base_path, imports)

        case "scoped_use_list":
            _process_scoped_use_list(node, base_path, imports)

        case cs.KEYWORD_SELF:
            _process_use_self(base_path, imports)

        case _:
            for child in node.children:
                _process_use_tree(child, base_path, imports)


def _join_use_path(base_path: str, path: str) -> str:
    return f"{base_path}{cs.SEPARATOR_DOUBLE_COLON}{path}" if base_path else path


def _process_use_self(base_path: str, imports: dict[str, str]) -> None:
    # `use std::io::{self, Write}` imports the base path ITSELF, in scope
    # under its own last segment (`io`), which is the name every later
    # `io::...` spelling in the file is written against. Keyed on the keyword
    # the binding is unreachable, the real name is absent, and those
    # spellings resolve by trie luck instead (issue #1054).
    if not base_path:
        return
    name = base_path.rsplit(cs.SEPARATOR_DOUBLE_COLON, maxsplit=1)[-1]
    # A relative base (`use super::{self, x}`) leaves a keyword where the name
    # would be, and rustc rejects that spelling outright ("imports need to be
    # explicitly named"), so there is no binding to record.
    if name not in cs.RS_PATH_KEYWORDS:
        # Marked weak: the name comes from the path rather than the source,
        # and it must not evict a name another `use` bound in the other
        # namespace (see the constant).
        imports[f"{cs.RS_SELF_MODULE_PREFIX}{name}"] = base_path


def _process_use_as_clause(node: Node, base_path: str, imports: dict[str, str]) -> None:
    original_path = ""
    alias_name = ""

    children = [c for c in node.children if c.type != "as"]
    if len(children) == 2:
        path_node, alias_node = children

        if path_node.type == cs.KEYWORD_SELF:
            original_path = base_path or cs.KEYWORD_SELF
        else:
            original_path = _extract_path_from_node(path_node)
            if base_path and original_path:
                original_path = f"{base_path}{cs.SEPARATOR_DOUBLE_COLON}{original_path}"
            elif base_path:
                original_path = base_path

        alias_name = safe_decode_text(alias_node) or ""

    if alias_name and original_path:
        imports[alias_name] = original_path


def _process_use_wildcard(node: Node, base_path: str, imports: dict[str, str]) -> None:
    if wildcard_base := next(
        (
            _extract_path_from_node(child)
            for child in node.children
            if child.type != cs.RS_WILDCARD_PREFIX
        ),
        "",
    ):
        # Same base-path rule as scoped identifiers: inside a brace list
        # the glob's path is relative (`use crate::flags::{hiargs::*}`
        # globs crate::flags::hiargs), so the list's base joins it.
        if base_path:
            wildcard_base = f"{base_path}{cs.SEPARATOR_DOUBLE_COLON}{wildcard_base}"
        wildcard_key = f"{cs.RS_WILDCARD_PREFIX}{wildcard_base}"
        imports[wildcard_key] = wildcard_base
    elif base_path:
        wildcard_key = f"{cs.RS_WILDCARD_PREFIX}{base_path}"
        imports[wildcard_key] = base_path


def _process_scoped_use_list(
    node: Node, base_path: str, imports: dict[str, str]
) -> None:
    new_base_path = ""

    for child in node.children:
        match child.type:
            case (
                cs.TS_IDENTIFIER
                | cs.TS_SCOPED_IDENTIFIER
                | cs.TS_RS_CRATE
                | cs.KEYWORD_SUPER
                | cs.KEYWORD_SELF
            ):
                new_base_path = _extract_path_from_node(child)
            case cs.TS_RS_USE_LIST:
                final_base = (
                    f"{base_path}{cs.SEPARATOR_DOUBLE_COLON}{new_base_path}"
                    if base_path
                    else new_base_path
                )
                _process_use_tree(child, final_base, imports)


def _impl_field_type_name(impl_node: Node, field: str) -> str | None:
    for i in range(impl_node.child_count):
        if impl_node.field_name_for_child(i) != field:
            continue
        type_node = impl_node.child(i)
        if type_node is None:
            continue
        found, name = _impl_type_node_name(type_node)
        if found:
            return name
    return None


def _impl_type_node_name(type_node: Node) -> tuple[bool, str | None]:
    # (decided, name) for one impl target/trait type node; not decided means
    # the node carries no name here and the caller keeps scanning.
    match type_node.type:
        case cs.TS_RS_REFERENCE_TYPE | cs.TS_RS_POINTER_TYPE | cs.TS_GENERIC_TYPE:
            # `impl Serializer for &'a mut Ser` is on `Ser`: the reference only
            # changes how `self` is held. Skipping it dropped every method of
            # serde's Serializer/Deserializer impls (issue #3175).
            inner = type_node.child_by_field_name(cs.FIELD_TYPE)
            return _impl_type_node_name(inner) if inner is not None else (False, None)
        case cs.TS_TYPE_IDENTIFIER | cs.TS_RS_PRIMITIVE_TYPE:
            return True, safe_decode_text(type_node)
        case cs.TS_RS_ARRAY_TYPE | cs.TS_RS_TUPLE_TYPE:
            return True, _aggregate_impl_name(type_node)
        case cs.TS_RS_SCOPED_TYPE_IDENTIFIER:
            name = next(
                (
                    decoded
                    for c in type_node.children
                    if c.type == cs.TS_TYPE_IDENTIFIER
                    and (decoded := safe_decode_text(c))
                ),
                None,
            )
            return name is not None, name
    return False, None


def extract_return_type_name(func_node: Node, impl_target: str | None) -> str | None:
    # Bare name of a Rust fn's return type, for chained-call and `let x =
    # Type::assoc()` resolution: `Self` -> the impl target, `Result<T>`/`Option<T>`
    # -> their inner `T` (what a `?`/`.unwrap()` yields), a scoped type -> its last
    # segment unless that would confuse a conversion with a return of Self.
    return_type = func_node.child_by_field_name(cs.FIELD_RETURN_TYPE)
    if return_type is None:
        return None
    return _rust_return_type_name(return_type, impl_target)


def return_type_name_from_annotation(
    parser: Parser, annotation: str, impl_target: str | None
) -> str | None:
    # `extract_return_type_name` for a fn known only by the annotation text the
    # graph persisted (an unchanged file on an incremental run): re-parsed in a
    # stub fn, the text yields the same node, so `Self`, `Result<T>` and `&T`
    # reduce exactly as they did when the file itself was parsed.
    stub = f"fn stub() -> {annotation} {{}}"
    root = parser.parse(stub.encode(cs.ENCODING_UTF8)).root_node
    func_node = next(
        (c for c in root.named_children if c.type == cs.TS_RS_FUNCTION_ITEM), None
    )
    if func_node is None:
        return None
    return extract_return_type_name(func_node, impl_target)


def tuple_group_inner(node: Node) -> Node | None:
    # The single grouped type inside a tuple_type, or None for a real tuple.
    # Grouping parens (`&(dyn Svc + Send)`) have one typed child and NO comma; a
    # 1-ary tuple `(T,)` also has one typed child, so the comma, not the child
    # count, separates the two.
    if any(c.type == cs.CHAR_COMMA for c in node.children):
        return None
    inners = [c for c in node.children if c.type in cs.RS_RETURN_TYPE_NODE_TYPES]
    return inners[0] if len(inners) == 1 else None


def _rust_return_type_name(node: Node, impl_target: str | None) -> str | None:
    match node.type:
        case cs.TS_TYPE_IDENTIFIER | cs.TS_RS_PRIMITIVE_TYPE:
            name = safe_decode_text(node)
            return impl_target if name == cs.RS_SELF_TYPE else name
        case cs.TS_GENERIC_TYPE:
            return _rust_generic_type_name(node, impl_target)
        case cs.TS_RS_SCOPED_TYPE_IDENTIFIER:
            name = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
            written = safe_decode_text(node)
            # A path of modules says which of several same-named types it is;
            # `Self::Output` or `T::Item` is no path to a type of the graph.
            if (impl_target and name == impl_target) or (
                written and written[0].islower()
            ):
                return written
            return name
        case cs.TS_RS_TUPLE_TYPE:
            inner = tuple_group_inner(node)
            return _rust_return_type_name(inner, impl_target) if inner else None
        case _:
            # reference_type (`&Frame`) / pointer_type / dyn / impl / bounded:
            # descend to the first typed child (a bounded type's first bound
            # is the principal trait; the rest are auto-trait markers).
            for child in node.children:
                if child.type in cs.RS_RETURN_TYPE_NODE_TYPES:
                    return _rust_return_type_name(child, impl_target)
            return None


def _rust_generic_type_name(node: Node, impl_target: str | None) -> str | None:
    outer = node.child_by_field_name(cs.FIELD_TYPE)
    written = _rust_return_type_name(outer, impl_target) if outer else None
    # `std::io::Result<T>` wraps as `Result<T>` does.
    outer_name = written.rpartition(cs.SEPARATOR_DOUBLE_COLON)[2] if written else None
    if (
        outer_name not in cs.RS_RETURN_STRIP_WRAPPERS
        and outer_name not in cs.RS_GUARD_WRAPPERS
    ):
        return written
    # Result<T>/Option<T>/Arc<T>: the useful type is the inner argument.
    args = node.child_by_field_name(cs.TS_RS_TYPE_ARGUMENTS)
    if args is None:
        return outer_name
    inner = next(
        (c for c in args.children if c.type in cs.RS_RETURN_TYPE_NODE_TYPES), None
    )
    result = _rust_return_type_name(inner, impl_target) if inner else outer_name
    if result and outer_name in cs.RS_GUARD_WRAPPERS:
        return f"{outer_name}<{result}>"
    return result


def _aggregate_impl_name(node: Node) -> str | None:
    # An impl on [T; N] or (T,) needs its own caller for T::item in its
    # methods, distinct from T's. A slice has no fixed length.
    if node.type == cs.TS_RS_ARRAY_TYPE and not node.child_by_field_name("length"):
        return None
    if text := safe_decode_text(node):
        return cs.CHAR_SPACE.join(text.split())
    return None


def extract_impl_target(impl_node: Node) -> str | None:
    if impl_node.type != cs.TS_IMPL_ITEM:
        return None
    return _impl_field_type_name(impl_node, cs.FIELD_TYPE)


def extract_impl_target_path(impl_node: Node) -> str | None:
    """The impl block's self type as written, generics, references and raw
    pointers peeled: `std::string::String`, `crate::shadow::String`,
    `String`, `u8`. Its first segment is what decides which type the block
    is on."""
    if impl_node.type != cs.TS_IMPL_ITEM:
        return None
    return _written_type(impl_node.child_by_field_name(cs.FIELD_TYPE))


def _written_type(type_node: Node | None) -> str | None:
    while type_node is not None and type_node.type in (
        cs.TS_GENERIC_TYPE,
        cs.TS_RS_REFERENCE_TYPE,
        cs.TS_RS_POINTER_TYPE,
    ):
        type_node = type_node.child_by_field_name(cs.FIELD_TYPE)
    if type_node and type_node.type in (cs.TS_RS_ARRAY_TYPE, cs.TS_RS_TUPLE_TYPE):
        return _aggregate_impl_name(type_node)
    if type_node is None or type_node.type not in (
        cs.TS_TYPE_IDENTIFIER,
        cs.TS_RS_SCOPED_TYPE_IDENTIFIER,
        cs.TS_RS_PRIMITIVE_TYPE,
    ):
        return None
    return safe_decode_text(type_node) or None


def associated_call(node: Node, call_name: str) -> tuple[str, str | None, str] | None:
    """The type, optional trait and item of T::m or <Type as Trait>::m."""
    if node.type == cs.TS_IDENTIFIER:
        return _macro_associated_call(call_name)
    callee = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
    if callee and callee.type == cs.TS_GENERIC_FUNCTION:
        callee = callee.child_by_field_name(cs.TS_FIELD_FUNCTION)
    if callee is None or callee.type != cs.TS_SCOPED_IDENTIFIER:
        return None
    path = callee.child_by_field_name(cs.TS_RS_FIELD_PATH)
    item = safe_decode_text(callee.child_by_field_name(cs.FIELD_NAME))
    if path and path.type == "bracketed_type":
        path = next(iter(path.named_children), None)
    if path is None or not item:
        return None
    if trait := path.child_by_field_name(cs.FIELD_ALIAS):
        owner = _written_type(path.child_by_field_name(cs.FIELD_TYPE))
        return owner or "", _written_type(trait) or "", item
    if path.type not in (cs.TS_IDENTIFIER, cs.TS_TYPE_IDENTIFIER):
        return None
    name = safe_decode_text(path)
    return (name, None, item) if name and name != cs.RS_SELF_TYPE else None


def _macro_associated_call(call_name: str) -> tuple[str, str | None, str] | None:
    # Inside a macro the callee comes from the reconstructed token path.
    head, _, leaf = call_name.partition(cs.SEPARATOR_DOUBLE_COLON)
    if head == cs.RS_SELF_TYPE or not (head.isidentifier() and leaf.isidentifier()):
        return None
    return head, None, leaf


def _is_mutable_place(node: Node) -> bool:
    """Whether what `node` names is written to, or borrowed by `&mut`."""
    parent = node.parent
    while parent is not None and (
        parent.type in (cs.TS_PARENTHESIZED_EXPRESSION, cs.TS_RS_FIELD_EXPRESSION)
        or (parent.type == cs.TS_RS_INDEX_EXPRESSION and node == parent.named_child(0))
    ):
        # `values[0].total = 1` writes through the indexed value.
        node, parent = parent, parent.parent
    if parent is None:
        return False
    if parent.type == cs.TS_RS_REFERENCE_EXPRESSION:
        return any(c.type == cs.TS_RS_MUTABLE_SPECIFIER for c in parent.children)
    return (
        parent.type in (cs.TS_ASSIGNMENT_EXPRESSION, cs.TS_RS_COMPOUND_ASSIGNMENT)
        and parent.child_by_field_name(cs.FIELD_LEFT) == node
    )


def operator_receiver(node: Node) -> tuple[str, str, str] | None:
    """A simple value operand and the std::ops trait and method it selects."""
    if node.type in (cs.TS_RS_INDEX_EXPRESSION, cs.TS_RS_UNARY_EXPRESSION):
        operand = next(
            (c for c in node.named_children if c.type != cs.TS_COMMENT), None
        )
    else:
        operand = node.child_by_field_name(cs.FIELD_LEFT)
    while operand and (
        operand.type == cs.TS_PARENTHESIZED_EXPRESSION
        or (
            operand.type == cs.TS_RS_UNARY_EXPRESSION
            and safe_decode_text(operand.child(0)) == cs.RS_DEREFERENCE
        )
    ):
        operand = next(iter(operand.named_children), None)
    if not operand or operand.type not in (cs.TS_IDENTIFIER, cs.TS_RS_SELF):
        return None
    name = safe_decode_text(operand)
    trait = _operator_trait(node)
    return (name, *trait) if name and trait else None


def _operator_trait(node: Node) -> tuple[str, str] | None:
    if node.type == cs.TS_RS_INDEX_EXPRESSION:
        return cs.RS_INDEX_MUT_TRAIT if _is_mutable_place(node) else cs.RS_INDEX_TRAIT
    token = node.child_by_field_name(cs.FIELD_OPERATOR) or next(
        (c for c in node.children if not c.is_named), None
    )
    symbol = safe_decode_text(token) or ""
    match node.type:
        case cs.TS_RS_UNARY_EXPRESSION:
            return cs.RS_UNARY_OPERATOR_TRAITS.get(symbol)
        case cs.TS_RS_COMPOUND_ASSIGNMENT:
            return cs.RS_ASSIGN_OPERATOR_TRAITS.get(symbol)
    return cs.RS_OPERATOR_TRAITS.get(symbol)


def extract_impl_trait(impl_node: Node) -> str | None:
    # The `trait` field of `impl Trait for Type` -> the implemented trait's
    # simple name (a trait impl means Type IMPLEMENTS Trait).
    if impl_node.type != cs.TS_IMPL_ITEM:
        return None
    if name := _impl_field_type_name(impl_node, cs.FIELD_TRAIT):
        return name
    # A generic wrapping a SCOPED path (`std::ops::Add<u32>`) is the one
    # trait spelling the field walk reads no name off, and the whole block
    # then read as no trait impl at all: no IMPLEMENTS edge, no implementer,
    # no override for its methods. The written path's last segment is the
    # simple name (issue #1080).
    path = extract_impl_trait_path(impl_node)
    return path.rsplit(cs.SEPARATOR_DOUBLE_COLON, 1)[-1] if path else None


def aggregate_impl_parameters(impl_node: Node) -> frozenset[str]:
    """The parameters of an impl on an array or a tuple: `N` and `T` in
    `impl<const N: usize, T> Value for [T; N]`."""
    target = impl_node.child_by_field_name(cs.FIELD_TYPE)
    params = impl_node.child_by_field_name(cs.TS_RS_TYPE_PARAMETERS)
    if (
        target is None
        or params is None
        or target.type not in (cs.TS_RS_ARRAY_TYPE, cs.TS_RS_TUPLE_TYPE)
    ):
        return frozenset()
    names = (
        safe_decode_text(param.child_by_field_name(cs.FIELD_NAME))
        for param in params.named_children
        if param.type != cs.TS_RS_LIFETIME_PARAMETER
    )
    return frozenset(filter(None, names))


def type_tokens(written: str) -> list[str]:
    """The names, numbers and punctuation of a written type, lifetimes aside."""
    return [token for token in _TYPE_TOKEN.findall(written) if token[0] != "'"]


def aggregate_matches(
    impl: Sequence[str], written: Sequence[str], parameters: frozenset[str]
) -> bool:
    """Whether `written` is the impl's type for some choice of its parameters."""
    bound: dict[str, Sequence[str]] = {}
    at = 0
    for token in impl:
        end = at + 1
        if token in parameters:
            depth = 0
            end = at
            while end < len(written) and (depth or written[end] not in ",;)]>"):
                depth += (written[end] in "([<") - (written[end] in ")]>")
                end += 1
            if end == at or bound.setdefault(token, written[at:end]) != written[at:end]:
                return False
        elif at == len(written) or written[at] != token:
            return False
        at = end
    return at == len(written)


def borrowed_trait_argument(impl_node: Node) -> bool:
    # An impl of Add<&T> can coexist with Add (the default is Self).
    trait = impl_node.child_by_field_name(cs.FIELD_TRAIT)
    args = trait.child_by_field_name(cs.TS_RS_TYPE_ARGUMENTS) if trait else None
    if args is None:
        return False
    first = next((n for n in args.named_children if n.type != cs.TS_COMMENT), None)
    return first is not None and first.type == cs.TS_RS_REFERENCE_TYPE


def extract_impl_trait_path(impl_node: Node) -> str | None:
    # The trait AS WRITTEN (`std::io::Read`, `serde::de::Visitor`), which the
    # simple name discards. Only the written head says which crate speaks for
    # the trait, and that decides whether its dispatch is external (#1048).
    if impl_node.type != cs.TS_IMPL_ITEM:
        return None
    for i in range(impl_node.child_count):
        if impl_node.field_name_for_child(i) != cs.FIELD_TRAIT:
            continue
        if (trait_node := impl_node.child(i)) is None:
            continue
        if (text := safe_decode_text(trait_node)) is None:
            continue
        # Type arguments (`FromIterator<u8>`) belong to the instantiation,
        # not the path.
        return text.split(cs.CHAR_ANGLE_OPEN, 1)[0].strip()
    return None


def extract_use_imports(use_node: Node) -> dict[str, str]:
    if use_node.type == cs.TS_RS_EXTERN_CRATE_DECLARATION:
        name = safe_decode_text(use_node.child_by_field_name(cs.FIELD_NAME))
        alias = safe_decode_text(use_node.child_by_field_name(cs.FIELD_ALIAS))
        if name and name != cs.KEYWORD_SELF:
            return {alias or name: name}
        return {}
    if use_node.type != cs.TS_USE_DECLARATION:
        return {}

    imports: dict[str, str] = {}

    argument_node = use_node.child_by_field_name("argument")
    if argument_node:
        _process_use_tree(argument_node, "", imports)

    return imports


def assigned_function_path(node: Node) -> Node | None:
    if node.type in (cs.TS_RS_LET_DECLARATION, cs.TS_RS_FIELD_INITIALIZER):
        value = node.child_by_field_name(cs.FIELD_VALUE)
    elif node.type == cs.TS_ASSIGNMENT_EXPRESSION:
        value = node.child_by_field_name(cs.FIELD_RIGHT)
    else:
        return None
    if value is not None and value.type == cs.TS_GENERIC_FUNCTION:
        value = value.child_by_field_name(cs.FIELD_FUNCTION)
    return (
        value
        if value is not None
        and value.type in (cs.TS_IDENTIFIER, cs.TS_SCOPED_IDENTIFIER)
        else None
    )


def _pattern_binds(pattern: Node | None, name: str) -> bool:
    pending = [pattern] if pattern is not None else []
    while pending:
        node = pending.pop()
        if node.type in (cs.TS_IDENTIFIER, cs.TS_RS_SHORTHAND_FIELD_IDENTIFIER):
            if safe_decode_text(node) == name:
                return True
        else:
            pending.extend(node.named_children)
    return False


def _control_pattern_binds(parent: Node, child: Node, name: str) -> bool:
    if parent.type == cs.TS_RS_FOR_EXPRESSION:
        return child == parent.child_by_field_name(cs.FIELD_BODY) and _pattern_binds(
            parent.child_by_field_name(cs.TS_FIELD_PATTERN), name
        )
    if parent.type not in (cs.TS_RS_IF_EXPRESSION, cs.TS_RS_WHILE_EXPRESSION):
        return False
    # Pattern variables are bound only in the successful branch, never
    # in the expression being matched or in the else block.
    body = (
        cs.TS_FIELD_CONSEQUENCE
        if parent.type == cs.TS_RS_IF_EXPRESSION
        else cs.FIELD_BODY
    )
    condition = parent.child_by_field_name(cs.TS_FIELD_CONDITION)
    if child != parent.child_by_field_name(body) or condition is None:
        return False
    parts = (
        condition.named_children
        if condition.type == cs.TS_RS_LET_CHAIN
        else [condition]
    )
    return any(
        part.type == cs.TS_RS_LET_CONDITION
        and _pattern_binds(part.child_by_field_name(cs.TS_FIELD_PATTERN), name)
        for part in parts
    )


def path_is_local(site: Node, name: str) -> bool:
    """A local can hide a bare fn item, but only after its initializer."""
    return local_binder(site, name) is not None


def local_binder(site: Node, name: str) -> Node | None:
    """The `let`, parameter or pattern scope that binds `name` at `site`."""
    if site.type != cs.TS_IDENTIFIER:
        return None
    child = site
    while (parent := child.parent) is not None:
        if binder := _binder_in(parent, child, name):
            return binder
        if parent.type == cs.TS_RS_FUNCTION_ITEM:
            break
        child = parent
    return None


def _binder_in(parent: Node, child: Node, name: str) -> Node | None:
    """What binds `name` in `parent` for the code in its `child`."""
    if _control_pattern_binds(parent, child, name):
        return parent
    match parent.type:
        case cs.TS_RS_BLOCK:
            return _earlier_let(child, name)
        case cs.TS_RS_MATCH_ARM:
            pattern = parent.child_by_field_name(cs.TS_FIELD_PATTERN)
            return parent if _pattern_binds(pattern, name) else None
        case cs.TS_RS_FUNCTION_ITEM | cs.TS_RS_CLOSURE_EXPRESSION:
            return _binding_parameter(parent, name)
    return None


def _earlier_let(statement: Node, name: str) -> Node | None:
    sibling = statement.prev_named_sibling
    while sibling is not None:
        if sibling.type == cs.TS_RS_LET_DECLARATION and _pattern_binds(
            sibling.child_by_field_name(cs.TS_FIELD_PATTERN), name
        ):
            return sibling
        sibling = sibling.prev_named_sibling
    return None


def _binding_parameter(function: Node, name: str) -> Node | None:
    params = function.child_by_field_name(cs.KEY_PARAMETERS)
    return next(
        (
            p
            for p in (params.named_children if params else ())
            if _pattern_binds(p.child_by_field_name(cs.TS_FIELD_PATTERN) or p, name)
        ),
        None,
    )


def is_borrowed(value: Node | None) -> bool | None:
    """Whether an operand is a reference; None where the source does not say."""
    while value is not None and value.type == cs.TS_PARENTHESIZED_EXPRESSION:
        value = next(iter(value.named_children), None)
    if value is None:
        return None
    if value.type in (cs.TS_RS_REFERENCE_EXPRESSION, cs.TS_RS_STRUCT_EXPRESSION):
        return value.type == cs.TS_RS_REFERENCE_EXPRESSION
    if value.type == cs.TS_RS_CALL_EXPRESSION:
        # `Total(1)` builds a value; what another function gives is not known.
        built = safe_decode_text(value.child_by_field_name(cs.FIELD_FUNCTION)) or ""
        name = built.rpartition(cs.SEPARATOR_DOUBLE_COLON)[2]
        return False if name[:1].isupper() else None
    binder = local_binder(value, safe_decode_text(value) or "")
    # A pattern that takes a value apart changes what its names borrow.
    if binder is None or binder.child_by_field_name(cs.TS_FIELD_PATTERN) is None:
        return None
    pattern = binder.child_by_field_name(cs.TS_FIELD_PATTERN)
    if pattern is None or pattern.type != cs.TS_IDENTIFIER:
        return None
    if declared := binder.child_by_field_name(cs.FIELD_TYPE):
        return _is_reference_type(declared)
    return is_borrowed(binder.child_by_field_name(cs.FIELD_VALUE))


def _is_reference_type(declared: Node) -> bool | None:
    if declared.type == cs.TS_RS_REFERENCE_TYPE:
        return True
    name = safe_decode_text(declared)
    scope = declared.parent
    while scope is not None and scope.type != cs.TS_RS_FUNCTION_ITEM:
        scope = scope.parent
    params = scope.child_by_field_name(cs.TS_RS_TYPE_PARAMETERS) if scope else None
    generic = params is not None and any(
        safe_decode_text(p.child_by_field_name(cs.FIELD_NAME)) == name
        for p in params.named_children
    )
    # A type parameter can stand for a reference.
    return None if generic else False


def rust_use_scope(node: Node) -> tuple[Node | None, list[str] | None, bool]:
    """Classify a `use` declaration's storage scope.

    Returns (fn_node, None, True) when the use sits directly in a
    function body: it keys on that function's REGISTERED qn, resolved by
    span after ingestion (never re-derived from source names, which
    diverge on qn collisions). Returns (None, parts, pure) when the
    nearest scope is a module chain, with parts mirroring the
    registered-qn path of the items inside it (mod names, impl targets,
    and class names, with functions contributing nothing; [] is file
    scope). Returns (block_node, None, True) when the use sits inside a
    const/static initializer block, wherever the item is declared (mod
    level, file level, or a class body): the use is scoped to its
    innermost enclosing block alone (E0425 outside it), no qn scope
    corresponds to the block, and any key would serve a REAL scope's
    readers, so it stores span-gated and answers only calls written
    inside the block. `pure` is False when a mod chain passes through a
    function or a const/static initializer: such a mod forges a qn
    namespace it does not own, so on a key collision the pure writer's
    map wins.
    """
    block_scoped, nearest = _rust_use_nearest_scope(node)
    if block_scoped:
        return nearest, None, True
    if nearest is None:
        return None, [], True
    if nearest.type == cs.TS_RS_FUNCTION_ITEM:
        return nearest, None, True
    if nearest.type != cs.TS_RS_MOD_ITEM:
        return None, None, True
    parts, pure = _rust_mod_chain_parts(node)
    return None, parts, pure


def _rust_use_nearest_scope(node: Node) -> tuple[bool, Node | None]:
    # (True, block) when the use is scoped to one block alone (a
    # const/static initializer, an inner fn block, or a class-body
    # expression); else (False, the nearest fn/class-like/mod scope or None).
    block = None
    current = node.parent
    while current and current.type != cs.TS_RS_SOURCE_FILE:
        if block is None and current.type == cs.TS_RS_BLOCK:
            block = current
        if current.type in (cs.TS_RS_CONST_ITEM, cs.TS_RS_STATIC_ITEM):
            return True, block
        if (
            current.type == cs.TS_RS_FUNCTION_ITEM
            or current.type in cs.FQN_RS_SCOPE_TYPES
        ):
            return (
                (True, block)
                if _rust_use_in_inner_block(current, block)
                else (False, current)
            )
        current = current.parent
    return False, None


def _rust_use_in_inner_block(scope: Node, block: Node | None) -> bool:
    if block is None:
        return False
    if scope.type == cs.TS_RS_FUNCTION_ITEM:
        # A use in an INNER block of the fn body is in scope for that block
        # alone (rustc-verified): store it span-gated like an
        # initializer-block use, never fn-wide.
        body = scope.child_by_field_name(cs.FIELD_BODY)
        if body is None or block.id != body.id:
            return True
    # An expression block in a class-body position (enum discriminant, array
    # length, const-generic default) is scoped to that block alone, exactly
    # like a const/static initializer: a class type has no qn a use could key
    # on, so store it span-gated instead of dropping it (#1016).
    return scope.type in cs.FQN_RS_SCOPE_TYPES


def _rust_mod_chain_parts(node: Node) -> tuple[list[str], bool]:
    parts: list[str] = []
    pure = True
    current = node.parent
    while current and current.type != cs.TS_RS_SOURCE_FILE:
        if current.type in (
            cs.TS_RS_FUNCTION_ITEM,
            cs.TS_RS_CONST_ITEM,
            cs.TS_RS_STATIC_ITEM,
        ):
            pure = False
        elif (segment := _rust_scope_segment(current)) is not None:
            parts.append(segment)
        current = current.parent
    parts.reverse()
    return parts, pure


def _rust_scope_segment(scope: Node) -> str | None:
    # The qn segment an impl block or class-like/mod scope contributes.
    if scope.type == cs.TS_IMPL_ITEM:
        return extract_impl_target(scope) or None
    if scope.type not in cs.FQN_RS_SCOPE_TYPES:
        return None
    name_node = scope.child_by_field_name(cs.FIELD_NAME)
    if name_node is None or name_node.text is None:
        return None
    return name_node.text.decode(cs.RS_ENCODING_UTF8)


def block_item_at(
    block_items: Iterable[tuple[int, int, dict[str, str]]],
    registry: FunctionRegistryTrieProtocol,
    name: str,
    call_point: int | None,
) -> str | None:
    """The item `name` binds to in the innermost block holding this site.

    Innermost wins: nested blocks may each declare the name, and only the
    tightest one is in scope where the site is written. Keyed by FILE, not by
    caller: a fn declared inside the block is inside the block, so its own
    body binds the block's items too.
    """
    if call_point is None:
        return None
    best: tuple[int, str] | None = None
    for start, end, items in block_items:
        item_qn = items.get(name)
        if item_qn is None or not (start <= call_point < end):
            continue
        if (best is None or end - start < best[0]) and item_qn in registry:
            best = (end - start, item_qn)
    return best[1] if best else None


def literal_receiver_types(receiver: str) -> frozenset[str] | None:
    """The primitive types a literal method-call receiver can have.

    None when `receiver` is not a literal at all. A literal's type is a
    primitive (or an array, which yields the empty set), so only an impl
    block on that primitive can hold the method it calls (issue #2543).
    """
    if cs.RS_BYTE_STRING_LITERAL.match(receiver):
        return frozenset()
    if cs.RS_STRING_LITERAL.match(receiver):
        return frozenset({cs.RS_STR_TYPE})
    if receiver.startswith("b'"):
        return frozenset({cs.RS_BYTE_TYPE})
    if receiver.startswith("'"):
        return frozenset({cs.RS_CHAR_TYPE})
    if receiver in cs.RS_BOOL_LITERALS:
        return frozenset({cs.RS_BOOL_TYPE})
    if receiver[:1].isdigit():
        if suffix := cs.RS_NUMERIC_SUFFIX.search(receiver):
            return frozenset({suffix.group()})
        return cs.RS_NUMERIC_TYPES
    return None


def is_body_local(node: Node) -> bool:
    """True when *node* sits directly in a function body or an initializer.

    Such an item is in scope for that body alone: no path from another module
    names it, so it owns none of the qn its enclosing module or impl target
    hands out (issue #1037). A type declared in the body is a different
    matter, and the walk stops there: an `impl` written in a method body is
    still the owner of the methods inside it, whatever encloses the impl.
    """
    current = node.parent
    while current is not None and current.type != cs.TS_RS_SOURCE_FILE:
        if current.type in cs.SPEC_RS_CLASS_TYPES:
            return False
        if current.type in cs.RS_BODY_LOCAL_CONTAINERS:
            return True
        current = current.parent
    return False


def use_visibility_path(node: Node) -> str | None:
    """The path a declaration's visibility is restricted to, None for `pub`.

    No modifier is private, `self`, as `pub(self)` and `pub(in self)` spell
    out; `pub(crate)`, `pub(super)` and `pub(in path)` name the module whose
    subtree sees the item.
    """
    modifier = next(
        (
            child
            for child in node.children
            if child.type == cs.TS_RS_VISIBILITY_MODIFIER
        ),
        None,
    )
    if modifier is None:
        return cs.KEYWORD_SELF
    restriction = [
        child
        for child in modifier.children
        if child.type not in cs.RS_VISIBILITY_SYNTAX_TOKENS
    ]
    return safe_decode_text(restriction[0]) if restriction else None


def function_visibility_props(node: Node) -> PropertyDict:
    """A fn's `rust_visibility`, the path its visibility is restricted to.

    Only a plain `pub` fn has none. A glob imports only what is visible
    where it is written, so the resolver needs the declared scope, which
    `is_exported` (plain `pub` or not) cannot tell apart: a `pub(crate)` fn
    is visible to its whole crate, a private one to its module alone. An
    `extern` block's declarations take visibility as a fn does. A
    `macro_rules!` macro is never an item of its module's path namespace
    (`#[macro_export]` places it at the crate root), so a glob of the module
    does not import it: it reads as private, seen by name only below it.
    """
    if node.type == cs.TS_RS_MACRO_DEFINITION:
        return {cs.KEY_RUST_VISIBILITY: cs.KEYWORD_SELF}
    if node.type not in cs.RS_VISIBILITY_FN_TYPES:
        return {}
    if (path := use_visibility_path(node)) is None:
        return {}
    return {cs.KEY_RUST_VISIBILITY: path}


def enclosing_mod_names(node: Node) -> frozenset[str]:
    """Names of `mod` items in scope at the node's own module level.

    A uniform-path use head binds any `mod` in scope before an extern
    crate, whether file-backed (`mod pool;`) or inline (`mod pool { }`),
    so callers gate crate-name rewriting on this set (issue #1033). The
    walk stops at the first module boundary: a parent module's items,
    including the enclosing mod's OWN name, are not in scope inside it
    (rustc binds `use util::x;` within `mod util { }` to the crate).
    """
    names: set[str] = set()
    current = node.parent
    while current is not None:
        for sibling in current.named_children:
            if (
                sibling.type == cs.TS_RS_MOD_ITEM
                and (name_node := sibling.child_by_field_name(cs.FIELD_NAME))
                is not None
                and (text := name_node.text) is not None
            ):
                names.add(text.decode(cs.RS_ENCODING_UTF8))
        if current.type == cs.TS_RS_SOURCE_FILE or (
            current.parent is not None and current.parent.type == cs.TS_RS_MOD_ITEM
        ):
            break
        current = current.parent
    return frozenset(names)


def rust_block_scope_holes(
    block: Node,
) -> tuple[
    list[tuple[int, int]],
    list[tuple[int, int]],
    list[tuple[int, int, dict[str, tuple[int, int]]]],
]:
    """Byte spans of the scope-forming items nested inside a block.

    A use declared in a const/static initializer block reaches code in
    the block itself and in nested closures, but a nested `mod` is a
    hard name-resolution boundary (its members never see the block's
    use), and a nested `fn` is an inner scope whose OWN body uses win
    before the block's (though it inherits the block's use when it has
    none). Returns (mod spans, fn spans, item scopes): every PLAIN
    block in the subtree is an item scope in Rust (a fn body, a let or
    const initializer, an if/match/loop body alike), so each nested
    block declaring function items as DIRECT children is recorded with
    those items by name and span, and a call inside it naming one binds
    that local item,
    never the initializer block's use (rustc-verified; items deeper
    inside are invisible at that block's level, and methods in impl or
    trait bodies are not bare names at all). The walk descends
    everywhere since a mod nested inside a fn still needs its boundary
    recorded.
    """
    mod_holes: list[tuple[int, int]] = []
    fn_holes: list[tuple[int, int]] = []
    item_scopes: list[tuple[int, int, dict[str, tuple[int, int]]]] = []
    stack = list(block.children)
    while stack:
        current = stack.pop()
        if current.type == cs.TS_RS_MOD_ITEM:
            mod_holes.append((current.start_byte, current.end_byte))
        elif current.type == cs.TS_RS_FUNCTION_ITEM:
            fn_holes.append((current.start_byte, current.end_byte))
        elif current.type == cs.TS_RS_BLOCK and (
            items := _rust_direct_block_items(current)
        ):
            item_scopes.append((current.start_byte, current.end_byte, items))
        stack.extend(current.children)
    return mod_holes, fn_holes, item_scopes


def rust_block_item_scopes(
    root: Node,
) -> list[tuple[int, int, dict[str, tuple[int, int]]]]:
    """Every plain block in the file that declares function items directly.

    A block item is in scope for the block alone, yet it registers flat in
    the enclosing module beside the module's own items, so the span is the
    only thing that says which calls may reach it (issue #1061).
    """
    scopes: list[tuple[int, int, dict[str, tuple[int, int]]]] = []
    stack = [root]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_RS_BLOCK and (
            items := _rust_direct_block_items(current)
        ):
            scopes.append((current.start_byte, current.end_byte, items))
        stack.extend(current.children)
    return scopes


def _rust_direct_block_items(block_node: Node) -> dict[str, tuple[int, int]]:
    """Function items declared directly in a block, by name and span key.

    The span (1-based line, column) is the item's identity: a block item
    and a same-named item at module level register flat in one module, so
    only the span tells a caller which of them a call in the block binds.
    """
    items: dict[str, tuple[int, int]] = {}
    for child in block_node.children:
        if (
            child.type == cs.TS_RS_FUNCTION_ITEM
            and (name_node := child.child_by_field_name(cs.FIELD_NAME))
            and (text := name_node.text) is not None
        ):
            items[text.decode(cs.RS_ENCODING_UTF8)] = (
                child.start_point[0] + 1,
                child.start_point[1],
            )
    return items


def enclosing_mod_fn_spans(node: Node) -> list[tuple[int, int]]:
    """Spans of every fn declared in the mod block this use sits DIRECTLY in.

    A mod-level `use` applies mod-wide, so its imports must reach the
    functions declared there (through impl/trait blocks and nested fns)
    even when the mod's shared qn key is lost to a same-named twin. A use
    nested any deeper (a const/static initializer block or a fn body
    inside the mod) is scoped to that block by Rust and reaches no mod
    function, and a nested mod is its own scope and does not inherit the
    use, so descent stops at mod boundaries.
    """
    body = node.parent
    mod_node = body.parent if body is not None else None
    if body is None or mod_node is None or mod_node.type != cs.TS_RS_MOD_ITEM:
        return []
    spans: list[tuple[int, int]] = []
    stack = list(body.children)
    while stack:
        current = stack.pop()
        if current.type == cs.TS_RS_MOD_ITEM:
            continue
        if current.type == cs.TS_RS_FUNCTION_ITEM:
            spans.append((current.start_point[0] + 1, current.start_point[1]))
        stack.extend(current.children)
    return spans


def record_effective_module(
    store: dict[str, str],
    qn: str,
    node: Node,
    module_qn: str | None,
    language: cs.SupportedLanguage | None,
) -> None:
    """Record the MODULE a Rust item is contained by, keyed by its registered qn.

    `super::`/`self::` count from the innermost enclosing `mod`, which an impl
    block is NOT, and qn space cannot tell the two apart: an inline mod and an
    impl target are both a bare segment, and an impl target the graph never
    registers (`impl Serialize for Vec<u8>`) is indistinguishable from a mod by
    lookup alone. Guessing wrong climbs one level too few and mints a WRONG
    edge, which revives dead code, so the answer is taken from the AST here --
    the same walk that builds the qn -- rather than re-derived at resolve time
    (issue #1086).
    """
    if language != cs.SupportedLanguage.RUST or module_qn is None:
        # No module to count from: recording the mod chain alone would key a
        # relative fragment the resolver would read as an absolute qn.
        return
    mod_parts = build_module_path(node)
    store[qn] = (
        module_qn + cs.SEPARATOR_DOT + cs.SEPARATOR_DOT.join(mod_parts)
        if mod_parts
        else module_qn
    )


def _module_path_segment(
    node: Node, include_impl_targets: bool, class_types: Sequence[str]
) -> str | None:
    # The qn segment an enclosing item contributes: a `mod` name, an `impl`
    # target when requested, or a class-like item's name when requested.
    if node.type == cs.TS_RS_MOD_ITEM:
        return _declared_name_text(node)
    if node.type == cs.TS_IMPL_ITEM:
        return (extract_impl_target(node) or None) if include_impl_targets else None
    if node.type in class_types:
        return _declared_name_text(node)
    return None


def _declared_name_text(node: Node) -> str | None:
    name_node = node.child_by_field_name(cs.FIELD_NAME)
    if name_node is None or name_node.text is None:
        return None
    return name_node.text.decode(cs.RS_ENCODING_UTF8)


def build_module_path(
    node: Node,
    include_impl_targets: bool = False,
    include_classes: bool = False,
    class_node_types: Sequence[str] | None = None,
) -> list[str]:
    path_parts: list[str] = []
    current = node.parent

    class_types = (class_node_types or ()) if include_classes else ()
    while current and current.type != cs.TS_RS_SOURCE_FILE:
        segment = _module_path_segment(current, include_impl_targets, class_types)
        if segment is not None:
            path_parts.append(segment)
        current = current.parent

    path_parts.reverse()
    return path_parts


def in_attribute_arguments(token: Node) -> bool:
    """True when a token sits inside an attribute's `#[...]` arguments.

    tree-sitter-rust gives attribute arguments the same `token_tree` a macro
    body gets, so `skip(self)` in `#[instrument(skip(self))]` has the shape of
    a macro-internal call. Only the owner of the enclosing groups tells them
    apart (issue #2541).
    """
    group = token.parent
    while group is not None and group.type == cs.TS_RS_TOKEN_TREE:
        if _is_raw_attribute_group(group):
            return True
        group = group.parent
    return group is not None and group.type == "attribute"


def _is_raw_attribute_group(group: Node) -> bool:
    # A macro body (`macro_rules!` arm, `quote!`) does not parse the attributes
    # it carries: `#[cfg(not(test))]` there is a `#` token then a `[...]` group.
    first = group.child(0)
    if first is None or first.type != "[":
        return False
    marker = group.prev_sibling
    if marker is not None and marker.type == "!":
        marker = marker.prev_sibling
    return marker is not None and marker.type == "#"


# A path or a type in a pattern names what it matches, and binds nothing.
_PATTERN_PATH_TYPES = frozenset(
    {cs.TS_SCOPED_IDENTIFIER, cs.TS_RS_SCOPED_TYPE_IDENTIFIER}
)
_PATTERN_NAME_TYPES = frozenset({cs.TS_IDENTIFIER, cs.TS_RS_SHORTHAND_FIELD_IDENTIFIER})
# Whose pattern binds names for its own body alone, and the body's field.
_PATTERN_BODY_FIELDS = {
    cs.TS_RS_FOR_EXPRESSION: cs.FIELD_BODY,
    cs.TS_RS_MATCH_ARM: cs.FIELD_VALUE,
}
_CONDITION_BODY_FIELDS = {
    cs.TS_RS_IF_EXPRESSION: cs.FIELD_CONSEQUENCE,
    cs.TS_RS_WHILE_EXPRESSION: cs.FIELD_BODY,
}


def _pattern_names(pattern: Node | None) -> Iterator[str]:
    pending = [pattern] if pattern is not None else []
    while pending:
        part = pending.pop()
        if part.type in _PATTERN_NAME_TYPES:
            if name := safe_decode_text(part):
                yield name
        elif part.type not in _PATTERN_PATH_TYPES:
            # `Some(n) if ready(n)`: the guard reads names.
            apart = (
                part.child_by_field_name(cs.FIELD_TYPE),
                part.child_by_field_name(cs.TS_FIELD_CONDITION),
            )
            pending.extend(c for c in part.named_children if c not in apart)


def _parameter_names(function: Node) -> Iterator[str]:
    parameters = function.child_by_field_name(cs.FIELD_PARAMETERS)
    for param in parameters.named_children if parameters is not None else ():
        yield from _pattern_names(
            param.child_by_field_name(cs.FIELD_PATTERN)
            if param.type == cs.TS_RS_PARAMETER
            else param
        )


def _body_bindings(node: Node) -> Iterator[tuple[str, NameBinding]]:
    """What a function, a closure, a loop, a match arm or an `if let` binds
    for its body."""
    if node.type in (cs.TS_RS_FUNCTION_ITEM, cs.TS_RS_CLOSURE_EXPRESSION):
        body, names = node.child_by_field_name(cs.FIELD_BODY), _parameter_names(node)
        start = body.start_byte if body is not None else 0
    elif field := _PATTERN_BODY_FIELDS.get(node.type):
        body = node.child_by_field_name(field)
        pattern = node.child_by_field_name(cs.FIELD_PATTERN)
        names = _pattern_names(pattern)
        start = pattern.end_byte if pattern is not None else 0
        if node.type == cs.TS_RS_FOR_EXPRESSION and body is not None:
            start = body.start_byte
    elif field := _CONDITION_BODY_FIELDS.get(node.type):
        yield from _condition_bindings(node, node.child_by_field_name(field))
        return
    else:
        return
    if body is not None:
        yield from ((name, NameBinding(start, body.end_byte)) for name in names)


def _condition_bindings(
    node: Node, body: Node | None
) -> Iterator[tuple[str, NameBinding]]:
    condition = node.child_by_field_name(cs.TS_FIELD_CONDITION)
    if condition is None or body is None:
        return
    # `if let Some(f) = x && f()`: a name is there for the rest of the chain.
    lets = (
        condition.named_children
        if condition.type == cs.TS_RS_LET_CHAIN
        else [condition]
    )
    for part in lets:
        if part.type == cs.TS_RS_LET_CONDITION:
            for name in _pattern_names(part.child_by_field_name(cs.FIELD_PATTERN)):
                yield name, NameBinding(part.end_byte, body.end_byte)


def _block_functions(block: Node) -> Iterator[str]:
    # An item is in scope in all of its block, and hides an outer value.
    for item in block.named_children:
        if item.type == cs.TS_RS_FUNCTION_ITEM:
            if name := safe_decode_text(item.child_by_field_name(cs.FIELD_NAME)):
                yield name
        elif item.type == cs.TS_USE_DECLARATION:
            yield from extract_use_imports(item)


def callback_bindings(caller: Node) -> NameBindings:
    """What each local declaration in `caller` makes of the names it calls.

    An initializer still sees the outer binding. Closures capture it, but
    an inner fn item has its own environment and is scanned separately.
    """
    bindings: NameBindings = {}
    stack = [(caller, caller.end_byte)]
    while stack:
        node, end = stack.pop()
        if node.type == cs.TS_RS_FUNCTION_ITEM and node != caller:
            continue
        for name, binding in _body_bindings(node):
            bindings.setdefault(name, []).append(binding)
        if node.type == cs.TS_RS_BLOCK:
            end = node.end_byte
            for name in _block_functions(node):
                bindings.setdefault(name, []).append(
                    NameBinding(node.start_byte, end, is_value=False)
                )
        elif node.type == cs.TS_RS_LET_DECLARATION:
            for name in _pattern_names(node.child_by_field_name(cs.FIELD_PATTERN)):
                bindings.setdefault(name, []).append(NameBinding(node.end_byte, end))
        stack.extend((child, end) for child in node.named_children)
    return bindings


def _next_macro_token(token: Node) -> Node | None:
    # The token after `token` in a macro's stream, comments skipped.
    following = token.next_sibling
    while following is not None and following.type in cs.RS_COMMENT_TYPES:
        following = following.next_sibling
    return following


def _macro_turbofish_reaches_args(scope: Node) -> bool:
    """Whether the `::` after a macro-token identifier opens a turbofish call.

    `make::<u64>()` in a macro is the flat stream `make :: < u64 > ( )`, so
    the query's identifier-then-`(` shape missed it and every turbofish call
    inside `assert!`/`println!` lost its edge (issue #3212). An identifier
    followed by `::<` is a call only when the generic arguments close straight
    into an argument group; `a::<B>::c()` continues the path instead. A
    comment between them (`make::<u64> /* type */ ()`) is a token too.
    """
    depth = 0
    token = _next_macro_token(scope)
    while token is not None:
        depth += cs.RS_MACRO_ANGLE_DEPTH.get(token.type, 0)
        if depth <= 0:
            break
        token = _next_macro_token(token)
    if token is None or depth != 0 or (args := _next_macro_token(token)) is None:
        return False
    return _is_macro_argument_group(args)


def _is_macro_fn_declaration(ident: Node) -> bool:
    """Whether a macro token names the function it follows `fn` to declare."""
    previous = ident.prev_sibling
    while previous is not None and previous.type in cs.RS_COMMENT_TYPES:
        previous = previous.prev_sibling
    return previous is not None and previous.type == cs.TS_RS_KEYWORD_FN


def is_macro_call(ident: Node) -> bool:
    """Whether an identifier in a macro's token stream is a callee."""
    following = _next_macro_token(ident)
    if following is None or _is_macro_fn_declaration(ident):
        return False
    if following.type == cs.TS_RS_TOKEN_SCOPE:
        return _macro_turbofish_reaches_args(following)
    return _is_macro_argument_group(following)


def _is_macro_argument_group(token: Node) -> bool:
    return (
        token.type == cs.TS_RS_TOKEN_TREE
        and token.child_count > 0
        and token.children[0].type == cs.CHAR_PAREN_OPEN
    )
