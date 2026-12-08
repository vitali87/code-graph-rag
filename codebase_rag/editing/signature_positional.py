"""Shared helpers for positional-argument `change_signature` dialects (#1908).

TypeScript/TSX, Go and Rust share positional call-site binding, effect-order
checks, definition lookup and header rendering while keeping each grammar's
parameter syntax, receiver rules and body checks in its own module.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import product

from tree_sitter import Node

from .. import constants as cs
from .signature_bind import _order_matters, _text, _value_at_site
from .signature_spec import (
    LANGUAGES_ISSUE,
    ParamSpec,
    SignatureRefused,
    _Binding,
    _Header,
    _Source,
    _Unmapped,
)


def find_named_definition(
    root: Node,
    name: str,
    start: int,
    end: int,
    node_types: frozenset[str],
) -> Node | None:
    """First definition node in `node_types` named `name` starting in start..end."""
    wanted = name.encode(cs.ENCODING_UTF8)
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type in node_types and start <= node.start_point[0] + 1 <= end:
            ident = node.child_by_field_name(cs.FIELD_NAME)
            if ident is not None and ident.text == wanted:
                return node
        if node.start_point[0] < end and node.end_point[0] >= start - 1:
            stack.extend(reversed(node.children))
    return None


def first_node_of_type(root: Node, node_type: str) -> Node | None:
    """First descendant (including `root`) with `node.type == node_type`."""
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type == node_type:
            return node
        stack.extend(reversed(node.children))
    return None


def uses_in_signature_or_body(
    header: _Header,
    name: str,
    fields: Sequence[str],
    ident_types: frozenset[str],
    param_type_field: str = "type",
) -> bool:
    """Whether `header.function` mentions `name` in `fields` or parameter types."""
    for field in fields:
        part = header.function.child_by_field_name(field)
        if part is not None and has_identifier(part, name, ident_types):
            return True
    params = header.function.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return False
    return any(
        (type_node := child.child_by_field_name(param_type_field)) is not None
        and has_identifier(type_node, name, ident_types)
        for child in params.named_children
    )


def has_identifier(node: Node, name: str, ident_types: frozenset[str]) -> bool:
    """Whether `node` contains a descendant in `ident_types` spelling `name`."""
    wanted = name.encode(cs.ENCODING_UTF8)
    stack: list[Node] = [node]
    while stack:
        current = stack.pop()
        if current.type in ident_types and current.text == wanted:
            return True
        stack.extend(current.children)
    return False


def format_header_params(
    header: _Header, new: Sequence[ParamSpec], carried: set[str]
) -> str:
    """Render `(...)` preserving `header.receiver` and carried spellings."""
    own = {p.name: p for p in header.params}
    texts = [own[spec.name].text if spec.name in carried else spec.text for spec in new]
    if header.receiver is not None:
        texts = [header.receiver, *texts]
    return f"({cs.SEPARATOR_COMMA_SPACE.join(texts)})"


def refuse_positional_body_conflicts(
    headers: Sequence[_Header],
    old_names: Sequence[str],
    new: Sequence[ParamSpec],
    renamed: Sequence[tuple[str, str]],
    *,
    language_label: str,
    uses_fn: Callable[[_Header, str], bool],
    added_uses_fn: Callable[[_Header, str], bool] | None = None,
) -> None:
    """Refuse renames, still-used dropped parameters, and colliding new names."""
    for old, new_name in renamed:
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_RENAME.format(
                old=old,
                qn=headers[0].qn,
                new=new_name,
                language=language_label,
                issue=LANGUAGES_ISSUE,
            )
        )
    new_names = [spec.name for spec in new]
    dropped = [name for name in old_names if name not in new_names]
    added = [name for name in new_names if name not in old_names]
    check_added = added_uses_fn or uses_fn
    for header, name in product(headers, dropped):
        if uses_fn(header, name):
            raise SignatureRefused(
                cs.SIGNATURE_DIALECT_DROPPED_STILL_READ.format(name=name, qn=header.qn)
            )
    for header, name in product(headers, added):
        if check_added(header, name):
            raise SignatureRefused(
                cs.SIGNATURE_NEW_NAME_TAKEN.format(name=name, qn=header.qn)
            )


def bind_positional_arguments(
    args: Node,
    source: bytes,
    old: Sequence[ParamSpec],
    *,
    forbidden_types: frozenset[str],
    inert_types: frozenset[str],
) -> dict[int, _Binding]:
    """Bind positional arguments 1-to-1 to `old`, refusing spreads/comments."""
    children = args.named_children
    bound: dict[int, _Binding] = {}
    for position, child in enumerate(children):
        if child.type in forbidden_types:
            raise _Unmapped(
                cs.SIGNATURE_SITE_UNREADABLE.format(text=_text(child, source))
            )
        if position >= len(old):
            raise _Unmapped(
                cs.SIGNATURE_SITE_TOO_MANY.format(
                    given=len(children), declared=len(old)
                )
            )
        bound[position] = _Binding(
            _text(child, source),
            False,
            position,
            (child.start_byte, child.end_byte),
            child.type in inert_types,
        )
    return bound


def no_receiver(
    qn: str, label: str, specs: list[ParamSpec], node: Node, source: bytes
) -> str | None:
    """Receiver hook for dialects whose `this` is implicit outside parameters."""
    _ = qn, label, specs, node, source
    return None


def collect_typed_params(
    params: Node,
    source: bytes,
    qn: str,
    *,
    extract: Callable[[Node, bytes], tuple[str, str, bool] | None],
) -> list[ParamSpec]:
    """Parse typed parameter children with duplicate-name and unsupported guards."""
    specs: list[ParamSpec] = []
    for child in params.named_children:
        parsed = extract(child, source)
        if parsed is None:
            raise SignatureRefused(
                cs.SIGNATURE_JS_UNSUPPORTED_PARAMS.format(
                    qn=qn, text=_text(child, source)
                )
            )
        name, annotation, has_default = parsed
        if any(seen.name == name for seen in specs):
            raise SignatureRefused(
                cs.SIGNATURE_JS_DUPLICATE_PARAM.format(qn=qn, name=name)
            )
        specs.append(ParamSpec(name, _text(child, source), annotation, has_default))
    return specs


def site_argument_list(header: _Header, call: Node, source: bytes) -> Node:
    """Extract an `argument_list` child node from a call expression."""
    _ = header
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None or args.type != "argument_list":
        raise _Unmapped(
            cs.SIGNATURE_SITE_UNREADABLE.format(text=_text(args or call, source))
        )
    return args


def resolve_ordered_site_values(
    new: Sequence[ParamSpec],
    sources: Sequence[_Source | None],
    bound: Mapping[int, _Binding],
) -> list[tuple[str, _Binding | None] | None]:
    """Resolve call-site values in new parameter order, checking side-effect order."""
    values = [
        _value_at_site(spec, source, bound)
        for spec, source in zip(new, sources, strict=True)
    ]
    written = [found[1].position for found in values if found and found[1]]
    if _order_matters(values) and written != sorted(written):
        raise _Unmapped(
            cs.SIGNATURE_SITE_REORDERS_EFFECTS.format(
                text=cs.SEPARATOR_COMMA_SPACE.join(
                    found[0] for found in values if found
                )
            )
        )
    while values and values[-1] is None:
        values.pop()
    return values


def render_positional_arguments(
    new: Sequence[ParamSpec],
    sources: Sequence[_Source | None],
    bound: Mapping[int, _Binding],
    *,
    skipped_token: str | None = None,
) -> str:
    """Render a positional call argument list, checking side-effect order."""
    values = resolve_ordered_site_values(new, sources, bound)
    parts: list[str] = []
    for spec, found in zip(new[: len(values)], values, strict=True):
        if found is not None:
            parts.append(found[0])
        elif skipped_token is not None:
            parts.append(skipped_token)
        else:
            raise _Unmapped(cs.SIGNATURE_SITE_NO_VALUE.format(name=spec.name))
    return f"({cs.SEPARATOR_COMMA_SPACE.join(parts)})"


def render_plain_positional_arguments(
    new: Sequence[ParamSpec],
    sources: Sequence[_Source | None],
    bound: Mapping[int, _Binding],
) -> str:
    """Render a positional call argument list without skipped-argument tokens."""
    return render_positional_arguments(new, sources, bound, skipped_token=None)
