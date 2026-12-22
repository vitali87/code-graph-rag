"""Reading a Python header with tree-sitter, binding call arguments to the
new parameter list and rendering the rewritten text, for `change_signature`
(issue #1533). Split from `signature.py`.
"""

from __future__ import annotations

import ast
import re
import symtable
import textwrap
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import product
from pathlib import Path

from tree_sitter import Node, Parser

from .. import constants as cs
from ..language_spec import get_language_for_extension
from ..parsers.utils import _is_static_decorator
from .patcher import PatcherError, SpanEdit, apply_span_edits
from .signature_spec import (
    _LITERAL_PREFIX,
    ParamSpec,
    SignatureRefused,
    _Binding,
    _Candidate,
    _Edit,
    _Header,
    _Source,
    _Unmapped,
)


def _text(node: Node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode(cs.ENCODING_UTF8)


def _is_static(function: Node, source: bytes) -> bool:
    """Decorated `@staticmethod`: every parameter is one the caller passes.

    Read the way the indexer reads decorators, by the last name, so the
    qualified `@builtins.staticmethod` counts too.
    """
    parent = function.parent
    if parent is None or parent.type != cs.TS_PY_DECORATED_DEFINITION:
        return False
    return _is_static_decorator(
        [
            _text(child, source)
            for child in parent.children
            if child.type == cs.TS_PY_DECORATOR
        ]
    )


def _find_definition(root: Node, name: str, start: int, end: int) -> Node | None:
    """The `function_definition` named `name` starting within lines start..end."""
    wanted = name.encode(cs.ENCODING_UTF8)
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if (
            node.type == cs.TS_PY_FUNCTION_DEFINITION
            and start <= node.start_point[0] + 1 <= end
        ):
            ident = node.child_by_field_name(cs.FIELD_NAME)
            if ident is not None and ident.text == wanted:
                return node
        if node.start_point[0] < end and node.end_point[0] >= start - 1:
            stack.extend(reversed(node.children))
    return None


def _param_spec(node: Node, source: bytes) -> ParamSpec | None:
    """A plain positional-or-keyword parameter, or None for anything else."""
    text = _text(node, source)
    if node.type == cs.TS_PY_IDENTIFIER:
        return ParamSpec(text, text, None, False)
    if node.type == cs.TS_PY_TYPED_PARAMETER:
        # `*args: int` is a typed_parameter over a splat pattern.
        first = node.named_children[0] if node.named_children else None
        annotation = node.child_by_field_name(cs.FIELD_TYPE)
        if first is None or first.type != cs.TS_PY_IDENTIFIER or annotation is None:
            return None
        return ParamSpec(_text(first, source), text, _text(annotation, source), False)
    if node.type in (cs.TS_PY_DEFAULT_PARAMETER, cs.TS_PY_TYPED_DEFAULT_PARAMETER):
        name = node.child_by_field_name(cs.FIELD_NAME)
        if name is None or name.type != cs.TS_PY_IDENTIFIER:
            return None
        annotation = node.child_by_field_name(cs.FIELD_TYPE)
        return ParamSpec(
            _text(name, source),
            text,
            _text(annotation, source) if annotation is not None else None,
            True,
        )
    return None


# --- renamed parameters in the body ----------------------------------------------

# Scopes of their own inside a function body. A comprehension binds only its
# `for` targets, so one that merely reads the parameter follows the rename;
# a nested function, lambda or class can bind the name in ways the body walk
# cannot see (an assignment there is a fresh local), so any use of the name
# inside one refuses.
_COMPREHENSIONS = frozenset(
    {
        cs.TS_PY_LIST_COMPREHENSION,
        cs.TS_PY_SET_COMPREHENSION,
        cs.TS_PY_DICTIONARY_COMPREHENSION,
        cs.TS_PY_GENERATOR_EXPRESSION,
    }
)
_OWN_SCOPES = frozenset(
    {cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_LAMBDA, cs.TS_PY_CLASS_DEFINITION}
)
_REBINDING_STATEMENTS = frozenset(
    {
        cs.TS_PY_GLOBAL_STATEMENT,
        cs.TS_PY_NONLOCAL_STATEMENT,
        cs.TS_PY_IMPORT_STATEMENT,
        cs.TS_PY_IMPORT_FROM_STATEMENT,
    }
)
_OPAQUE_TO_THE_WALK = _OWN_SCOPES | _REBINDING_STATEMENTS


def _is_a_reference(node: Node) -> bool:
    """A bare identifier, not a label that merely shares the spelling.

    The labels: the `.attr` of an attribute or of a dotted value pattern
    (`case Color.a:`), a keyword argument's name, and a class pattern's
    keyword (`case Point(a=a)`, whose first `a` names the subject's
    attribute and whose second is a capture).
    """
    parent = node.parent
    if parent is None:
        return True
    if parent.type == cs.TS_PY_ATTRIBUTE:
        return parent.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE) != node
    if parent.type == cs.TS_PY_KEYWORD_ARGUMENT:
        return parent.child_by_field_name(cs.FIELD_NAME) != node
    if parent.type == cs.TS_PY_KEYWORD_PATTERN:
        return parent.named_children[0] != node
    if parent.type == cs.TS_PY_DOTTED_NAME:
        return parent.named_children[0] == node
    return True


def _mentions(node: Node, name: bytes) -> bool:
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_PY_IDENTIFIER and current.text == name:
            return True
        stack.extend(current.children)
    return False


def _comprehension_binds(node: Node, name: bytes) -> bool:
    return any(
        child.type == cs.TS_PY_FOR_IN_CLAUSE
        and (left := child.child_by_field_name(cs.FIELD_LEFT)) is not None
        and _mentions(left, name)
        for child in node.children
    )


def _body_reads(header: _Header, name: str) -> bool:
    """Whether the body READS `name`.

    Through `_is_a_reference`, so `obj.a` and `helper(a=1)` do not count:
    an attribute's name and a keyword argument's label are identifiers
    spelled the same as the parameter but are not uses of it, and
    refusing on those blocked legitimate removals (CodeRabbit, PR #1533).
    """
    body = header.function.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return False
    wanted = name.encode(cs.ENCODING_UTF8)
    stack = [body]
    while stack:
        node = stack.pop()
        if (
            node.type == cs.TS_PY_IDENTIFIER
            and node.text == wanted
            and _is_a_reference(node)
        ):
            return True
        stack.extend(node.children)
    return False


def _body_references(
    header: _Header, old: str, new: str, renamed_away: Iterable[str]
) -> list[tuple[int, int]]:
    """Byte spans of the parameter `old` in the body, to become `new`.

    Refuses when the name is used inside a nested scope or re-bound by a
    statement, since the walk cannot tell those uses from the parameter's,
    and when `new` is already read in the body, since the parameter would
    then shadow it. A name that is itself being renamed away does not count
    as taken: swapping two parameters is a rename in each direction.
    """
    body = header.function.child_by_field_name(cs.FIELD_BODY)
    assert body is not None
    wanted = old.encode(cs.ENCODING_UTF8)
    taken = None if new in renamed_away else new.encode(cs.ENCODING_UTF8)
    rebinds = f"Cannot rename parameter {old} of {header.qn} to {new}: `{old}` is used inside a nested scope, or re-bound by a global, nonlocal or import statement, in its body; rename it by hand first"
    shadows = f"Cannot rename parameter {old} of {header.qn} to {new}: `{new}` is already used in its body"
    spans: list[tuple[int, int]] = []
    stack: list[Node] = [body]
    while stack:
        node = stack.pop()
        if node.type in _OPAQUE_TO_THE_WALK:
            _refuse_mentions(node, wanted, taken, rebinds, shadows)
            continue
        if node.type in _COMPREHENSIONS and _comprehension_binds(node, wanted):
            raise SignatureRefused(rebinds)
        if node.type == cs.TS_PY_IDENTIFIER and _is_a_reference(node):
            if node.text == wanted:
                spans.append((node.start_byte, node.end_byte))
            elif node.text == taken:
                raise SignatureRefused(shadows)
        stack.extend(node.children)
    return spans


def _refuse_mentions(
    node: Node, wanted: bytes, taken: bytes | None, rebinds: str, shadows: str
) -> None:
    """A nested scope or re-binding statement may mention neither name.

    The walk cannot tell a use of the old name there from the parameter's;
    and a nested scope reading the new name would start reading the renamed
    parameter instead of whatever it read before.
    """
    if _mentions(node, wanted):
        raise SignatureRefused(rebinds)
    if taken is not None and _mentions(node, taken):
        raise SignatureRefused(shadows)


# --- call sites -----------------------------------------------------------------

_INERT_VALUES = frozenset(
    {
        cs.TS_PY_IDENTIFIER,
        cs.TS_PY_INTEGER,
        cs.TS_PY_FLOAT,
        cs.TS_PY_TRUE,
        cs.TS_PY_FALSE,
        cs.TS_PY_NONE,
    }
)
_NUMBERS = frozenset({cs.TS_PY_INTEGER, cs.TS_PY_FLOAT})


def _is_inert(node: Node) -> bool:
    """A name or a plain literal: evaluating it runs no code.

    An f-string runs its interpolations, so only a string without one
    counts; `-1` is a unary operator over a number.
    """
    if node.type in _INERT_VALUES:
        return True
    if node.type == cs.TS_PY_STRING:
        return all(child.type != cs.TS_PY_INTERPOLATION for child in node.children)
    if node.type == cs.TS_PY_UNARY_OPERATOR:
        operand = node.child_by_field_name(cs.TS_FIELD_ARGUMENT)
        return operand is not None and operand.type in _NUMBERS
    return False


def _bind_arguments(
    args: Node, source: bytes, old: Sequence[ParamSpec]
) -> dict[int, _Binding]:
    """Old parameter index -> the value this site passes for it."""
    names = [p.name for p in old]
    children = args.named_children
    positional_kinds = {
        cs.TS_PY_KEYWORD_ARGUMENT,
        cs.TS_PY_LIST_SPLAT,
        cs.TS_PY_DICTIONARY_SPLAT,
        cs.TS_COMMENT,
    }
    given = sum(1 for child in children if child.type not in positional_kinds)
    slots = sum(not spec.keyword_only for spec in old)
    if given > slots:
        raise _Unmapped(cs.SIGNATURE_SITE_TOO_MANY.format(given=given, declared=slots))
    bound: dict[int, _Binding] = {}
    positional = 0
    for position, child in enumerate(children):
        text = _text(child, source)
        if child.type in (
            cs.TS_PY_LIST_SPLAT,
            cs.TS_PY_DICTIONARY_SPLAT,
            cs.TS_COMMENT,
        ):
            raise _Unmapped(cs.SIGNATURE_SITE_UNREADABLE.format(text=text))
        if child.type == cs.TS_PY_KEYWORD_ARGUMENT:
            key = child.child_by_field_name(cs.FIELD_NAME)
            value = child.child_by_field_name(cs.FIELD_VALUE)
            assert key is not None and value is not None
            name = _text(key, source)
            if name not in names:
                raise _Unmapped(cs.SIGNATURE_SITE_UNKNOWN_KEYWORD.format(name=name))
            index = names.index(name)
            if index in bound:
                raise _Unmapped(cs.SIGNATURE_SITE_DUPLICATE.format(name=name))
            bound[index] = _Binding(
                _text(value, source),
                True,
                position,
                (value.start_byte, value.end_byte),
                _is_inert(value),
            )
            continue
        bound[positional] = _Binding(
            text, False, position, (child.start_byte, child.end_byte), _is_inert(child)
        )
        positional += 1
    return bound


def _is_inert_text(text: str) -> bool:
    """Whether folded Python argument text is still a name or plain literal."""
    try:
        expr = ast.parse(text, mode="eval").body
    except (SyntaxError, RecursionError):
        return False
    if isinstance(expr, ast.Name | ast.Constant):
        return True
    return (
        isinstance(expr, ast.UnaryOp)
        and isinstance(expr.operand, ast.Constant)
        and isinstance(expr.operand.value, int | float | complex)
        and not isinstance(expr.operand.value, bool)
    )


def _is_single_positional_arg(text: str) -> bool:
    """Whether `text` parses as one positional argument of the probe call `f(...)`."""
    try:
        node = ast.parse(f"f({text})", mode="eval").body
    except (SyntaxError, RecursionError):
        return False
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "f"
        and len(node.args) == 1
        and not node.keywords
        and not isinstance(node.args[0], ast.Starred)
    )


def _fold(
    candidate: _Candidate, edits: Sequence[_Edit]
) -> tuple[dict[int, _Binding], list[_Edit]]:
    """The site's bindings with the planned edits inside them applied.

    A recursive call carries the body rename in its arguments; a call nested
    in another call's arguments carries the inner site's rewrite. Folding
    those into the value text lets the enclosing site be one edit, and the
    folded edits are returned so the caller can drop them from the plan.
    Any other edit overlapping the argument list cannot be folded, and the
    site is left unmapped.
    """
    path = candidate.site.path
    start, end = candidate.span
    inside = [
        edit
        for edit in edits
        if edit.path == path and edit.span[0] < end and start < edit.span[1]
    ]
    is_python = (
        get_language_for_extension(Path(path).suffix) == cs.SupportedLanguage.PYTHON
    )
    folded: dict[int, _Binding] = {}
    consumed: list[_Edit] = []
    for index, binding in candidate.bound.items():
        lo, hi = binding.span
        nested = [e for e in inside if lo <= e.span[0] and e.span[1] <= hi]
        if not nested:
            folded[index] = binding
            continue
        spans = [
            SpanEdit(
                edit.span[0] - lo,
                edit.span[1] - lo,
                edit.text.encode(cs.ENCODING_UTF8),
            )
            for edit in nested
        ]
        try:
            new_text = apply_span_edits(
                binding.text.encode(cs.ENCODING_UTF8), spans
            ).decode(cs.ENCODING_UTF8)
        except PatcherError as error:
            raise SignatureRefused(
                cs.SIGNATURE_STAGE_FAILED.format(error=error)
            ) from error
        if is_python and not _is_single_positional_arg(new_text):
            raise SignatureRefused(
                f"Folded replacement {new_text!r} changes the call's argument structure"
            )
        folded[index] = binding._replace(text=new_text, inert=_is_inert_text(new_text))
        consumed.extend(nested)
    if len(consumed) != len(inside):
        raise _Unmapped("its arguments overlap another edit of this change")
    return folded, consumed


def _keyword_value(value: str) -> str:
    """Wrap a single expression (such as `:=`) that is valid positionally but not after `k=`."""
    try:
        ast.parse(f"f(k={value})", mode="eval")
    except (SyntaxError, RecursionError):
        if not _is_single_positional_arg(value):
            return value
        try:
            ast.parse(f"f(k=({value}))", mode="eval")
        except (SyntaxError, RecursionError):
            return value
        return f"({value})"
    return value


def _render_arguments(
    new: Sequence[ParamSpec],
    sources: Sequence[_Source | None],
    bound: Mapping[int, _Binding],
) -> str:
    """The site's new argument list, parenthesised.

    A leading run of values stays positional (see `_positional_run`);
    every other value is spelled by keyword, in the order the site wrote
    it. A mapped literal is the same text at every site: it keeps its slot
    inside the run and otherwise follows the site's values, in the new
    parameter order.
    """
    values = [
        _value_at_site(spec, source, bound)
        for spec, source in zip(new, sources, strict=True)
    ]
    ordered = _order_matters(values)
    boundary = next((i for i, spec in enumerate(new) if spec.keyword_only), len(new))
    run = _positional_run(values, ordered, boundary)
    positional: list[str] = []
    keywords: list[tuple[tuple[int, int], str]] = []
    for order, (spec, found) in enumerate(zip(new, values, strict=True)):
        if found is None:
            continue
        value, binding = found
        if order < run:
            positional.append(value)
        else:
            rank = (0, binding.position) if binding is not None else (1, order)
            keywords.append((rank, f"{spec.name}={_keyword_value(value)}"))
    keywords.sort(key=lambda item: item[0])
    parts = positional + [text for _rank, text in keywords]
    return f"({cs.SEPARATOR_COMMA_SPACE.join(parts)})"


def _written_at(found: tuple[str, _Binding | None] | None) -> int | None:
    """Where the site wrote this value; None for a default or a literal."""
    if found is None:
        return None
    _value, binding = found
    return binding.position if binding is not None else None


def _order_matters(values: Sequence[tuple[str, _Binding | None] | None]) -> bool:
    """Whether evaluating the site's values in a new order could be observed.

    Python evaluates a call's arguments left to right as written, so once
    one of them runs code, reordering `(a, b)` to `(b, a)` positionally
    would run `second()` before `first()` in `f(first(), second())`. Names
    and plain literals read the same in any order while nothing runs
    between them.
    """
    for found in values:
        if found is None:
            continue
        _value, binding = found
        if binding is not None and not binding.inert:
            return True
    return False


def _positional_run(
    values: Sequence[tuple[str, _Binding | None] | None],
    ordered: bool,
    boundary: int,
) -> int:
    """How many leading values can stay positional.

    The run ends at an omitted default and at a value that was a keyword.
    When the site's order matters, it also ends before a value the site
    wrote ahead of one already in the run, and, since keywords follow the
    run, before its first value written after one of those left for
    keywords.
    """
    run = min(_leading_run(values, ordered), boundary)
    return _before_keywords(values, run) if ordered else run


def _leading_run(
    values: Sequence[tuple[str, _Binding | None] | None], ordered: bool
) -> int:
    last = -1
    for run, found in enumerate(values):
        if found is None:
            return run
        _value, binding = found
        if binding is None:
            continue
        if binding.keyword or (ordered and binding.position <= last):
            return run
        last = binding.position
    return len(values)


def _before_keywords(
    values: Sequence[tuple[str, _Binding | None] | None], run: int
) -> int:
    """`run`, cut before its first value written after one left for keywords."""
    left = [
        at for at in (_written_at(found) for found in values[run:]) if at is not None
    ]
    if not left:
        return run
    earliest = min(left)
    for index, found in enumerate(values[:run]):
        at = _written_at(found)
        if at is not None and at > earliest:
            return index
    return run


def _value_at_site(
    spec: ParamSpec, source: _Source | None, bound: Mapping[int, _Binding]
) -> tuple[str, _Binding | None] | None:
    """The value this site passes for `spec`, with the binding it came from.

    None when the parameter's default stands in; unmapped when there is
    neither a value nor a default.
    """
    if source is not None and source.literal is not None:
        return source.literal, None
    index = source.index if source is not None else None
    binding = bound.get(index) if index is not None else None
    if binding is not None:
        return binding.text, binding
    if spec.has_default:
        return None
    raise _Unmapped(cs.SIGNATURE_SITE_NO_VALUE.format(name=spec.name))


def _refuse_dropped_effects(
    sources: Sequence[_Source | None], bound: Mapping[int, _Binding]
) -> None:
    """A value no new parameter takes must run no code.

    Rendering leaves it out, so `helper(1, save())` with `b` dropped would
    become `helper(1)` and stop calling `save()`. A name or a plain literal
    is safe to leave out (Greptile, PR #2166).
    """
    taken = {s.index for s in sources if s is not None and s.literal is None}
    for index, binding in sorted(bound.items()):
        if index not in taken and not binding.inert:
            raise _Unmapped(cs.SIGNATURE_SITE_DROPS_EFFECT.format(text=binding.text))


def _render_site(
    candidate: _Candidate,
    new: Sequence[ParamSpec],
    sources: Sequence[_Source | None],
    edits: list[_Edit],
    render: Callable[
        [Sequence[ParamSpec], Sequence[_Source | None], Mapping[int, _Binding]], str
    ] = _render_arguments,
) -> _Edit | None:
    """The site's edit, with any edit planned inside its arguments folded in.

    The folded edits leave the plan only once the site renders, so a site
    the mapping cannot complete keeps the inner rewrites as they were.
    """
    bound, consumed = _fold(candidate, edits)
    _refuse_dropped_effects(sources, bound)
    text = render(new, sources, bound)
    for edit in consumed:
        edits.remove(edit)
    if not consumed and text == candidate.text:
        return None
    return _Edit(candidate.site.path, candidate.span, text)


def _check_hierarchy(
    qn: str, headers: Sequence[_Header], old_names: Sequence[str]
) -> None:
    """Every override declares the same parameter names as the definition."""
    kinds = [p.keyword_only for p in headers[0].params]
    for header in headers[1:]:
        if [p.keyword_only for p in header.params] != kinds:
            raise SignatureRefused(
                f"{header.qn} has a different keyword-only boundary than {qn}"
            )
        theirs = [p.name for p in header.params]
        if theirs != list(old_names):
            raise SignatureRefused(
                f"Cannot change the signature of {qn}: its override {header.qn} declares ({cs.SEPARATOR_COMMA_SPACE.join(theirs)}) where {qn} declares ({cs.SEPARATOR_COMMA_SPACE.join(old_names)}); make the hierarchy agree first"
            )


def _refuse_body_conflicts(
    headers: Sequence[_Header],
    old_names: Sequence[str],
    new: Sequence[ParamSpec],
    renamed: Sequence[tuple[str, str]],
) -> None:
    """Refuse a parameter list a member's body would no longer agree with.

    A dropped parameter the body still reads leaves an unresolved name:
    `def f(a): return a` emptied writes `def f(): return a`, which PARSES
    and raises NameError only when called, so neither the syntax nor the
    arity postcondition catches it. Renamed names are excluded: the body
    rewrite follows those (Copilot, PR #1533).

    The other way round, a genuinely new parameter shadows whatever the
    body read under that name, so `return len(a)` with a new `len=None`
    calls the parameter. Renamed targets are checked by the body rewrite
    itself (Greptile, PR #2166).
    """
    kept = {spec.name for spec in new} | {old for old, _new in renamed}
    dropped = [name for name in old_names if name not in kept]
    added = [spec.name for spec in new if spec.name not in old_names]
    for header, name in product(headers, dropped):
        if _body_reads(header, name):
            raise SignatureRefused(
                f"Cannot drop parameter {name} of {header.qn}: its body still reads `{name}`, which would raise NameError when called; remove that use by hand first"
            )
    for header, name in product(headers, added):
        if _body_reads(header, name):
            raise SignatureRefused(
                cs.SIGNATURE_NEW_NAME_TAKEN.format(name=name, qn=header.qn)
            )


def _is_literal_default(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.UAdd | ast.USub):
        return (
            isinstance(expr.operand, ast.Constant)
            and isinstance(expr.operand.value, int | float | complex)
            and not isinstance(expr.operand.value, bool)
        )
    if isinstance(expr, ast.Tuple | ast.List):
        return all(_is_literal_default(elt) for elt in expr.elts)
    return False


def _default_eval_kind(param_text: str) -> str:
    try:
        tree = ast.parse(f"def _({param_text}): pass", mode="exec")
    except (SyntaxError, RecursionError):
        return "effectful"
    fn = tree.body[0]
    if not isinstance(fn, ast.FunctionDef) or not fn.args.defaults:
        return "effectful"
    expr = fn.args.defaults[0]
    if _is_literal_default(expr):
        return "literal"
    return "name" if isinstance(expr, ast.Name) else "effectful"


def _defaults_commute(first_kind: str, second_kind: str) -> bool:
    return (
        first_kind == "literal"
        or second_kind == "literal"
        or (first_kind == "name" and second_kind == "name")
    )


def _carried_default_order(
    header: _Header, new: Sequence[ParamSpec], carried: set[str]
) -> list[tuple[int, str, str]]:
    old_positions = {p.name: (idx, p) for idx, p in enumerate(header.params)}
    ordered: list[tuple[int, str, str]] = []
    for spec in new:
        if spec.name in carried:
            old_idx, param = old_positions[spec.name]
            if param.has_default:
                ordered.append((old_idx, spec.name, _default_eval_kind(param.text)))
    return ordered


def _refuse_reordered_defaults(
    header: _Header, new: Sequence[ParamSpec], carried: set[str]
) -> None:
    """Refuse reordering carried defaults when evaluation order can be observed."""
    ordered = _carried_default_order(header, new, carried)
    for i, (old_i, name_i, kind_i) in enumerate(ordered):
        for old_j, name_j, kind_j in ordered[i + 1 :]:
            if old_i > old_j and not _defaults_commute(kind_i, kind_j):
                raise SignatureRefused(
                    f"Reordering carried defaults {name_j!r} and {name_i!r} on "
                    f"{header.qn} changes their definition-time evaluation order"
                )


def _definition_edits(
    header: _Header,
    new: Sequence[ParamSpec],
    carried: set[str],
    renamed: Sequence[tuple[str, str]],
) -> list[_Edit]:
    """The header's new parameter list, and every body reference renamed."""
    _refuse_reordered_defaults(header, new, carried)
    own = {p.name: p for p in header.params}
    texts = [own[spec.name].text if spec.name in carried else spec.text for spec in new]
    boundary = next((i for i, spec in enumerate(new) if spec.keyword_only), None)
    if boundary is not None:
        texts.insert(boundary, "*")
    if header.receiver is not None:
        texts.insert(0, header.receiver)
    params = f"({cs.SEPARATOR_COMMA_SPACE.join(texts)})"
    _refuse_invalid_header(header, params)
    edits = [_Edit(header.path, header.span, params)]
    renamed_away = {old for old, _new in renamed}
    for old_name, new_name in renamed:
        # A default is evaluated at DEFINITION time, in the enclosing scope,
        # so `def f(a, b=a)` renamed a->x writes `def f(x, b=a)` and raises
        # NameError the moment the module loads. `_body_references` walks the
        # body only, so it cannot see the reference (Copilot, PR #1533).
        _refuse_default_reading(header, texts, old_name, new_name)
        edits.extend(
            _Edit(header.path, span, new_name)
            for span in _body_references(header, old_name, new_name, renamed_away)
        )
    return edits


def explicit_body_edits(
    header: _Header, replacements: Mapping[str, str]
) -> list[_Edit]:
    """Anchor bounded same-line-shape replacements to the original Python body."""
    body = header.function.child_by_field_name(cs.FIELD_BODY)
    if body is None or len(replacements) > 16:
        raise SignatureRefused("Expected a function body and up to 16 replacements")
    original = header.source[body.start_byte : body.end_byte]
    edits: list[_Edit] = []

    def shape(text: str) -> list[str]:
        return [
            line[: len(line) - len(line.lstrip(" \t"))] for line in text.split("\n")
        ]

    for old, new in replacements.items():
        if not isinstance(old, str) or not isinstance(new, str):
            raise SignatureRefused("Body replacements must map text to text")
        needle = old.encode(cs.ENCODING_UTF8)
        if not needle or len(needle) > 4096 or len(new.encode(cs.ENCODING_UTF8)) > 4096:
            raise SignatureRefused("Each body replacement must use at most 4096 bytes")
        # Do not let a replacement introduce a dedent or an explicit line
        # continuation into the enclosing definition's source.
        if (
            shape(old) != shape(new)
            or "\r" in new
            or any(line.endswith("\\") for line in new.split("\n"))
        ):
            raise SignatureRefused("Body replacements must preserve line indentation")
        found = original.find(needle)
        if found < 0 or original.find(needle, found + 1) >= 0:
            raise SignatureRefused(f"{old!r} must match once in the function body")
        start = body.start_byte + found
        edits.append(_Edit(header.path, (start, start + len(needle)), new))
    return edits


def _refuse_overlapping_edits(edits: Sequence[_Edit]) -> None:
    """Reject planned edits in the same file whose byte spans overlap."""
    by_path: dict[str, list[_Edit]] = {}
    for edit in edits:
        by_path.setdefault(edit.path, []).append(edit)
    for path_edits in by_path.values():
        previous_end = -1
        for edit in sorted(path_edits, key=lambda e: (e.span[0], e.span[1])):
            if edit.span[0] < previous_end:
                error = cs.PATCH_OVERLAP.format(start=edit.span[0], end=edit.span[1])
                raise SignatureRefused(cs.SIGNATURE_STAGE_FAILED.format(error=error))
            previous_end = max(previous_end, edit.span[1])


def _ast_bound_names_in_function(
    source: bytes, start: int, end: int
) -> set[str] | None:
    """Every identifier bound in a Python function slice, or None if invalid syntax."""
    line_start = source.rfind(b"\n", 0, start) + 1
    try:
        snippet = textwrap.dedent(source[line_start:end].decode(cs.ENCODING_UTF8))
        tree = ast.parse(snippet, mode="exec")
    except (UnicodeDecodeError, SyntaxError, RecursionError):
        return None
    if not tree.body or not isinstance(
        tree.body[0], ast.FunctionDef | ast.AsyncFunctionDef
    ):
        return None
    return _collect_bound_names(tree.body[0].body)


def _node_bound_names(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
        return {node.id}
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return {node.name}
    if isinstance(node, ast.Import):
        return {a.asname or a.name.split(cs.SEPARATOR_DOT)[0] for a in node.names}
    if isinstance(node, ast.ImportFrom):
        return {a.asname or a.name for a in node.names if a.name != cs.GLOB_ALL}
    if isinstance(node, ast.ExceptHandler | ast.MatchAs | ast.MatchStar) and node.name:
        return {node.name}
    return set()


def _collect_bound_names(nodes: Sequence[ast.AST]) -> set[str]:
    bound: set[str] = set()
    for stmt in nodes:
        for node in ast.walk(stmt):
            bound.update(_node_bound_names(node))
    return bound


def _callee_node_intact(
    edited_root: Node,
    edited_source: bytes,
    new_start: int,
    new_end: int,
    expected: bytes,
) -> bool:
    if edited_source[new_start:new_end] != expected:
        return False
    node: Node | None = edited_root.descendant_for_byte_range(new_start, new_end)
    while node is not None and (node.start_byte, node.end_byte) == (new_start, new_end):
        parent = node.parent
        if (
            parent is not None
            and parent.type == cs.TS_PY_CALL
            and parent.child_by_field_name(cs.FIELD_FUNCTION) == node
        ):
            return True
        node = parent
    return False


def _body_candidates_with_callee(
    header: _Header, candidates: Sequence[_Candidate]
) -> list[tuple[_Candidate, tuple[int, int]]]:
    body = header.function.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return []
    return [
        (c, c.callee_span)
        for c in candidates
        if c.site.path == header.path
        and c.callee_span is not None
        and body.start_byte <= c.callee_span[0]
        and c.span[1] <= body.end_byte
    ]


def _refuse_callee_overlap(
    body_calls: Sequence[tuple[_Candidate, tuple[int, int]]],
    body_edits: Sequence[_Edit],
    reason: str,
) -> None:
    for _candidate, (callee_start, callee_end) in body_calls:
        if any(
            edit.span[0] < callee_end and callee_start < edit.span[1]
            for edit in body_edits
        ):
            raise SignatureRefused(reason)


def _apply_body_edits_to_source(source: bytes, body_edits: Sequence[_Edit]) -> bytes:
    spans = [
        SpanEdit(edit.span[0], edit.span[1], edit.text.encode(cs.ENCODING_UTF8))
        for edit in body_edits
    ]
    try:
        return apply_span_edits(source, spans)
    except PatcherError as error:
        raise SignatureRefused(cs.SIGNATURE_STAGE_FAILED.format(error=error)) from error


def _callee_refs(callee_bytes: bytes) -> tuple[set[str], set[str]] | None:
    try:
        expr = ast.parse(callee_bytes.decode(cs.ENCODING_UTF8), mode="eval").body
    except (UnicodeDecodeError, SyntaxError, RecursionError):
        return None
    names = {node.id for node in ast.walk(expr) if isinstance(node, ast.Name)}
    attrs = {node.attr for node in ast.walk(expr) if isinstance(node, ast.Attribute)}
    return names, attrs


def _written_attrs_in_function(source: bytes, start: int, end: int) -> set[str]:
    line_start = source.rfind(b"\n", 0, start) + 1
    try:
        snippet = textwrap.dedent(source[line_start:end].decode(cs.ENCODING_UTF8))
        tree = ast.parse(snippet, mode="exec")
    except (UnicodeDecodeError, SyntaxError, RecursionError):
        return set()
    return {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store | ast.Del)
    }


_DYNAMIC_BINDING_CALLS = frozenset(
    {"globals", "vars", "locals", "setattr", "delattr", "exec", "eval"}
)
_DYNAMIC_BINDING_ATTRS = frozenset(
    {"__dict__", "__globals__", "__builtins__", "__closure__"}
)


def _is_dynamic_rebind_node(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id in _DYNAMIC_BINDING_CALLS:
            return True
        if isinstance(func, ast.Attribute) and func.attr in _DYNAMIC_BINDING_CALLS:
            return True
    return isinstance(node, ast.Attribute) and node.attr in _DYNAMIC_BINDING_ATTRS


def _has_dynamic_rebind(source: bytes, start: int, end: int) -> bool:
    line_start = source.rfind(b"\n", 0, start) + 1
    try:
        snippet = textwrap.dedent(source[line_start:end].decode(cs.ENCODING_UTF8))
        tree = ast.parse(snippet, mode="exec")
    except (UnicodeDecodeError, SyntaxError, RecursionError):
        return True
    return any(_is_dynamic_rebind_node(node) for node in ast.walk(tree))


def _refuse_body_callee_changes(
    header: _Header,
    body_edits: Sequence[_Edit],
    candidates: Sequence[_Candidate],
    parser: Parser,
) -> None:
    """Refuse when a body replacement alters or rebinds a rewritten call's callee."""
    body_calls = _body_candidates_with_callee(header, candidates)
    if not body_calls:
        return
    reason = "Body replacement cannot alter or rebind a rewritten call's callee"
    _refuse_callee_overlap(body_calls, body_edits, reason)
    edited_source = _apply_body_edits_to_source(header.source, body_edits)
    end_after = header.function.end_byte + (len(edited_source) - len(header.source))
    if _has_dynamic_rebind(edited_source, header.function.start_byte, end_after):
        raise SignatureRefused(reason)
    edited_bound = _ast_bound_names_in_function(
        edited_source, header.function.start_byte, end_after
    )
    if edited_bound is None:
        raise SignatureRefused(reason)
    edited_attrs = _written_attrs_in_function(
        edited_source, header.function.start_byte, end_after
    )
    edited_root = parser.parse(edited_source).root_node
    for _candidate, (callee_start, callee_end) in body_calls:
        shift = sum(
            len(edit.text.encode(cs.ENCODING_UTF8)) - (edit.span[1] - edit.span[0])
            for edit in body_edits
            if edit.span[1] <= callee_start
        )
        expected = header.source[callee_start:callee_end]
        refs = _callee_refs(expected)
        if (
            refs is None
            or bool(refs[0] & edited_bound)
            or bool(refs[1] & edited_attrs)
            or not _callee_node_intact(
                edited_root,
                edited_source,
                callee_start + shift,
                callee_end + shift,
                expected,
            )
        ):
            raise SignatureRefused(reason)


def _refuse_invalid_header(header: _Header, params: str) -> None:
    """Refuse a parameter list Python would reject when loading the module.

    `_new_specs` orders the PRIMARY's parameters, but an override keeps its
    own defaults and the receiver is put back here: `Sub.f(self, a, b, c=2)`
    reordered to `a, c, b` reads `(self, a, c=2, b)`, and a new `self=None`
    repeats the receiver. Tree-sitter parses both, so the parse gate passes
    them (Greptile, PR #2166). The symbol table pass is the compiler's own
    check, and it neither builds nor runs any code.
    """
    try:
        symtable.symtable(f"def _{params}: pass", header.path, "exec")
    except SyntaxError as error:
        raise SignatureRefused(
            f"The new parameter list of {header.qn} is not valid Python ({error.msg}): `{params}`"
        ) from error


def _refuse_default_reading(
    header: _Header, texts: Sequence[str], old: str, new: str
) -> None:
    """Refuse when a parameter's default reads the name being renamed."""
    pattern = re.compile(rf"\b{re.escape(old)}\b")
    for text in texts:
        name, sep, default = text.partition(_LITERAL_PREFIX)
        if not sep or not pattern.search(default):
            continue
        raise SignatureRefused(
            f"Cannot rename parameter {old} of {header.qn} to {new}: the default of `{name.strip()}` reads `{old}`, which is evaluated at definition time and would raise NameError; rewrite that default by hand first"
        )


def _params_of(params: Node, source: bytes, qn: str) -> list[ParamSpec]:
    """Read both sides of a bare star; reject positional-only and splats."""
    specs: list[ParamSpec] = []
    keyword_only = False
    for child in params.named_children:
        if child.type == cs.TS_PY_KEYWORD_SEPARATOR:
            keyword_only = True
            continue
        spec = _param_spec(child, source)
        if spec is None:
            raise SignatureRefused(
                f"Cannot change the signature of {qn}: `{_text(child, source)}` is not a plain positional-or-keyword parameter, and only those can be remapped"
            )
        specs.append(spec._replace(keyword_only=True) if keyword_only else spec)
    return specs


def _take_receiver(
    qn: str, label: object, specs: list[ParamSpec], node: Node, source: bytes
) -> str | None:
    """Pop a method's `self`/`cls` off `specs`; a static method has none.

    A method whose first parameter is named anything else refuses: `this`
    would be remapped as a parameter and every bound call would lose its
    receiver.

    Staticness is decided BEFORE the name: `@staticmethod def f(self, x)`
    is legal Python and its `self` is an ordinary parameter, so popping it
    by name dropped a real one from the header and every call site's
    binding shifted by one (Copilot, PR #1912).
    """
    if label != cs.NodeLabel.METHOD or not specs:
        return None
    if _is_static(node, source):
        return None
    if not specs[0].keyword_only and specs[0].name in cs.PY_RECEIVER_NAMES:
        return specs.pop(0).text
    raise SignatureRefused(
        f"Cannot change the signature of {qn}: its first parameter `{specs[0].name}` is not self or cls, so the receiver cannot be told from the parameters; rename it to self or cls first"
    )


# --- the operation ---------------------------------------------------------------
