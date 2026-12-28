"""What a receiver's name means at a call: the caller's parameters, the locals
that hide or rewrite them, and the type parameters no class stands behind."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from .utils import safe_decode_text

NAME = re.compile(r"[A-Za-z_]\w*")
_BORROW = re.compile(r"^&(?:'\w+\s+)?(?:mut\s+)?")
_BRACKETS = re.compile(r"([<>\[\]])")
_CLOSERS = {"<": ">", "[": "]"}
_NOT_NAME = re.compile(r"[^\w.]")
_NOT_ARGUMENTS = re.compile(r"[^\w.,\s]")

# A callable of its own, whose body is another caller's.
METHODS = frozenset(
    {
        cs.TS_PY_FUNCTION_DEFINITION,
        cs.TS_METHOD_DEFINITION,
        cs.TS_METHOD_DECLARATION,
        cs.TS_RS_FUNCTION_ITEM,
        cs.TS_FUNCTION_SIGNATURE,
        cs.TS_METHOD_SIGNATURE,
    }
)
_CLOSURES = frozenset(
    {
        cs.TS_ARROW_FUNCTION,
        cs.TS_FUNCTION_EXPRESSION,
        cs.TS_PY_LAMBDA,
        cs.TS_JAVA_LAMBDA_EXPRESSION,
        cs.TS_RS_CLOSURE_EXPRESSION,
        cs.TS_GO_FUNC_LITERAL,
    }
)
_ASSIGNMENTS = frozenset({cs.TS_ASSIGNMENT_EXPRESSION, cs.TS_GO_ASSIGNMENT_STATEMENT})
_LOCALS = _ASSIGNMENTS | {
    cs.TS_VARIABLE_DECLARATOR,
    cs.TS_RS_LET_DECLARATION,
    cs.TS_PY_ASSIGNMENT,
    cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION,
    cs.TS_GO_SHORT_VAR_DECLARATION,
}
_BLOCKS = frozenset({cs.TS_STATEMENT_BLOCK, cs.TS_RS_BLOCK})
_HEADERS = frozenset(
    {
        cs.TS_JS_IF_STATEMENT,
        cs.TS_JS_FOR_STATEMENT,
        cs.TS_FOR_IN_STATEMENT,
        cs.TS_ENHANCED_FOR_STATEMENT,
    }
)
# Whatever these hold runs when they do.
_SEQUENTIAL = _BLOCKS | {
    cs.TS_EXPRESSION_STATEMENT,
    cs.TS_GO_STATEMENT_LIST,
    cs.TS_LEXICAL_DECLARATION,
    cs.TS_VARIABLE_DECLARATION,
    cs.TS_LOCAL_VARIABLE_DECLARATION,
    cs.TS_CSHARP_LOCAL_DECLARATION,
    cs.TS_PY_WITH_STATEMENT,
}
_PARAMETER_LISTS = frozenset(
    {
        cs.TS_CSHARP_PARAMETER_LIST,
        cs.TS_FORMAL_PARAMETERS,
        cs.TS_DART_FORMAL_PARAMETER_LIST,
        cs.FIELD_PARAMETERS,
    }
)
_DECLARATION_PARAMS = frozenset(
    {cs.TS_FIELD_TYPE_PARAMETERS, cs.TS_CSHARP_TYPE_PARAMETER_LIST}
)


def text(node: Node | None) -> str:
    return (safe_decode_text(node) or "").strip() if node is not None else ""


def type_text(written: str) -> str:
    return _BORROW.sub("", written.lstrip(":* ").strip("'\""))


def type_parameters(node: Node) -> tuple[str, ...]:
    """The type parameters a class, a function or an `impl` declares."""
    params = node.child_by_field_name(cs.TS_FIELD_TYPE_PARAMETERS) or next(
        (n for n in node.named_children if n.type in _DECLARATION_PARAMS), None
    )
    if not params:
        return ()
    return tuple(
        name for param in params.named_children for name in _parameter_names(param)
    )


def _parameter_names(param: Node) -> Iterator[str]:
    if param.type == cs.TS_GO_TYPE_PARAMETER_DECLARATION:
        for name in param.children_by_field_name(cs.FIELD_NAME):
            yield text(name)
    elif match := NAME.match(text(param)):
        yield match[0]


class Applied(NamedTuple):
    """A generic name and the plain names it is applied to, as written."""

    name: str
    arguments: str
    text: str


def applied(written: str) -> Iterator[Applied]:
    """Each `Name<A, B>` and `Name[A, B]`. Nested or partial argument lists
    cannot be zipped safely with the declaration's parameters."""
    # Cut at the brackets: a pattern would read one very long name in a class
    # header again from each of its characters.
    pieces = _BRACKETS.split(written)
    for before, opener, arguments, closer in zip(
        pieces[::2], pieces[1::2], pieces[2::2], pieces[3::2], strict=False
    ):
        name = _NOT_NAME.split(before)[-1]
        if (
            name
            and arguments
            and _CLOSERS.get(opener) == closer
            and not _NOT_ARGUMENTS.search(arguments)
        ):
            yield Applied(name, arguments, f"{name}{opener}{arguments}{closer}")


def visible_type_parameters(caller: Node) -> frozenset[str]:
    """The type parameters `caller` reads, its class's among them: no class of
    the project is meant by such a name."""
    names: set[str] = set()
    if receiver := next(
        applied(text(caller.child_by_field_name(cs.FIELD_RECEIVER))), None
    ):
        names.update(arg.strip() for arg in receiver.arguments.split(cs.CHAR_COMMA))
    node: Node | None = caller
    while node is not None:
        names.update(type_parameters(node))
        node = node.parent
    return frozenset(names)


def typed_params(caller: Node) -> Iterator[tuple[str, str]]:
    params = next(
        (c for c in caller.named_children if c.type in _PARAMETER_LISTS), None
    )
    for param in params.named_children if params else ():
        name = param.child_by_field_name(cs.FIELD_NAME) or param.child_by_field_name(
            cs.TS_FIELD_PATTERN
        )
        annotation = text(param.child_by_field_name(cs.FIELD_TYPE))
        if param.type in (cs.TS_PY_TYPED_PARAMETER, cs.TS_PY_TYPED_DEFAULT_PARAMETER):
            name = param.named_children[0]
        if name and not annotation and param.type == cs.TS_DART_FORMAL_PARAMETER:
            annotation = text(param).removesuffix(text(name)).strip()
        if name and annotation:
            yield text(name), type_text(annotation)


def _identifiers(params: Node) -> Iterator[str]:
    """Every name a parameter list holds: the types and defaults in it too,
    where no node tells them apart in every language."""
    stack = [params]
    while stack:
        node = stack.pop()
        if node.type == cs.TS_IDENTIFIER or node == params and not node.child_count:
            yield text(node)
        stack.extend(node.named_children)


def parameter_names(caller: Node) -> frozenset[str]:
    return frozenset(
        name
        for params in caller.named_children
        if params.type in _PARAMETER_LISTS
        for name in _identifiers(params)
    )


def body_of(caller: Node, language: cs.SupportedLanguage) -> Node | None:
    if language == cs.SupportedLanguage.DART:
        return caller.next_named_sibling
    return caller.child_by_field_name(cs.FIELD_BODY)


class Local(NamedTuple):
    """One write to a name of the caller.

    `end` is where its variable ends, `sure` how far the write holds for
    certain: past the branch it stands in, it may not have run. A closure's
    parameter, which has no node, holds nothing known.
    """

    name: str
    node: Node | None
    start: int
    end: int
    sure: int
    assigns: bool


class _Place(NamedTuple):
    node: Node
    end: int
    sure: int


def _locals(body: Node, language: cs.SupportedLanguage) -> Iterator[Local]:
    """What a caller's own code binds, in source order. An assignment ends
    where the body does: only the writes before it say where its name ends."""
    blocks = language != cs.SupportedLanguage.PYTHON
    stack = [_Place(body, body.end_byte, body.end_byte)]
    while stack:
        node, end, sure = stack.pop()
        if node.type in _LOCALS:
            yield from _written(node, end, sure, body.end_byte, language)
        if node.type in METHODS or node.type == cs.TS_FUNCTION_DECLARATION:
            continue
        if node.type in _CLOSURES:
            yield from _closure_parameters(node)
            end = sure = node.end_byte
        elif blocks and node.type in _BLOCKS | _HEADERS:
            end = node.end_byte
        always = node.type in _SEQUENTIAL or node == body
        stack.extend(
            _Place(child, end, sure if always else min(sure, child.end_byte))
            for child in reversed(node.named_children)
        )


def _written(
    node: Node, end: int, sure: int, whole: int, language: cs.SupportedLanguage
) -> Iterator[Local]:
    target = (
        node.child_by_field_name(cs.FIELD_NAME)
        or node.child_by_field_name(cs.TS_FIELD_PATTERN)
        or node.child_by_field_name(cs.FIELD_LEFT)
    )
    name = text(target)
    if not name.isidentifier():
        return
    assigns = node.type in _ASSIGNMENTS
    if (
        assigns
        or language == cs.SupportedLanguage.PYTHON
        or (
            # `var` belongs to the function, not to its block.
            language in cs.JS_TS_LANGUAGES
            and node.parent is not None
            and node.parent.type == cs.TS_VARIABLE_DECLARATION
        )
    ):
        end = whole
    else:
        sure = end
    yield Local(name, node, node.end_byte, end, sure, assigns)


def _closure_parameters(closure: Node) -> Iterator[Local]:
    params = closure.child_by_field_name(
        cs.FIELD_PARAMETERS
    ) or closure.child_by_field_name(cs.TS_FIELD_PARAMETER)
    end = closure.end_byte
    for name in _identifiers(params) if params else ():
        yield Local(name, None, closure.start_byte, end, end, False)


def caller_locals(body: Node, language: cs.SupportedLanguage) -> list[Local]:
    """What a caller's own code binds, in source order, an assignment lasting
    as long as the variable it writes."""
    found: list[Local] = []
    scopes: dict[str, list[Local]] = {}
    for local in _locals(body, language):
        held = scopes.setdefault(local.name, [])
        if local.assigns and (declared := visible(held, local.start)):
            local = local._replace(end=declared.end)
        held.append(local)
        found.append(local)
    return found


def visible(locals_: Sequence[Local], pos: int) -> Local | None:
    """The last write to a name before `pos`, of those in scope there."""
    return next(
        (held for held in reversed(locals_) if held.start <= pos < held.end), None
    )
