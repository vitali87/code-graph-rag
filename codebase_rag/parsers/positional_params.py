"""Declared parameters of non-Python definitions, as a call fills them (#2517).

Python's `positional_params` (issue #227) is the list CPython counts in
"takes N positional arguments". The structural delta gives every call site
of a changed signature an arity verdict from that list, and no other
frontend wrote it, so a TypeScript function that gained a required
parameter changed nothing `cgr check` reported.

The languages read here spell optionality out in the signature, so the list
carries it:

- `name` must be passed;
- `name?` may be left out (a TypeScript `x?`, any default value);
- `...name` takes any number of trailing arguments (rest, variadic, `params`).

A receiver that one call form passes and another does not keeps its place,
written `self` (Rust: `s.m(1)` and `S::m(s, 1)`) or `this name` (a C#
extension method: `s.Ext(1)` and `Util.Ext(s, 1)`). A receiver no call
passes takes none: a TypeScript `this:` parameter, Java's `C this`, Go's
separate receiver field. A slot that binds no single name keeps its place
under its source text (`{ a, b }`, `(x, y)`) or `_`.

Every other language gets no list, which reads as "kinds unknown" and never
as "no parameters": C and C++ put defaults on a header declaration the
definition does not repeat, Scala and Dart have named and curried parameter
lists a count cannot check, and Lua accepts any count. A bodiless TypeScript
signature (an overload, an interface or abstract member) gets none either: a
call matches one of possibly several. A list this module cannot read in full
is withheld for the same reason: an entry missed would turn every correct
call into a surplus.
"""

from __future__ import annotations

from collections.abc import Callable

from tree_sitter import Node

from .. import constants as cs
from . import param_slots as ps
from .js_ts.overloads import implementation_signatures
from .utils import safe_decode_text


class _Unreadable(Exception):
    """A parameter-list child this module does not know how to count."""


def _source(node: Node | None) -> str:
    text = safe_decode_text(node) if node is not None else None
    if not text:
        raise _Unreadable
    # A destructuring pattern can span lines; one spelling per slot keeps a
    # reformat from reading as a signature change.
    return " ".join(text.split())


def _optional(entry: str, optional: bool) -> str:
    return f"{entry}{cs.POSITIONAL_OPTIONAL_SUFFIX}" if optional else entry


def _rest(entry: str) -> str:
    return f"{cs.POSITIONAL_REST_PREFIX}{entry}"


# --- JavaScript / TypeScript ---------------------------------------------------

# A call matching any of several overload signatures binds to the first,
# so no single signature's count can judge it.
_JS_TS_SIGNATURES = frozenset(
    {
        cs.TS_FUNCTION_SIGNATURE,
        cs.TS_METHOD_SIGNATURE,
        cs.TS_ABSTRACT_METHOD_SIGNATURE,
    }
)


def _js_ts(node: Node) -> list[str] | None:
    # An overloaded implementation's own list is hidden from its callers,
    # who see only the signatures above it (issue #2457), and tsc lets it
    # declare fewer parameters than they do.
    if node.type in _JS_TS_SIGNATURES or implementation_signatures(node):
        return None
    slots = ps.js_ts_param_slots(
        node, require_list_type=True, include_non_ident_single=True
    )
    if slots is None:
        return None
    entries: list[str] = []
    for slot in slots:
        if slot.is_receiver:
            continue
        if slot.is_variadic:
            entries.append(_rest(_source(slot.pattern_node)))
        else:
            entries.append(
                _optional(
                    _source(slot.pattern_node), slot.is_optional or slot.has_default
                )
            )
    return entries


# --- Go ------------------------------------------------------------------------


def _go(node: Node) -> list[str] | None:
    slots = ps.go_param_slots(node, require_list_type=True)
    if slots is None:
        return None
    entries: list[str] = []
    for slot in slots:
        if slot.is_unreadable:
            raise _Unreadable
        name = (
            _source(slot.name_node)
            if slot.name_node is not None
            else cs.CHAR_UNDERSCORE
        )
        entries.append(_rest(name) if slot.is_variadic else name)
    return entries


# --- Rust ----------------------------------------------------------------------


def _rust(node: Node) -> list[str] | None:
    # A closure's `closure_parameters` is not read: its call sites bind
    # through a local, never a definition the delta compares.
    slots = ps.rust_param_slots(node, require_list_type=True)
    if slots is None:
        return None
    entries: list[str] = []
    for slot in slots:
        if slot.is_unreadable:
            raise _Unreadable
        if slot.is_receiver:
            entries.append(cs.POSITIONAL_RECEIVER_SELF)
        elif slot.is_variadic:
            # A foreign `fn printf(fmt: *const u8, ...)` takes any count.
            entries.append(cs.POSITIONAL_REST_PREFIX)
        else:
            entries.append(_source(slot.pattern_node))
    return entries


# --- PHP -----------------------------------------------------------------------


def _php(node: Node) -> list[str] | None:
    slots = ps.php_param_slots(node, require_list_type=True)
    if slots is None:
        return None
    entries: list[str] = []
    for slot in slots:
        if slot.is_unreadable:
            raise _Unreadable
        # Without the `$`, as Parameter nodes and named arguments spell it.
        name = _source(slot.name_node)
        entries.append(
            _rest(name) if slot.is_variadic else _optional(name, slot.has_default)
        )
    return entries


# --- Java ----------------------------------------------------------------------


def _java(node: Node) -> list[str] | None:
    # A lambda's `inferred_parameters` or lone identifier is left unread.
    slots = ps.java_param_slots(node, require_list_type=True)
    if slots is None:
        return None
    entries: list[str] = []
    for slot in slots:
        if slot.is_receiver:
            continue
        if slot.is_unreadable:
            raise _Unreadable
        name = _source(slot.name_node)
        entries.append(_rest(name) if slot.is_variadic else name)
    return entries


# --- C# ------------------------------------------------------------------------


def _csharp(node: Node) -> list[str] | None:
    slots = ps.csharp_param_slots(node, require_list_type=True)
    if slots is None:
        return None
    entries: list[str] = []
    for slot in slots:
        if slot.is_unreadable:
            raise _Unreadable
        if slot.is_variadic:
            if slot.name_node is not None:
                entries.append(_rest(_source(slot.name_node)))
        elif slot.is_receiver:
            entries.append(
                f"{cs.POSITIONAL_RECEIVER_THIS_PREFIX}{_source(slot.name_node)}"
            )
        else:
            entries.append(_optional(_source(slot.name_node), slot.has_default))
    return entries


_EXTRACTORS: dict[cs.SupportedLanguage, Callable[[Node], list[str] | None]] = {
    cs.SupportedLanguage.JS: _js_ts,
    cs.SupportedLanguage.TS: _js_ts,
    cs.SupportedLanguage.TSX: _js_ts,
    cs.SupportedLanguage.GO: _go,
    cs.SupportedLanguage.RUST: _rust,
    cs.SupportedLanguage.PHP: _php,
    cs.SupportedLanguage.JAVA: _java,
    cs.SupportedLanguage.CSHARP: _csharp,
}


def declared_positional_params(
    node: Node, language: cs.SupportedLanguage | None
) -> list[str] | None:
    """The definition's parameters with their optionality, or None.

    None for a language not read here (Python has its own extractor), for a
    node without a parameter list of that language's shape, and for a list
    holding a child this module cannot count.
    """
    extractor = _EXTRACTORS.get(language) if language is not None else None
    if extractor is None:
        return None
    try:
        return extractor(node)
    except _Unreadable:
        return None
