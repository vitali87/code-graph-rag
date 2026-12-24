"""Declared parameters of a callable, in declaration order (issue #1804).

This is deliberately NOT the taint-flow slot table (`_lean_parameter_slots`,
`_py_positional_param_names`). Those answer "which parameter does positional
argument N bind to", so they stop at the first variadic, drop `self`/`cls` and
hide keyword-only parameters -- all correct for their purpose and all wrong for
a node that represents what a function declares. The two questions stay apart
so neither helper has to carry a flag that changes its meaning.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from ..services import IngestorProtocol
from ..types_defs import CSharpCallShape
from . import param_slots as ps
from .csharp.utils import (
    type_parameter_constraints,
    type_parameter_names,
    written_parameter_type,
)
from .lean import utils as lean_utils
from .param_slots import c_family_parameter_list
from .utils import safe_decode_text


class DeclaredParameter(NamedTuple):
    """One formal parameter as the source declares it."""

    name: str
    index: int
    start_line: int
    start_col: int
    type_name: str | None
    is_variadic: bool
    has_default: bool


_PY_IMPLICIT_RECEIVERS = frozenset({cs.PY_KEYWORD_SELF, cs.PY_KEYWORD_CLS})


def python_declared_parameters(
    func_node: Node, *, has_receiver: bool = True
) -> list[DeclaredParameter]:
    """Every formal parameter a Python function declares, in source order.

    With `has_receiver`, a `self`/`cls` that is the FIRST BINDING is excluded
    -- it is the receiver, not a parameter the caller supplies, and it is 20%
    of all slots in this repo. "First binding" rather than first child: a
    comment can precede it. The CALLER decides `has_receiver`: a name alone
    cannot, because `def callback(self, value)` at module level and a
    `@staticmethod` both declare an explicit `self` that a caller supplies.
    The bare `*` and `/` separators bind nothing and take no index. `*args`
    and `**kwargs` are one parameter each, flagged variadic, annotated or not.

    `index` is the declaration position AFTER that exclusion. The owner's
    `param_types` list keeps the receiver (an empty string in first place on
    a method), so on such a method `param_types[index + 1]` is this
    parameter's annotation and on a function `param_types[index]` is. Each
    node also carries its own `type_name`, so nothing needs that join.
    """
    slots = ps.python_param_slots(func_node)
    if not slots:
        return []
    declared: list[DeclaredParameter] = []
    seen_binding = False
    for slot in slots:
        if slot.is_unreadable or slot.name_node is None:
            continue
        if not (name := safe_decode_text(slot.name_node)):
            continue
        first_binding, seen_binding = not seen_binding, True
        if has_receiver and first_binding and name in _PY_IMPLICIT_RECEIVERS:
            continue
        declared.append(
            DeclaredParameter(
                name=name,
                index=len(declared),
                start_line=slot.name_node.start_point[0] + 1,
                start_col=slot.name_node.start_point[1],
                type_name=safe_decode_text(slot.type_node) if slot.type_node else None,
                is_variadic=slot.is_variadic,
                has_default=slot.has_default,
            )
        )
    return declared


# --- Shared shape for the other languages -----------------------------------
#
# Every enumerator below walks the declaration in source order and advances
# one position per slot a CALLER supplies. A slot that binds no simple name
# (an unnamed C parameter, a JS destructuring pattern, Rust `_` or a tuple
# pattern, a Lua `...`) keeps its position and yields no entry, so the indices
# after it still agree with the source and with the owner's `param_types`.
# A receiver that no caller supplies (Rust `self`, a TypeScript `this`
# parameter, Java's `C this`) takes no position at all, the same policy as
# Python's `self`. Go's receiver is a separate field and Lua's `:` receiver is
# implicit, so neither ever appears in the list.


def _decode_type(node: Node | None) -> str | None:
    return safe_decode_text(node) if node is not None else None


def _slot_type_name(
    slot: ps.ParamSlot,
    format_type: Callable[[ps.ParamSlot], str | None] | None,
) -> str | None:
    if format_type is not None:
        return format_type(slot) or None
    if slot.type_text is not None:
        return slot.type_text or None
    return _decode_type(slot.type_node) or None


def _project_declared(
    slots: list[ps.ParamSlot] | None,
    *,
    skip_receivers: bool = True,
    format_type: Callable[[ps.ParamSlot], str | None] | None = None,
    filter_name: Callable[[Node | None], Node | None] | None = None,
) -> list[DeclaredParameter]:
    if not slots:
        return []
    declared: list[DeclaredParameter] = []
    index = 0
    for slot in slots:
        if slot.is_unreadable or (skip_receivers and slot.is_receiver):
            continue
        name_node = filter_name(slot.name_node) if filter_name else slot.name_node
        if name_node is not None and (name := safe_decode_text(name_node)):
            declared.append(
                DeclaredParameter(
                    name=name,
                    index=index,
                    start_line=name_node.start_point[0] + 1,
                    start_col=name_node.start_point[1],
                    type_name=_slot_type_name(slot, format_type),
                    is_variadic=slot.is_variadic,
                    has_default=slot.has_default,
                )
            )
        index += 1
    return declared


# --- Go ----------------------------------------------------------------------


def _go_binding(ident: Node | None) -> Node | None:
    if ident is None or safe_decode_text(ident) == cs.CHAR_UNDERSCORE:
        return None
    return ident


def _go_type(slot: ps.ParamSlot) -> str | None:
    text = _decode_type(slot.type_node)
    return f"{cs.LANG_ELLIPSIS}{text or ''}" if slot.is_variadic else text


def go_declared_parameters(func_node: Node) -> list[DeclaredParameter]:
    """`a, b int` is two slots of one type; `opts ...Opt` one variadic slot.

    The receiver lives in the `receiver` field, never in `parameters`. A
    blank `_` binds nothing and a type-only slot (`func f(int)`) has no
    identifier; both keep their position.
    """
    return _project_declared(
        ps.go_param_slots(func_node),
        format_type=_go_type,
        filter_name=_go_binding,
    )


# --- JavaScript / TypeScript -------------------------------------------------


def _js_ts_type(slot: ps.ParamSlot) -> str | None:
    # A `type_annotation` is `: T`; the type is what follows the colon.
    raw = _decode_type(slot.type_node)
    return (raw.lstrip(cs.CHAR_COLON).strip() or None) if raw else None


def js_ts_declared_parameters(func_node: Node) -> list[DeclaredParameter]:
    """A TS typed parameter wraps the real pattern, so it is unwrapped: that
    is what lets `...rest: T[]` flag variadic, `c: T = 1` flag default and
    a `this: T` parameter take no slot. A single-parameter arrow (`x => x`)
    has a `parameter` field and no list."""
    return _project_declared(
        ps.js_ts_param_slots(func_node),
        format_type=_js_ts_type,
    )


# --- C / C++ -----------------------------------------------------------------


def c_cpp_declared_parameters(func_node: Node) -> list[DeclaredParameter]:
    """`type_name` is the declared type specifier without the declarator's
    pointer or reference marks (`const char *b` -> `char`), the same reading
    `extract_type_facts` gives a C/C++ return type. A C `...` and an unnamed
    parameter keep their positions; a pack (`Args&&... args`) is one variadic
    slot. A C++ C-style `...` is an anonymous token and takes no position."""
    return _project_declared(ps.c_cpp_param_slots(func_node))


# --- Java --------------------------------------------------------------------


def _java_type(slot: ps.ParamSlot) -> str | None:
    if slot.is_variadic:
        return (
            f"{safe_decode_text(slot.type_node)}{cs.LANG_ELLIPSIS}"
            if slot.type_node is not None
            else None
        )
    return _decode_type(slot.type_node)


def java_declared_parameters(func_node: Node) -> list[DeclaredParameter]:
    """`String... xs` is one variadic slot typed `String...`, matching the
    owner's `param_types`; `C this` is the receiver and takes no slot."""
    return _project_declared(ps.java_param_slots(func_node), format_type=_java_type)


# --- C# ----------------------------------------------------------------------


def _csharp_type(slot: ps.ParamSlot) -> str | None:
    if slot.is_variadic:
        return f"{cs.CSHARP_PARAMS_PREFIX}{safe_decode_text(slot.type_node)}"
    return _decode_type(slot.type_node)


def csharp_declared_parameters(func_node: Node) -> list[DeclaredParameter]:
    """`params T[] rest` is not wrapped in a `parameter`: the grammar inlines
    it as a bare `array_type` followed by a bare `identifier`, so the type
    opens the variadic slot and the next identifier names it. An extension
    method's `this C self` IS caller-supplied (`c.E(x)` or `E(c, x)`) and
    keeps its slot."""
    raw_slots = ps.csharp_param_slots(func_node)
    if not raw_slots:
        return []
    slots = [
        slot for slot in raw_slots if not (slot.is_variadic and slot.name_node is None)
    ]
    return _project_declared(slots, skip_receivers=False, format_type=_csharp_type)


def csharp_call_shape(func_node: Node) -> CSharpCallShape:
    """The arity bounds and staticness C# bare-call binding checks, the type
    parameters a generic method declares, which shadow its class's, and
    what overload ranking weighs: how each parameter is passed, and whether
    the method overrides a virtual one."""
    params = csharp_declared_parameters(func_node)
    modifiers = {
        safe_decode_text(child)
        for child in func_node.children
        if child.type == cs.TS_CSHARP_MODIFIER
    }
    modes = csharp_parameter_modes(func_node)
    return CSharpCallShape(
        required=sum(not (p.has_default or p.is_variadic) for p in params),
        variadic=any(p.is_variadic for p in params),
        is_static=cs.TS_CSHARP_MODIFIER_STATIC in modifiers,
        type_parameters=type_parameter_names(
            func_node.child_by_field_name(cs.TS_CSHARP_FIELD_TYPE_PARAMETERS)
        ),
        constraints=type_parameter_constraints(func_node),
        names=tuple(p.name for p in params),
        returns=_csharp_return_text(func_node),
        modes=modes if any(modes) else (),
        overrides=cs.TS_CSHARP_MODIFIER_OVERRIDE in modifiers,
        types=tuple(written_parameter_type(p.type_name or "") for p in params),
    )


def csharp_parameter_modes(func_node: Node) -> tuple[str, ...]:
    """How each declared parameter is passed, in declared order: `ref`,
    `out`, `in` or `ref readonly`, "" by value (a `params` tail is)."""
    slots = ps.csharp_param_slots(func_node)
    if not slots:
        return ()
    return tuple(
        "" if slot.is_variadic else _passing_mode(slot.raw_node)
        for slot in slots
        if not slot.is_unreadable
    )


def _passing_mode(param: Node) -> str:
    # `ref readonly int x` -> "ref readonly"; `this`, `scoped` say nothing
    # of how an argument is passed.
    return " ".join(
        text
        for child in param.children
        if child.type == cs.TS_CSHARP_MODIFIER
        and (text := safe_decode_text(child) or "") in cs.CSHARP_PASSING_MODIFIERS
    )


def _csharp_return_text(func_node: Node) -> str:
    # The return type a C# method declares, as written; "" for none (a
    # constructor, an operator's implicit one).
    returns = func_node.child_by_field_name(cs.TS_CSHARP_FIELD_RETURNS)
    if returns is None:
        returns = func_node.child_by_field_name(cs.FIELD_TYPE)
    return (safe_decode_text(returns) or "") if returns is not None else ""


# --- Lua ---------------------------------------------------------------------


def lua_declared_parameters(func_node: Node) -> list[DeclaredParameter]:
    """Bare identifiers; a trailing `...` binds no name and keeps its
    position. A `function obj:m()` receiver is implicit and never listed."""
    return _project_declared(ps.lua_param_slots(func_node))


# --- Scala -------------------------------------------------------------------


def scala_declared_parameters(func_node: Node) -> list[DeclaredParameter]:
    """Every parameter list of a curried `def f(a: Int)(b: Int)(implicit c: C)`
    in order -- the taint table reads only the first, because only that one
    maps to a call site's `arg:<index>`; a declaration has them all. A
    repeated parameter (`xs: Int*`) is flagged by its type node."""
    return _project_declared(ps.scala_param_slots(func_node, all_lists=True))


# --- Rust --------------------------------------------------------------------


def rust_declared_parameters(func_node: Node) -> list[DeclaredParameter]:
    """`&self` (a `self_parameter`) and `self: Box<Self>` (a `parameter` whose
    pattern is `self`) are the receiver and take no slot. `&mut d`, `ref e`
    and `mut g` unwrap to their identifier; a tuple or struct pattern and
    `_` bind no single name and keep their position. A closure's list holds
    bare identifiers and bare patterns beside `parameter` nodes."""
    return _project_declared(ps.rust_param_slots(func_node))


# --- PHP ---------------------------------------------------------------------


def php_declared_parameters(func_node: Node) -> list[DeclaredParameter]:
    """The name is the identifier without its `$` sigil, as Field nodes
    record a promoted property, so `private int $x` names the same thing
    from both labels. The taint table keeps the sigil because it matches
    the parameter against in-body uses; a node does not."""
    return _project_declared(ps.php_param_slots(func_node))


# --- Dart --------------------------------------------------------------------


def dart_declared_parameters(func_node: Node) -> list[DeclaredParameter]:
    """Optional-positional `[b = 'x']` and named `{required b}` groups wrap
    their parameters in `optional_formal_parameters`; Dart requires the
    group to come last, so flattening keeps every position. The default
    value is a SIBLING of the parameter (`formal_parameter = literal`), not
    a child. `this.x` binds the field's name and carries no type of its own.
    """
    return _project_declared(ps.dart_param_slots(func_node))


# --- Lean --------------------------------------------------------------------


def lean_declared_parameters(func_node: Node) -> list[DeclaredParameter]:
    """Every name a declaration's binders bind, in order: `(a b : Nat)` is
    two parameters of one type, `{α : Type}` and `[inst : Monad m]` one each,
    and `[Monad m]`, which binds no name, takes a place and no entry. A name
    is read by Lean's rule, so `h₁` is `h₁`."""
    declared: list[DeclaredParameter] = []
    index = 0
    for binder in lean_utils.lean_binders(func_node):
        type_node = binder.child_by_field_name(cs.LEAN_FIELD_TYPE)
        type_name = lean_utils.lean_text(type_node)
        has_default = binder.child_by_field_name("default") is not None
        names = lean_utils.lean_binder_names(binder)
        if not names:
            index += 1
            continue
        for name_node in names:
            name = lean_utils.lean_node_name(name_node)
            if name:
                declared.append(
                    DeclaredParameter(
                        name=name,
                        index=index,
                        start_line=name_node.start_point[0] + 1,
                        start_col=name_node.start_point[1],
                        type_name=type_name,
                        is_variadic=False,
                        has_default=has_default,
                    )
                )
            index += 1
    return declared


_ENUMERATORS: dict[cs.SupportedLanguage, Callable[[Node], list[DeclaredParameter]]] = {
    cs.SupportedLanguage.GO: go_declared_parameters,
    cs.SupportedLanguage.JS: js_ts_declared_parameters,
    cs.SupportedLanguage.TS: js_ts_declared_parameters,
    cs.SupportedLanguage.TSX: js_ts_declared_parameters,
    cs.SupportedLanguage.C: c_cpp_declared_parameters,
    cs.SupportedLanguage.CPP: c_cpp_declared_parameters,
    cs.SupportedLanguage.JAVA: java_declared_parameters,
    cs.SupportedLanguage.CSHARP: csharp_declared_parameters,
    cs.SupportedLanguage.LUA: lua_declared_parameters,
    cs.SupportedLanguage.SCALA: scala_declared_parameters,
    cs.SupportedLanguage.RUST: rust_declared_parameters,
    cs.SupportedLanguage.PHP: php_declared_parameters,
    cs.SupportedLanguage.DART: dart_declared_parameters,
    cs.SupportedLanguage.LEAN: lean_declared_parameters,
}


class PendingParameterType(NamedTuple):
    """A parameter's annotation, held until every file's types are registered."""

    parameter_qn: str
    module_qn: str
    type_name: str
    # The owning file's relative path. Scoped re-ingestion discards the facts
    # of files it re-parses by THIS, not by module_qn: `foo.py` and
    # `foo/__init__.py` share a module qn, and keying on it dropped the
    # unchanged file's facts along with the re-parsed one's.
    path: str


def declared_parameters(
    func_node: Node, language: cs.SupportedLanguage | None, *, has_receiver: bool
) -> list[DeclaredParameter]:
    """Per-language dispatch. A missing entry means "not covered" (SQL),
    never "no parameters". Only Python needs `has_receiver`: everywhere else
    the receiver is either outside the list or a distinct node shape."""
    if language == cs.SupportedLanguage.PYTHON:
        return python_declared_parameters(func_node, has_receiver=has_receiver)
    enumerator = _ENUMERATORS.get(language) if language is not None else None
    return enumerator(func_node) if enumerator is not None else []


def emit_declared_parameters(
    ingestor: IngestorProtocol,
    sink: list[PendingParameterType] | None,
    label: cs.NodeLabel,
    qualified_name: str,
    module_qn: str | None,
    func_node: Node,
    language: cs.SupportedLanguage | None,
    owner_props: dict,
    *,
    has_receiver: bool,
) -> int:
    """Parameter nodes and HAS_PARAMETER edges for one Function or Method.

    `has_receiver` is the call site's knowledge: a Method's first binding is
    the receiver unless the method is static; a Function's never is.

    Gated on the capture selection the same way `link_contracts` is: a
    filtering sink that would drop the edge must not receive the node either,
    or the Parameter is orphaned. Returns the number of parameters emitted.
    """
    rel_gate = getattr(ingestor, "rel_enabled", None)
    if callable(rel_gate) and not rel_gate(cs.RelationshipType.HAS_PARAMETER):
        return 0
    declared = declared_parameters(func_node, language, has_receiver=has_receiver)
    if not declared:
        return 0
    path = owner_props.get(cs.KEY_PATH)
    absolute_path = owner_props.get(cs.KEY_ABSOLUTE_PATH)
    owner = (label.value, cs.KEY_QUALIFIED_NAME, qualified_name)
    for param in declared:
        param_qn = f"{qualified_name}{cs.SEPARATOR_DOT}{param.index}"
        props: dict = {
            cs.KEY_QUALIFIED_NAME: param_qn,
            cs.KEY_NAME: param.name,
            cs.KEY_INDEX: param.index,
            cs.KEY_START_LINE: param.start_line,
            cs.KEY_START_COL: param.start_col,
            cs.KEY_IS_VARIADIC: param.is_variadic,
            cs.KEY_HAS_DEFAULT: param.has_default,
        }
        if path is not None:
            props[cs.KEY_PATH] = path
        if absolute_path is not None:
            props[cs.KEY_ABSOLUTE_PATH] = absolute_path
        if param.type_name:
            props[cs.KEY_TYPE_NAME] = param.type_name
        ingestor.ensure_node_batch(cs.NodeLabel.PARAMETER, props)
        ingestor.ensure_relationship_batch(
            owner,
            cs.RelationshipType.HAS_PARAMETER,
            (cs.NodeLabel.PARAMETER.value, cs.KEY_QUALIFIED_NAME, param_qn),
            properties={cs.KEY_INDEX: param.index},
        )
        if (
            sink is not None
            and module_qn is not None
            and param.type_name
            and isinstance(path, str)
        ):
            sink.append(
                PendingParameterType(param_qn, module_qn, param.type_name, path)
            )
    return len(declared)


__all__ = [
    "DeclaredParameter",
    "PendingParameterType",
    "c_cpp_declared_parameters",
    "c_family_parameter_list",
    "csharp_call_shape",
    "csharp_declared_parameters",
    "csharp_parameter_modes",
    "dart_declared_parameters",
    "declared_parameters",
    "emit_declared_parameters",
    "go_declared_parameters",
    "java_declared_parameters",
    "js_ts_declared_parameters",
    "lean_declared_parameters",
    "lua_declared_parameters",
    "php_declared_parameters",
    "python_declared_parameters",
    "rust_declared_parameters",
    "scala_declared_parameters",
]
