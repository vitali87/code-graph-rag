"""Which functions of a file take part in callable-argument flow.

A function that invokes a parameter (`def run_callback(fn): return fn()`)
gets an edge to every callable its callers pass in, but the edge is derived
from bindings recorded while walking the CALLERS' files. An incremental run
that re-parses such a function's file must walk those callers too, and,
through a parameter a caller only forwards (`def wrap(cb): return
run_callback(cb)`), their callers in turn (issue #2911). A function that
returns one (`def factory(): return make()`, make returning a closure that
invokes its parameter) brings in its callers the same way: finalize follows
`factory()(handler)` through factory's walk to the closure (issue #3781).

Forwarding is read by position, as the call pass binds it: `wrap(ctx, cb)`
handing `ctx` on to `run(ctx, fn)` forwards nothing unless `run` invokes
its first parameter.

The other direction holds too (issue #3781). A call site that gains, changes
or loses a callback moves an edge that starts in the receiver's file, which
holds no edge into the call site and so is no dependent of it; and a closure
call (`make()(cb)`) starts in the caller's file but is followed through the
factory's walk. So a re-parsed file also brings in the files its closure
calls go through, and an edited file whose calls may have changed brings in
the receivers it hands a function to (`FlowCallees`).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from ..language_spec import LANGUAGE_SPECS
from ..types_defs import GoFlowScan, JsonValue, ResultRow
from .cpp import utils as cpp_utils
from .go import utils as go_utils
from .handlers import get_handler
from .utils import (
    callable_parameter_indices,
    cpp_parameter_names,
    go_parameter_names,
    js_ts_parameter_names,
    python_parameter_names,
    safe_decode_text,
)

# The call pass records a pass-through argument (`run_callback(cb)` with `cb`
# the caller's own parameter) in every flow language, so each is scanned for
# one with its own parameter reader.
_PARAMETER_NAMES: dict[cs.SupportedLanguage, Callable[[Node], list[str]]] = {
    cs.SupportedLanguage.PYTHON: python_parameter_names,
    cs.SupportedLanguage.GO: go_parameter_names,
    cs.SupportedLanguage.C: cpp_parameter_names,
    cs.SupportedLanguage.CPP: cpp_parameter_names,
    **dict.fromkeys(cs.JS_TS_LANGUAGES, js_ts_parameter_names),
}
# Where the call pass reads what a closure call goes through: Python's
# `factory()(cb)`, and a `f = factory(); f(cb)` alias in each language
# whose returns it reads.
_CHAINED_LANGUAGES = frozenset({cs.SupportedLanguage.PYTHON})
_ALIAS_LANGUAGES = frozenset(
    {
        cs.SupportedLanguage.PYTHON,
        cs.SupportedLanguage.GO,
        cs.SupportedLanguage.C,
        cs.SupportedLanguage.CPP,
        *cs.JS_TS_LANGUAGES,
    }
)
# The languages whose returns the call pass reads, and those whose imports
# can alias a name.
_RETURN_LANGUAGES = _ALIAS_LANGUAGES
_ALIASING_LANGUAGES = frozenset({cs.SupportedLanguage.PYTHON, *cs.JS_TS_LANGUAGES})
_CALLS = frozenset({cs.TS_PY_CALL, cs.TS_CALL_EXPRESSION})
# The field naming the member a callee reaches through its receiver:
# `registry.run` (Python), `api.run` (JS/TS), `pkg.Run` (Go), `obj.run` and
# `ns::run` (C++).
_MEMBERS = {
    cs.TS_PY_ATTRIBUTE: cs.TS_PY_FIELD_ATTRIBUTE,
    cs.TS_MEMBER_EXPRESSION: cs.FIELD_PROPERTY,
    cs.TS_SELECTOR_EXPRESSION: cs.FIELD_FIELD,
    cs.TS_CPP_FIELD_EXPRESSION: cs.FIELD_FIELD,
    cs.TS_CPP_QUALIFIED_IDENTIFIER: cs.FIELD_NAME,
}
# What the call pass reads a return as (`_returned_names`,
# `_returned_call_names`): a name or member handed back, or, in Python, the
# function a returned call calls.
_RETURNED = frozenset(
    {
        cs.TS_PY_IDENTIFIER,
        cs.TS_PY_ATTRIBUTE,
        cs.TS_SELECTOR_EXPRESSION,
        cs.TS_DOT_INDEX_EXPRESSION,
        cs.TS_CPP_QUALIFIED_IDENTIFIER,
        cs.TS_CPP_FIELD_EXPRESSION,
    }
)
# Languages without an interface fingerprint whose callback call sites are
# tracked by a dedicated call-site fingerprint (issue #3835).
CALL_SITE_FINGERPRINT_LANGUAGES = frozenset(
    {cs.SupportedLanguage.GO, cs.SupportedLanguage.CPP}
)
_FN_LITERAL_MARKER = "<fn>"
_FLOW_STATE_VERSION = 2
_GO_IMPORT_SPEC = "import_spec"
_CPP_PREPROC_INCLUDE = "preproc_include"
_CPP_USING_DECLARATION = "using_declaration"
_CPP_NAMESPACE_ALIAS = "namespace_alias_definition"
_CPP_COMPOUND_LITERAL_EXPRESSION = "compound_literal_expression"
_CPP_ADDRESS_OF = "&"
_PY_SCOPE_BOUNDARY_TYPES = frozenset(
    {
        cs.TS_PY_FUNCTION_DEFINITION,
        cs.TS_PY_CLASS_DEFINITION,
        cs.TS_PY_LAMBDA,
        cs.TS_PY_DECORATED_DEFINITION,
    }
)
# A function written in place as an argument.
_FUNCTION_LITERALS = frozenset(
    {
        cs.TS_PY_LAMBDA,
        cs.TS_ARROW_FUNCTION,
        cs.TS_FUNCTION_EXPRESSION,
        cs.TS_GO_FUNC_LITERAL,
        cs.TS_CPP_LAMBDA_EXPRESSION,
    }
)
# `x = factory(...)` in each flow language, as `_factory_bindings` reads it:
# the binding node, the field of the name and the field of the call.
_BINDINGS = {
    cs.TS_PY_ASSIGNMENT: (cs.TS_FIELD_LEFT, cs.TS_FIELD_RIGHT),
    cs.TS_VARIABLE_DECLARATOR: (cs.FIELD_NAME, cs.FIELD_VALUE),
    cs.TS_CPP_INIT_DECLARATOR: (cs.TS_FIELD_DECLARATOR, cs.FIELD_VALUE),
    cs.TS_GO_SHORT_VAR_DECLARATION: (cs.TS_FIELD_LEFT, cs.TS_FIELD_RIGHT),
}
# A parameter slot of a callee: its position, its name for a keyword
# argument, or any slot at all.
Slot = int | str | None


class _Forward(NamedTuple):
    # A call handing on the function's own parameter at `parameter`, at the
    # callee's `position` or as its `keyword`.
    callee: str
    position: int | None
    keyword: str | None
    parameter: int


class _Function(NamedTuple):
    name: str
    parameters: tuple[str, ...]
    # The positions of the parameters it invokes.
    invoked: frozenset[int]
    forwards: tuple[_Forward, ...]
    # The simple names it returns, and those whose call it returns.
    returned: frozenset[str]
    called: frozenset[str]


class _Handed(NamedTuple):
    # One argument a call hands on: at `position` or as `keyword`, a name
    # (`handler`, `obj.method`) or, with no name, a function written in place.
    callee: str
    position: int | None
    keyword: str | None
    name: str | None


class _CallSiteHanded(NamedTuple):
    # Richer handed-argument record for Go/C++ call-site fingerprinting
    # (issue #3835), kept separate from `_Handed` so `FileCalls` stays in
    # lockstep with the Rust engine's Go flow scan (`go_file_flow`).
    callee: str
    position: int | None
    keyword: str | None
    name: str | None
    callee_text: str = ""
    arg_text: str = ""
    is_param: bool = False
    factory_texts: tuple[str, ...] = ()
    caller: str = ""


class FileCalls(NamedTuple):
    # What a file's calls name: the factories whose result they call
    # (`factory()(cb)`, `f = factory(); f(cb)`), each argument they hand a
    # callee, the locals the file assigns (`b = handler; run(b)`), and the
    # dotted attribute call names (`spec.handler()`) for Python callable-field
    # closure.
    factories: frozenset[str]
    handed: tuple[_Handed, ...]
    assigned: frozenset[str]
    attr_calls: frozenset[str] = frozenset()


class CallSiteScan(NamedTuple):
    # Call-site fingerprint inputs for Go and C++ files (issue #3835):
    # factories, detailed handed arguments, called `(var, factory_callee_text)`
    # alias bindings, Go/C++ import/include bindings, and callable class/struct
    # names matching `CYPHER_FLOW_CALLABLE_NAMES` (`Class` nodes only).
    factories: frozenset[str]
    handed: tuple[_CallSiteHanded, ...]
    factory_bindings: frozenset[tuple[str, str]] = frozenset()
    import_bindings: tuple[tuple[str, str], ...] = ()
    callable_classes: frozenset[str] = frozenset()


class FlowNames:
    """The functions taking part in callable flow, by simple name: the
    parameter slots a callback handed to each reaches an invocation through,
    and those returning one."""

    __slots__ = ("positions", "keywords", "producers", "_names")

    def __init__(
        self,
        positions: Mapping[str, Collection[int]],
        keywords: Mapping[str, Collection[str]],
        producers: frozenset[str],
    ) -> None:
        self.positions = positions
        self.keywords = keywords
        self.producers = producers
        self._names: frozenset[str] | None = None

    @property
    def names(self) -> frozenset[str]:
        """Every name holding a slot or among the producers, built on first
        use and kept: the closure asks it of every re-parsed file each round.
        The settle reads only `takes` of the names it is still growing."""
        if self._names is None:
            self._names = frozenset(self.positions) | self.producers
        return self._names

    def takes(self, name: str, slot: Slot) -> bool:
        """Whether a callback handed to `name` at `slot` reaches an
        invocation."""
        if slot is None:
            return name in self.positions
        if isinstance(slot, int):
            return slot in self.positions.get(name, ())
        return slot in self.keywords.get(name, ())


NO_FLOW = FlowNames({}, {}, frozenset())


class FileFlowFunctions:
    """The functions of one file that invoke a parameter, and those that may
    hand one on: forward a parameter into such a function, or return one.
    Also what the file's calls hand on, and the factories whose result it
    calls."""

    __slots__ = (
        "functions",
        "classes",
        "ctor_specs",
        "_root",
        "_language",
        "_aliases",
        "_calls",
        "_call_sites",
    )

    def __init__(
        self,
        function_nodes: Iterable[Node],
        language: cs.SupportedLanguage,
        root: Node,
        class_nodes: Iterable[Node] = (),
    ) -> None:
        functions: list[_Function] = []
        aliases = _import_aliases(root) if language in _ALIASING_LANGUAGES else {}
        reads_returns = language in _RETURN_LANGUAGES
        parameter_names = _PARAMETER_NAMES.get(language)
        spec = LANGUAGE_SPECS.get(language)
        # A nested scope's returns are its own, as the call pass reads them
        # (`_flow_scope_boundaries`).
        scopes = frozenset(
            {
                cs.TS_PY_DECORATED_DEFINITION,
                *(spec.function_node_types if spec else ()),
                *(spec.class_node_types if spec else ()),
            }
        )
        # A C++ definition names itself in its declarator and a JS/TS arrow
        # function through the variable it is bound to.
        handler = get_handler(language)
        for func_node in function_nodes:
            name = handler.extract_function_name(func_node)
            if not name:
                continue
            parameters = tuple(parameter_names(func_node)) if parameter_names else ()
            returned, called = (
                _returned_names(func_node, scopes, aliases, language)
                if reads_returns
                else (frozenset(), frozenset())
            )
            functions.append(
                _Function(
                    name,
                    parameters,
                    frozenset(callable_parameter_indices(func_node, language).values()),
                    _forwards(func_node, parameters, aliases),
                    returned,
                    called,
                )
            )
        self.functions = tuple(functions)
        class_list = tuple(class_nodes)
        self.classes = frozenset(
            name
            for class_node in class_list
            if (name_node := class_node.child_by_field_name(cs.FIELD_NAME)) is not None
            and (name := safe_decode_text(name_node))
        )
        self.ctor_specs = (
            _extract_python_ctor_specs(class_list)
            if language == cs.SupportedLanguage.PYTHON
            else {}
        )
        self._root: Node | None = root
        self._language = language
        self._aliases = aliases
        self._calls: FileCalls | None = None
        self._call_sites: CallSiteScan | None = None

    @classmethod
    def read(
        cls,
        functions: Iterable[_Function],
        classes: Iterable[str],
        language: cs.SupportedLanguage,
        calls: FileCalls,
    ) -> FileFlowFunctions:
        """A file whose functions, classes and calls were read already, as
        the engine reads a Go file (`go_file_flow`): it holds no tree."""
        flow = cls.__new__(cls)
        flow.functions = tuple(functions)
        flow.classes = frozenset(classes)
        flow.ctor_specs = {}
        flow._root = None
        flow._language = language
        flow._aliases = {}
        flow._calls = calls
        flow._call_sites = None
        return flow

    @property
    def language(self) -> cs.SupportedLanguage:
        return self._language

    @property
    def calls(self) -> FileCalls:
        """What the file's calls name, read on first use: most re-parsed
        files are neither edited nor in a language with closure calls."""
        if self._calls is None:
            if self._root is None:
                return FileCalls(frozenset(), (), frozenset())
            self._calls = _file_calls(self._root, self._aliases, self._language)
        return self._calls

    def call_sites(self) -> CallSiteScan | None:
        """Detailed call-site scan for Go/C++ fingerprinting when a parsed
        tree is retained; None for engine-read flows that hold no tree."""
        if self._call_sites is None:
            if self._root is None:
                return None
            self._call_sites = _call_site_scan(
                self._root, self._aliases, self._language
            )
        return self._call_sites

    @property
    def has_closure_calls(self) -> bool:
        """Whether the call pass reads a closure call in this language."""
        return self._language in _ALIAS_LANGUAGES

    @property
    def invokers(self) -> frozenset[str]:
        return frozenset(fn.name for fn in self.functions if fn.invoked)

    def forwarders(self, flow: FlowNames) -> set[str]:
        """Simple names of the functions that forward a parameter into a
        slot of a function `flow` holds."""
        return {fn.name for fn in self.functions if _reached(fn, flow)}

    def producers(self, flow: FlowNames) -> set[str]:
        """Simple names of the functions that return a function `flow`
        holds, or what a call to one returns.

        `factory()(handler)` binds `cb` of the closure `invoke` that make
        returns when factory is `return make()`: finalize reaches the closure
        through facade.py's record of factory's return, so a caller of
        factory and the file defining it walk again with make's
        (issue #3781).
        """
        names = flow.names
        return {
            fn.name
            for fn in self.functions
            if not (fn.returned.isdisjoint(names) and fn.called.isdisjoint(names))
        }

    def relays(self, flow: FlowNames) -> set[str]:
        """The functions that hand a flow function on, as forwarders or
        producers."""
        return self.forwarders(flow) | self.producers(flow)

    def names(self, flow: FlowNames) -> frozenset[str]:
        return self.invokers | self.relays(flow)

    def takes(self, name: str, slot: Slot, flow: FlowNames) -> bool:
        """Whether a function `name` here gets a callback handed at `slot`
        to an invocation: its own, or one it forwards the slot to."""
        for fn in self.functions:
            if fn.name != name:
                continue
            reached = fn.invoked | _reached(fn, flow)
            if slot is None and (reached or fn.name in self.producers(flow)):
                return True
            if isinstance(slot, int) and slot in reached:
                return True
            if isinstance(slot, str) and slot in {fn.parameters[i] for i in reached}:
                return True
        return False

    def returns(self, name: str, callables: Collection[str] | None = None) -> bool:
        """Whether a function `name` here returns a name or a call's result,
        which a closure call through it (`name()(cb)`) calls. When `callables`
        is given, at least one returned or return-called name must name a
        callable in the project (skipping getters returning struct fields)."""
        for fn in self.functions:
            if fn.name != name:
                continue
            targets = fn.returned | fn.called
            if not targets:
                continue
            if (
                callables is None
                or self._language not in CALL_SITE_FINGERPRINT_LANGUAGES
                or not targets.isdisjoint(callables)
            ):
                return True
        return False

    def named(self, name: str) -> list[_Function]:
        return [fn for fn in self.functions if fn.name == name]


_CtorSpec = tuple[tuple[str, ...], tuple[tuple[str, str], ...]]


def _py_init_method(class_body: Node) -> Node | None:
    for child in class_body.children:
        candidate = child
        if candidate.type == cs.TS_PY_DECORATED_DEFINITION:
            candidate = candidate.child_by_field_name(cs.FIELD_DEFINITION) or candidate
        if candidate.type != cs.TS_PY_FUNCTION_DEFINITION:
            continue
        name_node = candidate.child_by_field_name(cs.FIELD_NAME)
        if name_node is not None and safe_decode_text(name_node) == cs.PY_METHOD_INIT:
            return candidate
    return None


def _py_init_param_attrs(
    init_node: Node, params: set[str]
) -> tuple[tuple[str, str], ...]:
    body = init_node.child_by_field_name(cs.FIELD_BODY)
    if body is None or not params:
        return ()
    self_prefix = f"{cs.PY_KEYWORD_SELF}{cs.SEPARATOR_DOT}"
    renames: dict[str, str] = {}
    stack = list(body.children)
    while stack:
        node = stack.pop()
        if node.type in _PY_SCOPE_BOUNDARY_TYPES:
            continue
        if node.type == cs.TS_PY_ASSIGNMENT:
            _record_self_attr_assign(node, self_prefix, params, renames)
        stack.extend(node.children)
    return tuple(sorted(renames.items()))


def _record_self_attr_assign(
    node: Node, self_prefix: str, params: set[str], renames: dict[str, str]
) -> None:
    left = node.child_by_field_name(cs.TS_FIELD_LEFT)
    right = node.child_by_field_name(cs.TS_FIELD_RIGHT)
    if (
        left is None
        or right is None
        or left.type != cs.TS_PY_ATTRIBUTE
        or right.type != cs.TS_PY_IDENTIFIER
    ):
        return
    left_text = safe_decode_text(left)
    param = safe_decode_text(right)
    if left_text and left_text.startswith(self_prefix) and param in params:
        attr = left_text[len(self_prefix) :]
        if attr and attr != param:
            renames[param] = attr


def _py_annotated_fields(class_body: Node) -> tuple[str, ...]:
    names: list[str] = []
    for child in class_body.children:
        if child.type != cs.TS_PY_EXPRESSION_STATEMENT or not child.named_children:
            continue
        stmt = child.named_children[0]
        if (
            stmt.type != cs.TS_PY_ASSIGNMENT
            or stmt.child_by_field_name(cs.FIELD_TYPE) is None
        ):
            continue
        left = stmt.child_by_field_name(cs.TS_FIELD_LEFT)
        if (
            left is not None
            and left.type == cs.TS_PY_IDENTIFIER
            and (name := safe_decode_text(left))
        ):
            names.append(name)
    return tuple(names)


def _extract_python_ctor_specs(class_nodes: Iterable[Node]) -> dict[str, _CtorSpec]:
    specs: dict[str, _CtorSpec] = {}
    for class_node in class_nodes:
        name_node = class_node.child_by_field_name(cs.FIELD_NAME)
        body = class_node.child_by_field_name(cs.FIELD_BODY)
        if (
            name_node is None
            or body is None
            or not (name := safe_decode_text(name_node))
        ):
            continue
        if (init_node := _py_init_method(body)) is not None:
            params = tuple(
                p for p in python_parameter_names(init_node) if p != cs.PY_KEYWORD_SELF
            )
            specs[name] = (params, _py_init_param_attrs(init_node, set(params)))
        elif fields := _py_annotated_fields(body):
            specs[name] = (fields, ())
    return specs


def go_file_flow(scan: GoFlowScan) -> FileFlowFunctions:
    """A Go file as the engine read it (`go_engine.go_flow_scans`), as
    `FileFlowFunctions` reads it from the file's tree. No Go argument is a
    keyword, and Go returns no call's result the scan reads."""
    functions, classes, factories, handed, assigned = scan
    # Each forward and handed argument crosses in its tuple's own fields, so
    # it is made as it is: a sync reads tens of thousands of them.
    return FileFlowFunctions.read(
        [
            _Function(
                name,
                tuple(parameters),
                frozenset(invoked),
                tuple(map(_Forward._make, forwards)),
                frozenset(returned),
                frozenset(),
            )
            for name, parameters, invoked, forwards, returned in functions
        ],
        classes,
        cs.SupportedLanguage.GO,
        FileCalls(
            frozenset(factories),
            tuple(map(_Handed._make, handed)),
            frozenset(assigned),
        ),
    )


def _reached(fn: _Function, flow: FlowNames) -> set[int]:
    # The parameters of `fn` it forwards into a slot `flow` holds.
    return {
        forward.parameter
        for forward in fn.forwards
        if flow.takes(
            forward.callee,
            forward.position if forward.position is not None else forward.keyword,
        )
    }


def _record_flow_slots(
    positions: dict[str, set[int]],
    keywords: dict[str, set[str]],
    fn: _Function,
    slots: Iterable[int],
) -> bool:
    slot_set = set(slots)
    held = positions.setdefault(fn.name, set())
    fresh = slot_set - held
    held |= fresh
    held_kw = keywords.setdefault(fn.name, set())
    fresh_kw = {fn.parameters[i] for i in slot_set if i < len(fn.parameters)} - held_kw
    held_kw |= fresh_kw
    return bool(fresh or fresh_kw)


def _produces_flow_name(fn: _Function, names: set[str]) -> bool:
    return not fn.returned.isdisjoint(names) or not fn.called.isdisjoint(names)


def _settle_flow_step(
    functions: Iterable[_Function],
    positions: dict[str, set[int]],
    keywords: dict[str, set[str]],
    producers: set[str],
    flow: FlowNames,
) -> bool:
    grown = False
    # Every name that holds a slot or produces one, kept as each grows: built
    # once per step, not once per function, which made a step quadratic in
    # the functions a large sync re-parses.
    names = {*positions, *producers}
    for fn in functions:
        if reached := _reached(fn, flow):
            if _record_flow_slots(positions, keywords, fn, reached):
                grown = True
            names.add(fn.name)
        if fn.name not in producers and _produces_flow_name(fn, names):
            producers.add(fn.name)
            names.add(fn.name)
            grown = True
    return grown


def settled_flow_names(files: Iterable[FileFlowFunctions]) -> FlowNames:
    """The flow functions of `files`, grown until none adds a slot: a
    wrapper read before the function it forwards into is read again once
    that function's slot is known."""
    functions = [fn for file in files for fn in file.functions]
    positions: dict[str, set[int]] = {}
    keywords: dict[str, set[str]] = {}
    producers: set[str] = set()

    for fn in functions:
        if fn.invoked:
            _record_flow_slots(positions, keywords, fn, fn.invoked)
    flow = FlowNames(positions, keywords, frozenset())
    while _settle_flow_step(functions, positions, keywords, producers, flow):
        flow = FlowNames(positions, keywords, frozenset(producers))
    return FlowNames(
        {name: frozenset(slots) for name, slots in positions.items()},
        {name: frozenset(slots) for name, slots in keywords.items()},
        frozenset(producers),
    )


class FlowSettler:
    """`settled_flow_names` over files handed in again as their set grows,
    which the closure does each round (issue #3781): settling the whole set
    from nothing each time read every function of a thousand re-parsed files
    a hundred times over in one sync of golang/tools.

    Each answer resumes from the last, and a function is read again only
    when a name it forwards into gains a slot or a name it returns starts to
    hand a callback on. Every rule only adds, and each is read again
    whenever what it reads grows, so the answer is the one a settle from
    nothing gives over the same files. A set that drops a file settles from
    nothing."""

    __slots__ = (
        "_files",
        "_positions",
        "_keywords",
        "_producers",
        "_names",
        "_forwarding",
        "_returning",
        "_pending",
        "_live",
        "_answer",
    )

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self._files: dict[int, FileFlowFunctions] = {}
        self._positions: dict[str, set[int]] = {}
        self._keywords: dict[str, set[str]] = {}
        self._producers: set[str] = set()
        # Every name holding a slot or among the producers.
        self._names: set[str] = set()
        # The functions to read again when a name gains a slot (those that
        # forward into it) and when it starts to hand one on (those that
        # return it or its call).
        self._forwarding: dict[str, list[_Function]] = {}
        self._returning: dict[str, list[_Function]] = {}
        self._pending: list[_Function] = []
        # The slots as they grow, for `_reached`, and the last answer, kept
        # until something grows: the closure asks again each round.
        self._live = FlowNames(self._positions, self._keywords, frozenset())
        self._answer: FlowNames | None = None

    def settle(self, files: Iterable[FileFlowFunctions]) -> FlowNames:
        """The flow names of `files`, as `settled_flow_names` gives them."""
        given = {id(file): file for file in files}
        if any(ident not in given for ident in self._files):
            self._reset()
        for ident, file in given.items():
            if ident not in self._files:
                self._files[ident] = file
                self._add(file)
        while self._pending:
            self._read(self._pending.pop())
        if self._answer is None:
            self._answer = FlowNames(
                {name: frozenset(slots) for name, slots in self._positions.items()},
                {name: frozenset(slots) for name, slots in self._keywords.items()},
                frozenset(self._producers),
            )
        return self._answer

    def _add(self, file: FileFlowFunctions) -> None:
        for fn in file.functions:
            for forward in fn.forwards:
                self._forwarding.setdefault(forward.callee, []).append(fn)
            for name in fn.returned | fn.called:
                self._returning.setdefault(name, []).append(fn)
            if fn.invoked:
                self._record(fn, fn.invoked)
            self._pending.append(fn)

    def _read(self, fn: _Function) -> None:
        if reached := _reached(fn, self._live):
            self._record(fn, reached)
        if fn.name not in self._producers and _produces_flow_name(fn, self._names):
            self._producers.add(fn.name)
            self._answer = None
            self._name(fn.name)

    def _record(self, fn: _Function, slots: Iterable[int]) -> None:
        if _record_flow_slots(self._positions, self._keywords, fn, slots):
            self._answer = None
            self._pending.extend(self._forwarding.get(fn.name, ()))
        self._name(fn.name)

    def _name(self, name: str) -> None:
        # A name new among the names may make those returning it producers.
        if name not in self._names:
            self._names.add(name)
            self._pending.extend(self._returning.get(name, ()))


def flow_caller_paths(
    rows: Iterable[ResultRow], holders: Mapping[str, Collection[str]]
) -> list[str]:
    """The callers among `rows` that hold an edge into one of the flow
    functions `holders` names for each holder file (issue #3781).

    Every flow edge out of a holder starts at a function that invokes a
    parameter, and is written from the bindings of the calls resolved to it,
    or to a function forwarding into it or returning it, which the loop
    reaches by name in turn. A caller of something else in the file records
    none. A closure is named by its position (`anonymous_3_4`, `lambda_3_4`),
    not by a name the holder's scan reads, and an alias call of it
    (`make()(cb)`) seeds it, so an edge into such a name keeps its caller
    too.
    """
    simple = {
        path: {_simple_name(name) for name in names} for path, names in holders.items()
    }
    return sorted(
        {
            caller
            for row in rows
            if isinstance(caller := row.get(cs.KEY_CALLER_PATH), str)
            and caller
            and isinstance(target_path := row.get(cs.KEY_TARGET_PATH), str)
            and isinstance(target_name := row.get(cs.KEY_TARGET_NAME), str)
            and (
                _simple_name(target_name) in simple.get(target_path, ())
                or any(character.isdigit() for character in target_name)
            )
        }
    )


class _Need(Enum):
    # Why a file defining a name must walk with the re-parse.
    # A call there hands the name a callback that may be new: the receiver's
    # edge starts in its file.
    RECEIVER = auto()
    # A closure call goes through the name (`name()(cb)`): finalize reads
    # what it returns from its file's walk.
    FACTORY = auto()
    # Both: a closure call that may be new reaches the closure's own edges.
    NEW_FACTORY = auto()


class FlowCallees:
    """The files a re-parse must bring in for the flow edges its call sites
    start or move in other files (issue #3781).

    Fed the re-parsed files' scans (`reparsed`, `lost`), it names what to
    look up (`ask`); fed each name's definitions (`answer`), it notes them
    and asks in turn for what each hands on (a forwarder's receiver, a
    factory's own factory). Once nothing is left to ask, `joined` judges
    every definition against the flow names settled over all of them: a
    receiver joins when the slot it is handed reaches an invocation, a
    factory when it returns something a closure call can call.
    """

    __slots__ = ("_asked", "_pending", "_seen", "_found", "_joined")

    def __init__(self) -> None:
        self._asked: set[tuple[str, _Need, Slot]] = set()
        self._pending: set[tuple[str, _Need, Slot]] = set()
        self._seen: set[str] = set()
        self._found: set[tuple[str, str, _Need, Slot]] = set()
        self._joined: set[str] = set()

    def reparsed(
        self,
        key: str,
        flow: FileFlowFunctions,
        edited: bool,
        changed: bool,
        functions: Collection[str],
    ) -> None:
        """Note a file the re-parse walks. Its closure calls always need
        their factories. When it is `edited`, each callee it hands a local
        it assigns needs walking, as the fingerprint keeps only the local's
        name; when its calls may have `changed` (an edit the interface
        fingerprint sees or has no rules for, a new file), each callee it
        hands a function to does: one written in place, or a name among
        `functions` (the names the project defines)."""
        if key in self._seen:
            return
        self._seen.add(key)
        if flow.has_closure_calls:
            need = _Need.NEW_FACTORY if changed else _Need.FACTORY
            self._want((name, need, None) for name in flow.calls.factories)
        if not edited:
            return
        calls = flow.calls
        assigned_triggers = flow.language not in CALL_SITE_FINGERPRINT_LANGUAGES
        self._want_handed_receivers(calls, assigned_triggers, changed, functions)
        if changed:
            self._want_forward_receivers(flow)

    def _want_handed_receivers(
        self,
        calls: FileCalls,
        assigned_triggers: bool,
        changed: bool,
        functions: Collection[str],
    ) -> None:
        for handed in calls.handed:
            by_assigned = assigned_triggers and handed.name in calls.assigned
            by_changed = changed and (handed.name is None or handed.name in functions)
            if by_assigned or by_changed:
                slot = (
                    handed.position if handed.position is not None else handed.keyword
                )
                self._want([(handed.callee, _Need.RECEIVER, slot)])

    def _want_forward_receivers(self, flow: FileFlowFunctions) -> None:
        for fn in flow.functions:
            for forward in fn.forwards:
                slot = (
                    forward.position
                    if forward.position is not None
                    else forward.keyword
                )
                self._want([(forward.callee, _Need.RECEIVER, slot)])

    def noted(self, key: str) -> bool:
        return key in self._seen

    def lost(self, names: Iterable[str]) -> None:
        """The names a deleted or changed file's old edges reached: a
        callback it handed one may be gone."""
        self._want((name, _Need.RECEIVER, None) for name in names)

    def ask(self) -> list[str]:
        """The names whose definitions are wanted next, each asked once."""
        return sorted({name for name, _need, _slot in self._pending})

    def answer(
        self,
        definitions: Iterable[tuple[str, str]],
        scanned: Mapping[str, FileFlowFunctions | None],
    ) -> None:
        """Note each (path, name) definition of an asked name, and ask for
        what it hands on."""
        pending, self._pending = self._pending, set()
        self._asked |= pending
        wants: dict[str, set[tuple[_Need, Slot]]] = {}
        for name, need, slot in pending:
            wants.setdefault(name, set()).add((need, slot))
        for path, name in definitions:
            if (flow := scanned.get(path)) is None:
                continue
            for need, slot in wants.get(name, ()):
                self._found.add((path, name, need, slot))
                for fn in flow.named(name):
                    self._want(_handed_on(fn, need, slot))

    def returned_names(
        self, scanned: Mapping[str, FileFlowFunctions | None]
    ) -> set[str]:
        """The names returned or return-called by factory candidates in
        `_found`, so the caller can verify at least one is a real callable."""
        names: set[str] = set()
        for path, name, need, _slot in self._found:
            if need == _Need.RECEIVER or (flow := scanned.get(path)) is None:
                continue
            for fn in flow.named(name):
                names.update(fn.returned)
                names.update(fn.called)
        return names

    def joined(
        self,
        scanned: Mapping[str, FileFlowFunctions | None],
        flow_names: FlowNames,
        callables: Collection[str] | None = None,
    ) -> set[str]:
        """The files of the definitions found that a walk is owed, not
        named before."""
        joined = {
            path
            for path, name, need, slot in self._found
            if (flow := scanned.get(path)) is not None
            and (
                flow.takes(name, slot, flow_names)
                if need == _Need.RECEIVER
                else flow.returns(name, callables)
            )
        }
        fresh, self._joined = joined - self._joined, self._joined | joined
        return fresh

    def _want(self, wants: Iterable[tuple[str, _Need, Slot]]) -> None:
        for want in wants:
            if want not in self._asked:
                self._pending.add(want)


def _handed_on(fn: _Function, need: _Need, slot: Slot) -> list[tuple[str, _Need, Slot]]:
    """What `fn`, wanted for `need` at `slot`, needs looked up in turn: a
    receiver the callees it forwards that slot to, a factory the factories
    whose result it returns, and a new closure call the closures too."""
    if need == _Need.RECEIVER:
        return [
            (
                forward.callee,
                _Need.RECEIVER,
                forward.position if forward.position is not None else forward.keyword,
            )
            for forward in fn.forwards
            if slot is None
            or forward.parameter == slot
            or (
                isinstance(slot, str)
                and forward.parameter < len(fn.parameters)
                and fn.parameters[forward.parameter] == slot
            )
        ]
    wants = [(name, need, None) for name in fn.called | fn.returned]
    if need == _Need.NEW_FACTORY:
        wants += [(name, _Need.RECEIVER, None) for name in fn.returned]
    return wants


def handed_names(files: Iterable[FileFlowFunctions]) -> set[str]:
    """The names `files`' calls hand on, to tell the callables among them."""
    return {
        handed.name
        for file in files
        for handed in file.calls.handed
        if handed.name is not None
    }


def defined_names(files: Iterable[FileFlowFunctions]) -> set[str]:
    names: set[str] = set()
    for file in files:
        names.update(fn.name for fn in file.functions)
        names.update(file.classes)
    return names


def _simple_name(name: str) -> str:
    # A C++ definition can name itself with its scope (`Registry::run`).
    return name.rpartition(cs.SEPARATOR_DOUBLE_COLON)[2].rpartition(cs.SEPARATOR_DOT)[2]


def _import_aliases(root: Node) -> dict[str, str]:
    # `from registry import run_callback as invoke`, `import { runCallback as
    # invoke } from './registry'`: a call of `invoke` resolves to the name the
    # flow knows the function by.
    aliases: dict[str, str] = {}
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in (cs.TS_PY_ALIASED_IMPORT, cs.TS_IMPORT_SPECIFIER):
            name = node.child_by_field_name(cs.FIELD_NAME)
            alias = node.child_by_field_name(cs.FIELD_ALIAS)
            if name is not None and alias is not None:
                original = safe_decode_text(name)
                if (local := safe_decode_text(alias)) and original:
                    aliases[local] = original.rpartition(cs.SEPARATOR_DOT)[2]
            continue
        stack.extend(node.children)
    return aliases


def _written_name(node: Node, aliases: Mapping[str, str]) -> str | None:
    """The simple name a callee or returned value is written with: a member
    by its own name (`registry.make` is `make`), a bare name by the name its
    module defines when an import aliased it."""
    if (field := _MEMBERS.get(node.type)) is not None:
        member = node.child_by_field_name(field)
        return _written_name(member, {}) if member is not None else None
    text = safe_decode_text(node)
    return aliases.get(text, text) if text else None


def _arguments(call: Node) -> list[tuple[int | None, str | None, Node]]:
    """A call's arguments as the call pass splits them
    (`_split_call_arguments`): each positional one at its index among the
    argument list's named children that are not keywords, each keyword's
    value under its name; casts and `.bind()` peeled off
    (`_peel_bound_callable`)."""
    arguments = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    found: list[tuple[int | None, str | None, Node]] = []
    position = 0
    for argument in arguments.named_children if arguments is not None else ():
        if argument.type == cs.TS_PY_KEYWORD_ARGUMENT:
            name = argument.child_by_field_name(cs.FIELD_NAME)
            value = argument.child_by_field_name(cs.FIELD_VALUE)
            if (
                value is not None
                and name is not None
                and (keyword := safe_decode_text(name))
            ):
                found.append((None, keyword, _peel(value)))
            continue
        found.append((position, None, _peel(argument)))
        position += 1
    return found


def _forwards(
    func_node: Node, parameters: tuple[str, ...], aliases: Mapping[str, str]
) -> tuple[_Forward, ...]:
    """The calls `func_node` hands one of its `parameters` to, as an
    argument by itself (`run_callback(cb)`, `run_callback(fn=cb)`)."""
    body = func_node.child_by_field_name(cs.FIELD_BODY)
    if not parameters or body is None:
        return ()
    index = {name: i for i, name in enumerate(parameters)}
    forwards: list[_Forward] = []
    stack = [body]
    while stack:
        node = stack.pop()
        stack.extend(node.children)
        if node.type not in _CALLS:
            continue
        callee = node.child_by_field_name(cs.FIELD_FUNCTION)
        if callee is None or not (name := _written_name(callee, aliases)):
            continue
        for position, keyword, value in _arguments(node):
            if (
                value.type == cs.TS_PY_IDENTIFIER
                and (parameter := index.get(safe_decode_text(value) or "")) is not None
            ):
                forwards.append(_Forward(name, position, keyword, parameter))
    return tuple(forwards)


def _returned_names(
    func_node: Node,
    scopes: frozenset[str],
    aliases: Mapping[str, str],
    language: cs.SupportedLanguage | None = None,
) -> tuple[frozenset[str], frozenset[str]]:
    """The simple names `func_node`'s own returns hand back (`return invoke`,
    `return r.run`), and those whose call they return (`return make()`,
    Python's only, as the call pass reads them)."""
    returned: set[str] = set()
    called: set[str] = set()
    stack = list(func_node.children)
    while stack:
        node = stack.pop()
        if node.type in scopes:
            continue
        stack.extend(node.children)
        if node.type != cs.TS_PY_RETURN_STATEMENT:
            continue
        for raw_value in node.named_children:
            _record_return_value(raw_value, aliases, returned, called, language)
    return frozenset(returned), frozenset(called)


def _record_return_value(
    raw_value: Node,
    aliases: Mapping[str, str],
    returned: set[str],
    called: set[str],
    language: cs.SupportedLanguage | None = None,
) -> None:
    unwrapped = _unwrap_single_expression_list(raw_value)
    if unwrapped is None:
        return
    value: Node | None = _peel(unwrapped)
    into = returned
    if value.type == cs.TS_PY_CALL:
        value = value.child_by_field_name(cs.FIELD_FUNCTION)
        into = called
    if (
        value is None
        or value.type not in _RETURNED
        or not (name := _written_name(value, aliases))
    ):
        return
    # In Go, a bare identifier bound as a parameter, receiver, named result, or
    # local variable shadows any package-level function of that name (`EXACT`
    # resolution rejects it in `_record_returned_callable`); skipping locally
    # bound names avoids mistaking `return err` / `return f` for a factory.
    if (
        language == cs.SupportedLanguage.GO
        and value.type == cs.TS_PY_IDENTIFIER
        and go_utils.binds_locally(value, name)
    ):
        return
    into.add(name)


def _unwrap_single_expression_list(node: Node) -> Node | None:
    if node.type != cs.TS_GO_EXPRESSION_LIST:
        return node
    if any(c.type == cs.CHAR_COMMA for c in node.children):
        return None
    exprs = [c for c in node.named_children if c.type != cs.TS_COMMENT]
    return exprs[0] if len(exprs) == 1 else None


class _ScopeScanState:
    __slots__ = (
        "aliases",
        "chained",
        "handed",
        "assigned",
        "attr_calls",
        "bound_by_scope",
        "bound_text_by_scope",
        "called_by_scope",
        "params_by_scope",
        "fn_name_by_scope",
        "parent_scope",
    )

    def __init__(self, aliases: Mapping[str, str]) -> None:
        self.aliases = aliases
        self.chained: set[str] = set()
        self.handed: list[tuple[int, _CallSiteHanded]] = []
        self.assigned: set[str] = set()
        self.attr_calls: set[str] = set()
        self.bound_by_scope: dict[int, dict[str, set[str]]] = {}
        self.bound_text_by_scope: dict[int, dict[str, set[str]]] = {}
        self.called_by_scope: dict[int, set[str]] = {}
        self.params_by_scope: dict[int, set[str]] = {}
        self.fn_name_by_scope: dict[int, str] = {}
        self.parent_scope: dict[int, int] = {}

    def is_enclosing_param(self, scope_id: int, name: str) -> bool:
        cur: int | None = scope_id
        while cur is not None:
            if name in self.params_by_scope.get(cur, ()):
                return True
            cur = self.parent_scope.get(cur)
        return False

    def enclosing_function_name(self, scope_id: int) -> str:
        cur: int | None = scope_id
        while cur is not None:
            if name := self.fn_name_by_scope.get(cur):
                return name
            cur = self.parent_scope.get(cur)
        return ""

    def factory_texts_for(self, scope_id: int, callee_text: str) -> tuple[str, ...]:
        if "." in callee_text or "::" in callee_text:
            return ()
        found: set[str] = set()
        cur: int | None = scope_id
        while cur is not None:
            if bound := self.bound_text_by_scope.get(cur):
                if texts := bound.get(callee_text):
                    found |= texts
                    break
            cur = self.parent_scope.get(cur)
        return tuple(sorted(found))


def _record_binding_node(
    node: Node,
    state: _ScopeScanState,
    scope_id: int,
) -> None:
    bound = state.bound_by_scope.setdefault(scope_id, {})
    bound_text = state.bound_text_by_scope.setdefault(scope_id, {})
    for variable, factory, factory_text in _binding(node, state.aliases):
        bound.setdefault(variable, set()).add(factory)
        bound_text.setdefault(variable, set()).add(factory_text)
        if node.type != cs.TS_CPP_INIT_DECLARATOR:
            state.assigned.add(variable)
    if (
        node.type == cs.TS_PY_ASSIGNMENT
        and (target := node.child_by_field_name(cs.TS_FIELD_LEFT)) is not None
        and target.type == cs.TS_PY_IDENTIFIER
        and (text := safe_decode_text(target))
    ):
        state.assigned.add(text)


def _handed_arg_entry(
    callee_name: str,
    callee_text: str,
    position: int | None,
    keyword: str | None,
    value: Node,
    state: _ScopeScanState,
    scope_id: int,
) -> _CallSiteHanded | None:
    if value.type in _FUNCTION_LITERALS:
        return _CallSiteHanded(
            callee_name, position, keyword, None, callee_text, _FN_LITERAL_MARKER
        )
    if (value.type == cs.TS_PY_IDENTIFIER or value.type in _MEMBERS) and (
        argument := _written_name(value, state.aliases)
    ):
        arg_text = safe_decode_text(value) or argument
        is_param = value.type == cs.TS_PY_IDENTIFIER and state.is_enclosing_param(
            scope_id, arg_text
        )
        return _CallSiteHanded(
            callee_name, position, keyword, argument, callee_text, arg_text, is_param
        )
    if (
        value.type == _CPP_COMPOUND_LITERAL_EXPRESSION
        and (type_node := value.child_by_field_name(cs.FIELD_TYPE)) is not None
        and (type_name := _written_name(type_node, state.aliases))
    ):
        arg_text = safe_decode_text(value) or type_name
        return _CallSiteHanded(
            callee_name, position, keyword, type_name, callee_text, arg_text
        )
    return None


def _record_handed_args(
    node: Node,
    callee_name: str,
    callee_text: str,
    state: _ScopeScanState,
    scope_id: int,
) -> None:
    for position, keyword, value in _arguments(node):
        entry = _handed_arg_entry(
            callee_name, callee_text, position, keyword, value, state, scope_id
        )
        if entry is not None:
            state.handed.append((scope_id, entry))


def _record_call_node(
    node: Node,
    state: _ScopeScanState,
    scope_id: int,
) -> None:
    callee = node.child_by_field_name(cs.FIELD_FUNCTION)
    if callee is None:
        return
    if callee.type == cs.TS_PY_IDENTIFIER and (text := safe_decode_text(callee)):
        state.called_by_scope.setdefault(scope_id, set()).add(text)
    if (
        callee.type == cs.TS_PY_ATTRIBUTE
        and (attr := callee.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)) is not None
        and (attr_text := safe_decode_text(attr))
    ):
        state.attr_calls.add(attr_text)
    inner = callee
    while inner is not None and inner.type in _CALLS:
        inner = inner.child_by_field_name(cs.FIELD_FUNCTION)
    if (
        inner is not callee
        and inner is not None
        and (inner_name := _written_name(inner, state.aliases))
    ):
        state.chained.add(inner_name)
    if name := _written_name(callee, state.aliases):
        callee_text = safe_decode_text(callee) or name
        _record_handed_args(node, name, callee_text, state, scope_id)


def _resolve_aliased_factories(
    state: _ScopeScanState,
) -> tuple[set[str], set[tuple[str, str]]]:
    aliased: set[str] = set()
    bindings: set[tuple[str, str]] = set()
    for scope_id, called_names in state.called_by_scope.items():
        _collect_scope_aliases(state, scope_id, called_names, aliased, bindings)
    return aliased, bindings


def _collect_scope_aliases(
    state: _ScopeScanState,
    scope_id: int,
    called_names: set[str],
    aliased: set[str],
    bindings: set[tuple[str, str]],
) -> None:
    cur: int | None = scope_id
    while cur is not None:
        if bound := state.bound_by_scope.get(cur):
            bound_text = state.bound_text_by_scope.get(cur, {})
            for variable in called_names & bound.keys():
                aliased.update(bound[variable])
                bindings.update((variable, ft) for ft in bound_text.get(variable, ()))
        cur = state.parent_scope.get(cur)


def _cpp_namespace_name(namespace: Node) -> str | None:
    if (name_node := namespace.child_by_field_name(cs.KEY_NAME)) is not None:
        return safe_decode_text(name_node)
    for child in namespace.children:
        if child.type in (
            cs.CppNodeType.NAMESPACE_IDENTIFIER,
            cs.CppNodeType.IDENTIFIER,
        ):
            return safe_decode_text(child)
    return None


def _cpp_enclosing_scopes(node: Node) -> list[str]:
    parts: list[str] = []
    cur = node.parent
    while cur is not None and cur.type != cs.CppNodeType.TRANSLATION_UNIT:
        if cur.type == cs.CppNodeType.NAMESPACE_DEFINITION:
            if ns := _cpp_namespace_name(cur):
                parts.extend(reversed(ns.split(cs.SEPARATOR_DOUBLE_COLON)))
        elif (
            cur.type in cs.CPP_TYPE_SPECIFIER_NODE_TYPES
            and (name := cur.child_by_field_name(cs.FIELD_NAME)) is not None
            and (text := cpp_utils.type_name_text(name))
        ):
            parts.append(text)
        cur = cur.parent
    parts.reverse()
    return parts


def _cpp_caller_identity(node: Node, fn_name: str) -> str:
    parts = _cpp_enclosing_scopes(node)
    if (qid := cpp_utils.out_of_class_qualified_name(node)) is not None and (
        owner := cpp_utils.extract_class_name_from_out_of_class_method_qualified(qid)
    ):
        parts.append(owner)
    parts.append(fn_name)
    return cs.SEPARATOR_DOUBLE_COLON.join(parts)


def _caller_identity(node: Node, language: cs.SupportedLanguage) -> str | None:
    if node.type in _FUNCTION_LITERALS:
        return None
    fn_name = get_handler(language).extract_function_name(node)
    if not fn_name:
        return None
    if language == cs.SupportedLanguage.GO:
        if go_utils.is_receiver_method(node) and (
            recv := go_utils.extract_receiver_type_name(node)
        ):
            return f"{recv}{cs.SEPARATOR_DOT}{fn_name}"
        return fn_name
    if language == cs.SupportedLanguage.CPP:
        return _cpp_caller_identity(node, fn_name)
    return fn_name


def _record_scope_metadata(
    node: Node,
    scope_id: int,
    state: _ScopeScanState,
    func_types: frozenset[str],
    language: cs.SupportedLanguage,
) -> None:
    if node.type not in func_types:
        return
    if (param_reader := _PARAMETER_NAMES.get(language)) is not None:
        state.params_by_scope[scope_id] = set(param_reader(node))
    if fn_name := _caller_identity(node, language):
        state.fn_name_by_scope[scope_id] = fn_name


def _scope_factories(
    root: Node,
    aliases: Mapping[str, str],
    language: cs.SupportedLanguage,
    scope_types: frozenset[str],
    func_types: frozenset[str],
) -> tuple[
    set[str], set[str], set[tuple[str, str]], list[_CallSiteHanded], set[str], set[str]
]:
    """Walk `root` keeping `bound`, `called`, and enclosing parameters per
    lexical scope so a variable bound in one function is not paired with an
    unrelated call in another, while nested closures still see enclosing
    bindings and parameters."""
    state = _ScopeScanState(aliases)
    stack: list[tuple[Node, int]] = [(root, 0)]
    next_scope = 1
    while stack:
        node, scope_id = stack.pop()
        if node is not root and node.type in scope_types:
            state.parent_scope[next_scope] = scope_id
            scope_id = next_scope
            next_scope += 1
            _record_scope_metadata(node, scope_id, state, func_types, language)
        stack.extend((child, scope_id) for child in node.children)
        if node.type in _BINDINGS:
            _record_binding_node(node, state, scope_id)
        if node.type in _CALLS:
            _record_call_node(node, state, scope_id)
    aliased, factory_bindings = (
        _resolve_aliased_factories(state)
        if language in _ALIAS_LANGUAGES
        else (set(), set())
    )
    resolved_handed = [
        handed._replace(
            factory_texts=state.factory_texts_for(scope_id, handed.callee_text),
            caller=state.enclosing_function_name(scope_id),
        )
        for scope_id, handed in state.handed
    ]
    return (
        state.chained,
        aliased,
        factory_bindings,
        resolved_handed,
        state.assigned,
        state.attr_calls,
    )


_GO_LEXICAL_SCOPES = frozenset(
    {
        cs.TS_GO_BLOCK,
        cs.TS_GO_IF_STATEMENT,
        cs.TS_GO_FOR_STATEMENT,
        cs.TS_GO_EXPRESSION_CASE,
        cs.TS_GO_TYPE_CASE,
        cs.TS_GO_COMMUNICATION_CASE,
        cs.TS_GO_DEFAULT_CASE,
    }
)


def _go_import_bindings(root: Node) -> tuple[tuple[str, str], ...]:
    bindings: list[tuple[str, str]] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == _GO_IMPORT_SPEC:
            if pair := _parse_go_import_spec(node):
                bindings.append(pair)
            continue
        stack.extend(node.children)
    return tuple(sorted(set(bindings)))


def _parse_go_import_spec(node: Node) -> tuple[str, str] | None:
    path_node = node.child_by_field_name(cs.KEY_PATH)
    if path_node is None:
        return None
    raw_path = (safe_decode_text(path_node) or "").strip('"`')
    if not raw_path:
        return None
    name_node = node.child_by_field_name(cs.FIELD_NAME)
    if name_node is not None:
        local = safe_decode_text(name_node) or ""
        if local == "_":
            return None
        return (local, raw_path) if local else None
    parts = raw_path.split("/")
    local = parts[-1]
    if len(parts) >= 2 and local.startswith("v") and local[1:].isdigit():
        local = parts[-2]
    return (local, raw_path) if local else None


def _cpp_import_bindings(root: Node) -> tuple[tuple[str, str], ...]:
    bindings: list[tuple[str, str]] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == _CPP_PREPROC_INCLUDE:
            if (p := node.child_by_field_name(cs.KEY_PATH)) is not None and (
                text := safe_decode_text(p)
            ):
                bindings.append(("#include", text))
            continue
        if node.type in (_CPP_USING_DECLARATION, _CPP_NAMESPACE_ALIAS):
            if text := safe_decode_text(node):
                bindings.append((node.type, " ".join(text.split())))
            continue
        stack.extend(node.children)
    return tuple(sorted(set(bindings)))


def _language_import_bindings(
    root: Node, language: cs.SupportedLanguage
) -> tuple[tuple[str, str], ...]:
    if language == cs.SupportedLanguage.GO:
        return _go_import_bindings(root)
    if language == cs.SupportedLanguage.CPP:
        return _cpp_import_bindings(root)
    return ()


def _scan_scoped_calls(
    root: Node, aliases: Mapping[str, str], language: cs.SupportedLanguage
) -> tuple[
    frozenset[str],
    list[_CallSiteHanded],
    frozenset[str],
    frozenset[str],
    frozenset[tuple[str, str]],
]:
    spec = LANGUAGE_SPECS.get(language)
    func_types = frozenset(spec.function_node_types) if spec else frozenset()
    scope_types = func_types
    if language == cs.SupportedLanguage.GO:
        scope_types = func_types | _GO_LEXICAL_SCOPES
    (
        chained,
        aliased,
        factory_bindings,
        handed,
        assigned,
        attr_calls,
    ) = _scope_factories(root, aliases, language, scope_types, func_types)
    factories: set[str] = set()
    if language in _CHAINED_LANGUAGES:
        factories |= chained
    if language in _ALIAS_LANGUAGES:
        factories |= aliased
    return (
        frozenset(factories),
        handed,
        frozenset(assigned),
        frozenset(attr_calls),
        frozenset(factory_bindings),
    )


def _file_calls(
    root: Node, aliases: Mapping[str, str], language: cs.SupportedLanguage
) -> FileCalls:
    """What the file's calls name (`FileCalls`), scoping alias bindings
    (`f = factory(); f(...)`) to their lexical scope."""
    factories, handed, assigned, attr_calls, _factory_bindings = _scan_scoped_calls(
        root, aliases, language
    )
    return FileCalls(
        factories,
        tuple(_Handed(h.callee, h.position, h.keyword, h.name) for h in handed),
        assigned,
        attr_calls,
    )


def _go_struct_names(root: Node) -> frozenset[str]:
    # In Go, `type_spec` covers interfaces (`Interface`) and defined types
    # (`Type`) as well as structs (`Class`); keep only structs so Go call-site
    # callables match `CYPHER_FLOW_CALLABLE_NAMES` (Function|Method|Class).
    names: set[str] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == cs.TS_GO_TYPE_SPEC:
            underlying = node.child_by_field_name(cs.FIELD_TYPE)
            if underlying is not None and underlying.type == cs.TS_GO_STRUCT_TYPE:
                name_node = node.child_by_field_name(cs.FIELD_NAME)
                if name_node is not None and (name := safe_decode_text(name_node)):
                    names.add(name)
            continue
        stack.extend(node.children)
    return frozenset(names)


def _call_site_scan(
    root: Node, aliases: Mapping[str, str], language: cs.SupportedLanguage
) -> CallSiteScan:
    factories, handed, _assigned, _attr_calls, factory_bindings = _scan_scoped_calls(
        root, aliases, language
    )
    return CallSiteScan(
        factories,
        tuple(handed),
        factory_bindings,
        _language_import_bindings(root, language),
        _go_struct_names(root) if language == cs.SupportedLanguage.GO else frozenset(),
    )


def extract_file_calls(root: Node, language: cs.SupportedLanguage) -> CallSiteScan:
    """Extract `CallSiteScan` directly from a parsed AST without querying
    function definitions (used when recording Go/C++ call-site fingerprints)."""
    aliases = _import_aliases(root) if language in _ALIASING_LANGUAGES else {}
    return _call_site_scan(root, aliases, language)


def _qualify_expr(
    text: str, import_map: Mapping[str, tuple[str, ...]], dot_imports: tuple[str, ...]
) -> str:
    if "." in text:
        head, tail = text.split(".", 1)
        if paths := import_map.get(head):
            return f"{'|'.join(paths)}::{tail}"
    elif dot_imports and text != _FN_LITERAL_MARKER:
        return f"{'|'.join(dot_imports)}::{text}"
    return text


def _qualify_callee_with_factories(
    handed: _CallSiteHanded,
    import_map: Mapping[str, tuple[str, ...]],
    dot_imports: tuple[str, ...],
) -> str:
    callee = _qualify_expr(handed.callee_text, import_map, dot_imports)
    if not handed.factory_texts:
        return callee
    factories = ",".join(
        _qualify_expr(ft, import_map, dot_imports) for ft in handed.factory_texts
    )
    return f"{callee}[{factories}]"


def call_site_fingerprint(calls: CallSiteScan, callables: Collection[str]) -> str:
    """Digest of a Go or C++ file's callback call sites (issue #3835).

    Hashes the sorted unique (callee[factory_bindings], argument position,
    argument) triples whose argument names a callable in `callables`, is a
    function literal, or forwards an enclosing parameter, qualified by relevant
    Go imports (and C++ includes/usings when callback sites exist), plus called
    factory-alias `(var, factory)` bindings. A comment or unrelated edit keeps
    the digest, while gaining, retargeting, swapping, or dropping a callback or
    factory binding moves it.
    """
    import_map: dict[str, list[str]] = {}
    dot_imports: list[str] = []
    cpp_directives: list[str] = []
    for key, val in calls.import_bindings:
        if key == ".":
            dot_imports.append(val)
        elif key in ("#include", _CPP_USING_DECLARATION, _CPP_NAMESPACE_ALIAS):
            cpp_directives.append(f"{key}\t{val}")
        else:
            import_map.setdefault(key, []).append(val)
    frozen_imports = {k: tuple(sorted(v)) for k, v in import_map.items()}
    frozen_dots = tuple(sorted(dot_imports))
    entries = sorted(
        {
            (
                handed.caller,
                _qualify_callee_with_factories(handed, frozen_imports, frozen_dots),
                handed.position,
                _qualify_expr(handed.arg_text, frozen_imports, frozen_dots),
            )
            for handed in calls.handed
            if handed.position is not None
            and (handed.name is None or handed.name in callables or handed.is_param)
        }
    )
    parts = [
        f"{caller}\t{callee}\t{position}\t{arg}"
        for caller, callee, position, arg in entries
    ]
    parts.extend(f"factory\t{name}" for name in sorted(calls.factories))
    parts.extend(
        f"factory_bind\t{var}\t{_qualify_expr(ftext, frozen_imports, frozen_dots)}"
        for var, ftext in sorted(calls.factory_bindings)
    )
    if parts and cpp_directives:
        parts.extend(sorted(cpp_directives))
    return hashlib.sha256("\n".join(parts).encode(cs.ENCODING_UTF8)).hexdigest()


def _binding(node: Node, aliases: Mapping[str, str]) -> list[tuple[str, str, str]]:
    """The (name, factory_simple, factory_text) a `name = factory(...)` binding pairs."""
    name_field, value_field = _BINDINGS[node.type]
    left = node.child_by_field_name(name_field)
    right = node.child_by_field_name(value_field)
    if left is None or right is None:
        return []
    if node.type == cs.TS_GO_SHORT_VAR_DECLARATION:
        return _go_binding(left, right, aliases)
    right = _uncast(right)
    if (
        left.type == cs.TS_PY_IDENTIFIER
        and right.type in _CALLS
        and (variable := safe_decode_text(left))
        and (function := right.child_by_field_name(cs.FIELD_FUNCTION)) is not None
        and (factory := _written_name(function, aliases))
    ):
        return [(variable, factory, safe_decode_text(function) or factory)]
    return []


def _go_binding(
    left: Node, right: Node, aliases: Mapping[str, str]
) -> list[tuple[str, str, str]]:
    left_items = [c for c in left.named_children if c.type != cs.TS_COMMENT]
    right_items = [c for c in right.named_children if c.type != cs.TS_COMMENT]
    bindings: list[tuple[str, str, str]] = []
    for name_node, call in zip(left_items, right_items):
        if (
            name_node.type == cs.TS_PY_IDENTIFIER
            and call.type == cs.TS_CALL_EXPRESSION
            and (variable := safe_decode_text(name_node))
            and (function := call.child_by_field_name(cs.FIELD_FUNCTION)) is not None
            and (factory := _written_name(function, aliases))
        ):
            bindings.append((variable, factory, safe_decode_text(function) or factory))
    return bindings


def _peel_cpp_address_of(node: Node) -> Node | None:
    if node.type != cs.TS_CPP_POINTER_EXPRESSION:
        return None
    operator = node.child_by_field_name(cs.FIELD_OPERATOR)
    argument = node.child_by_field_name(cs.CPP_FIELD_ARGUMENT)
    if (
        operator is not None
        and argument is not None
        and safe_decode_text(operator) == _CPP_ADDRESS_OF
    ):
        return argument
    return None


def _peel(node: Node) -> Node:
    # `handler as Fn`, `handler.bind(this)`, `&handler`: the call pass hands
    # `handler` on.
    while True:
        node = _uncast(node)
        if (pointed := _peel_cpp_address_of(node)) is not None:
            node = pointed
            continue
        if node.type != cs.TS_CALL_EXPRESSION:
            return node
        function = node.child_by_field_name(cs.FIELD_FUNCTION)
        if function is None or function.type != cs.TS_MEMBER_EXPRESSION:
            return node
        method = function.child_by_field_name(cs.FIELD_PROPERTY)
        target = function.child_by_field_name(cs.FIELD_OBJECT)
        if safe_decode_text(method) not in cs.JS_FUNCTION_PROTOTYPE_METHODS or (
            target is None
        ):
            return node
        node = target


def _uncast(node: Node) -> Node:
    # `return handler as Fn` hands back `handler` (`_unwrap_ts_cast`).
    while node.type in cs.TS_CAST_WRAPPER_TYPES and (inner := node.named_child(0)):
        node = inner
    return node


class CtorMeta(NamedTuple):
    """Constructor parameter metadata for one Python class, persisted so
    incremental callable-field closure can map positional/keyword arguments
    and locate declaring files (issue #3835)."""

    path: str
    params: tuple[str, ...]
    param_attrs: tuple[tuple[str, str], ...]
    bases: tuple[str, ...]


@dataclass
class FlowState:
    """Per-project persisted callable-flow closure state (issue #3835).

    Records:
    - `field_sites`: Python file -> {(class_qn, field_name)} constructed with a
      callable argument.
    - `field_calls`: Python file -> {field_name} invoked as an unresolved
      dotted call (`spec.handler()`).
    - `field_ctors`: Python class_qn -> `CtorMeta` (declaring file, ctor param
      order, param->attribute renames, base class qns).
    - `call_site_fps`: Go/C++ file -> call-site fingerprint digest.
    """

    field_sites: dict[str, set[tuple[str, str]]] = field(default_factory=dict)
    field_calls: dict[str, set[str]] = field(default_factory=dict)
    field_ctors: dict[str, CtorMeta] = field(default_factory=dict)
    call_site_fps: dict[str, str] = field(default_factory=dict)
    python_complete: bool = True

    def is_non_empty(self) -> bool:
        return bool(
            self.field_sites
            or self.field_calls
            or self.field_ctors
            or self.call_site_fps
        )

    def to_json_dict(self) -> dict[str, JsonValue]:
        field_sites: dict[str, JsonValue] = {
            key: [[cls, fld] for cls, fld in sorted(pairs)]
            for key, pairs in sorted(self.field_sites.items())
            if pairs
        }
        field_calls: dict[str, JsonValue] = {
            key: [*sorted(names)]
            for key, names in sorted(self.field_calls.items())
            if names
        }
        field_ctors: dict[str, JsonValue] = {
            cls_qn: {
                "path": meta.path,
                "params": [*meta.params],
                "param_attrs": dict[str, JsonValue](sorted(meta.param_attrs)),
                "bases": [*meta.bases],
            }
            for cls_qn, meta in sorted(self.field_ctors.items())
        }
        call_site_fps: dict[str, JsonValue] = dict(sorted(self.call_site_fps.items()))
        return {
            "version": _FLOW_STATE_VERSION,
            "python_complete": self.python_complete,
            "field_sites": field_sites,
            "field_calls": field_calls,
            "field_ctors": field_ctors,
            "call_site_fps": call_site_fps,
        }

    @classmethod
    def from_json_dict(cls, raw: JsonValue) -> FlowState | None:
        if not isinstance(raw, dict):
            return None
        version = raw.get("version")
        if version not in (1, _FLOW_STATE_VERSION):
            return None
        if not all(
            isinstance(raw.get(table), dict)
            for table in ("field_sites", "field_calls", "field_ctors", "call_site_fps")
        ):
            return None
        if version == _FLOW_STATE_VERSION:
            py_complete = raw.get("python_complete", True)
            if not isinstance(py_complete, bool):
                return None
            return cls(
                field_sites=_decode_field_sites(raw["field_sites"]),
                field_calls=_decode_str_sets(raw["field_calls"]),
                field_ctors=_decode_field_ctors(raw["field_ctors"]),
                call_site_fps=_decode_str_map(raw["call_site_fps"]),
                python_complete=py_complete,
            )
        # v1 -> v2 upgrade: preserve compatible callable-field records and
        # invalidate only old Go/C++ call-site digests (CodeRabbit, #3900).
        return cls(
            field_sites=_decode_field_sites(raw["field_sites"]),
            field_calls=_decode_str_sets(raw["field_calls"]),
            field_ctors=_decode_field_ctors(raw["field_ctors"]),
            call_site_fps={},
            python_complete=True,
        )

    def drop_files(self, keys: Collection[str]) -> None:
        if not keys:
            return
        drop = set(keys)
        for key in drop:
            self.field_sites.pop(key, None)
            self.field_calls.pop(key, None)
            self.call_site_fps.pop(key, None)
        stale_ctors = [qn for qn, meta in self.field_ctors.items() if meta.path in drop]
        for qn in stale_ctors:
            self.field_ctors.pop(qn, None)

    def field_closure_keys(
        self,
        files: Mapping[str, FileFlowFunctions],
        held: Collection[str],
        deleted: Collection[str],
        functions: Collection[str],
    ) -> list[str]:
        """Files to bring into the re-parse so callable-field construction
        sites, class ctors and field calls always walk together (issue #3835)."""
        sites_by_field, classes_by_field = self._field_site_indices()
        calls_by_field = self._field_call_index()
        extra: set[str] = set()
        # Direction 1: any re-parsed file calling a field with known sites
        # needs those sites and their classes' ctors.
        called_fields = self._called_fields_for(files)
        for fld in called_fields & sites_by_field.keys():
            extra |= sites_by_field[fld]
            extra |= self._ctor_paths_for(classes_by_field.get(fld, ()))
        # Direction 2: any edited (non-held) or deleted site/ctor file brings
        # in the field's call files, sibling site files, and ctor files.
        active = (set(files) - set(held)) | set(deleted)
        affected_fields, affected_classes = self._affected_fields_and_classes(
            files, active, functions
        )
        for fld in affected_fields:
            extra |= calls_by_field.get(fld, set())
            extra |= sites_by_field.get(fld, set())
            extra |= self._ctor_paths_for(classes_by_field.get(fld, ()))
        extra |= self._ctor_paths_for(affected_classes)
        return sorted(extra - set(files) - set(deleted))

    def _field_site_indices(
        self,
    ) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
        sites_by_field: dict[str, set[str]] = {}
        classes_by_field: dict[str, set[str]] = {}
        for key, pairs in self.field_sites.items():
            for cls_qn, fld in pairs:
                sites_by_field.setdefault(fld, set()).add(key)
                classes_by_field.setdefault(fld, set()).add(cls_qn)
        return sites_by_field, classes_by_field

    def _field_call_index(self) -> dict[str, set[str]]:
        calls_by_field: dict[str, set[str]] = {}
        for key, names in self.field_calls.items():
            for fld in names:
                calls_by_field.setdefault(fld, set()).add(key)
        return calls_by_field

    def _called_fields_for(self, files: Mapping[str, FileFlowFunctions]) -> set[str]:
        fields: set[str] = set()
        for key, flow in files.items():
            fields |= self.field_calls.get(key, set())
            if flow.language == cs.SupportedLanguage.PYTHON:
                fields |= flow.calls.attr_calls
        return fields

    def _ctor_paths_for(self, class_qns: Iterable[str]) -> set[str]:
        paths: set[str] = set()
        seen: set[str] = set()
        queue = list(class_qns)
        while queue:
            qn = queue.pop()
            if qn in seen or (meta := self.field_ctors.get(qn)) is None:
                continue
            seen.add(qn)
            paths.add(meta.path)
            queue.extend(meta.bases)
        return paths

    def resolve_field_site_owner(
        self, class_qn: str, key: int | str
    ) -> tuple[str, str] | None:
        """Resolve a raw construction-site `(class_qn, key)` against persisted
        `field_ctors` MRO, matching `CallResolver.resolve_field_site` so a
        re-parsed site file keeps its resolved `(owner_qn, field)` even when
        its class's file did not re-parse this run (issue #3835)."""
        seen: set[str] = set()
        queue = [class_qn]
        while queue:
            cur = queue.pop(0)
            if cur in seen or (meta := self.field_ctors.get(cur)) is None:
                continue
            seen.add(cur)
            param = _match_ctor_param(meta, key)
            if param is not None:
                return cur, dict(meta.param_attrs).get(param, param)
            queue.extend(meta.bases)
        if isinstance(key, str):
            return class_qn, key
        return None

    def _resolve_ctor_field(self, class_qn: str, key: int | str) -> str | None:
        resolved = self.resolve_field_site_owner(class_qn, key)
        return resolved[1] if resolved is not None else None

    def _bound_ctor_classes(self) -> set[str]:
        """Classes referenced by at least one known field site, plus their
        base classes in `field_ctors`."""
        bound: set[str] = set()
        queue = [
            cls_qn for pairs in self.field_sites.values() for cls_qn, _fld in pairs
        ]
        while queue:
            qn = queue.pop()
            if qn in bound:
                continue
            bound.add(qn)
            if (meta := self.field_ctors.get(qn)) is not None:
                queue.extend(meta.bases)
        return bound

    def _collect_edited_ctor_fields(
        self,
        files: Mapping[str, FileFlowFunctions],
        active: set[str],
        fields: set[str],
        classes: set[str],
    ) -> None:
        bound_classes = self._bound_ctor_classes()
        for cls_qn, meta in self.field_ctors.items():
            if meta.path not in active or cls_qn not in bound_classes:
                continue
            classes.add(cls_qn)
            _add_ctor_fields(meta.params, meta.param_attrs, fields)
            simple = cls_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
            if (flow := files.get(meta.path)) is not None and (
                cur := flow.ctor_specs.get(simple)
            ) is not None:
                _add_ctor_fields(cur[0], cur[1], fields)

    def _affected_fields_and_classes(
        self,
        files: Mapping[str, FileFlowFunctions],
        active: set[str],
        functions: Collection[str],
    ) -> tuple[set[str], set[str]]:
        fields: set[str] = set()
        classes: set[str] = set()
        for key in active:
            for cls_qn, fld in self.field_sites.get(key, ()):
                fields.add(fld)
                classes.add(cls_qn)
        self._collect_edited_ctor_fields(files, active, fields, classes)
        current_specs = _collect_current_ctor_specs(files)
        by_simple = self._ctors_by_simple_name()
        for key in active:
            if (flow := files.get(key)) is None or (
                flow.language != cs.SupportedLanguage.PYTHON
            ):
                continue
            self._collect_new_site_fields(
                flow, functions, by_simple, current_specs, fields, classes
            )
        return fields, classes

    def _ctors_by_simple_name(self) -> dict[str, list[str]]:
        by_simple: dict[str, list[str]] = {}
        for cls_qn in self.field_ctors:
            simple = cls_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
            by_simple.setdefault(simple, []).append(cls_qn)
        return by_simple

    def _collect_new_site_fields(
        self,
        flow: FileFlowFunctions,
        functions: Collection[str],
        by_simple: Mapping[str, list[str]],
        current_specs: Mapping[str, list[_CtorSpec]],
        fields: set[str],
        classes: set[str],
    ) -> None:
        for handed in flow.calls.handed:
            if handed.name is not None and handed.name in functions:
                self._record_new_site_handed(
                    handed, by_simple, current_specs, fields, classes
                )

    def _record_new_site_handed(
        self,
        handed: _Handed,
        by_simple: Mapping[str, list[str]],
        current_specs: Mapping[str, list[_CtorSpec]],
        fields: set[str],
        classes: set[str],
    ) -> None:
        matched = by_simple.get(handed.callee)
        live = current_specs.get(handed.callee)
        if not matched and not live:
            if handed.keyword is not None:
                fields.add(handed.keyword)
            return
        slot: int | str | None = (
            handed.keyword if handed.keyword is not None else handed.position
        )
        if slot is None:
            return
        for cls_qn in matched or ():
            classes.add(cls_qn)
            if (fld := self._resolve_ctor_field(cls_qn, slot)) is not None:
                fields.add(fld)
        for params, param_attrs in live or ():
            if (fld := _resolve_spec_field(params, param_attrs, slot)) is not None:
                fields.add(fld)


def _add_ctor_fields(
    params: tuple[str, ...],
    param_attrs: tuple[tuple[str, str], ...],
    fields: set[str],
) -> None:
    attrs = dict(param_attrs)
    fields.update(attrs.get(p, p) for p in params)
    fields.update(attrs.values())


def _collect_current_ctor_specs(
    files: Mapping[str, FileFlowFunctions],
) -> dict[str, list[_CtorSpec]]:
    specs: dict[str, list[_CtorSpec]] = {}
    for flow in files.values():
        for simple, spec in flow.ctor_specs.items():
            specs.setdefault(simple, []).append(spec)
    return specs


def _resolve_spec_field(
    params: tuple[str, ...],
    param_attrs: tuple[tuple[str, str], ...],
    slot: int | str,
) -> str | None:
    if isinstance(slot, int):
        param = params[slot] if slot < len(params) else None
    else:
        param = slot if slot in params else None
    if param is None:
        return slot if isinstance(slot, str) else None
    return dict(param_attrs).get(param, param)


def _match_ctor_param(meta: CtorMeta, key: int | str) -> str | None:
    if isinstance(key, int):
        return meta.params[key] if key < len(meta.params) else None
    return key if key in meta.params else None


def _decode_field_sites(raw: JsonValue) -> dict[str, set[tuple[str, str]]]:
    if not isinstance(raw, dict):
        return {}
    result: dict[str, set[tuple[str, str]]] = {}
    for key, items in raw.items():
        if not isinstance(key, str) or not isinstance(items, list):
            continue
        pairs = {
            (pair[0], pair[1])
            for pair in items
            if isinstance(pair, list)
            and len(pair) == 2
            and isinstance(pair[0], str)
            and isinstance(pair[1], str)
        }
        if pairs:
            result[key] = pairs
    return result


def _decode_str_sets(raw: JsonValue) -> dict[str, set[str]]:
    if not isinstance(raw, dict):
        return {}
    result: dict[str, set[str]] = {}
    for key, items in raw.items():
        if isinstance(key, str) and isinstance(items, list):
            values = {item for item in items if isinstance(item, str)}
            if values:
                result[key] = values
    return result


def _decode_str_map(raw: JsonValue) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    return {
        key: val
        for key, val in raw.items()
        if isinstance(key, str) and isinstance(val, str)
    }


def _decode_field_ctors(raw: JsonValue) -> dict[str, CtorMeta]:
    if not isinstance(raw, dict):
        return {}
    result: dict[str, CtorMeta] = {}
    for cls_qn, entry in raw.items():
        if not isinstance(cls_qn, str) or not isinstance(entry, dict):
            continue
        path = entry.get("path")
        params = entry.get("params")
        param_attrs = entry.get("param_attrs")
        bases = entry.get("bases")
        if (
            isinstance(path, str)
            and isinstance(params, list)
            and isinstance(param_attrs, dict)
            and isinstance(bases, list)
        ):
            result[cls_qn] = CtorMeta(
                path=path,
                params=tuple(p for p in params if isinstance(p, str)),
                param_attrs=tuple(
                    (k, v)
                    for k, v in param_attrs.items()
                    if isinstance(k, str) and isinstance(v, str)
                ),
                bases=tuple(b for b in bases if isinstance(b, str)),
            )
    return result
