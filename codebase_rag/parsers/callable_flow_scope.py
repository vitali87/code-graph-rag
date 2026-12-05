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
from ..types_defs import JsonValue, ResultRow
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
_FLOW_STATE_VERSION = 1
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
    callee_text: str = ""
    arg_text: str = ""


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


class FlowNames(NamedTuple):
    """The functions taking part in callable flow, by simple name: the
    parameter slots a callback handed to each reaches an invocation through,
    and those returning one."""

    positions: Mapping[str, Collection[int]]
    keywords: Mapping[str, Collection[str]]
    producers: frozenset[str]

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self.positions) | self.producers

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

    __slots__ = ("functions", "classes", "_root", "_language", "_aliases", "_calls")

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
        self.classes = _callable_class_names(class_nodes, language)
        self._root = root
        self._language = language
        self._aliases = aliases
        self._calls: FileCalls | None = None

    @property
    def language(self) -> cs.SupportedLanguage:
        return self._language

    @property
    def calls(self) -> FileCalls:
        """What the file's calls name, read on first use: most re-parsed
        files are neither edited nor in a language with closure calls."""
        if self._calls is None:
            self._calls = _file_calls(self._root, self._aliases, self._language)
        return self._calls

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
            if callables is None or not targets.isdisjoint(callables):
                return True
        return False

    def named(self, name: str) -> list[_Function]:
        return [fn for fn in self.functions if fn.name == name]


def _is_callable_class_node(node: Node, language: cs.SupportedLanguage) -> bool:
    # In Go, `type_spec` covers interfaces (`Interface`) and defined types
    # (`Type`) as well as structs (`Class`); keep only structs so
    # `defined_names` matches `CYPHER_FLOW_CALLABLE_NAMES` (Function|Method|Class).
    if language != cs.SupportedLanguage.GO:
        return True
    underlying = node.child_by_field_name(cs.FIELD_TYPE)
    return underlying is not None and underlying.type == cs.TS_GO_STRUCT_TYPE


def _callable_class_names(
    class_nodes: Iterable[Node], language: cs.SupportedLanguage
) -> frozenset[str]:
    names: set[str] = set()
    for class_node in class_nodes:
        if not _is_callable_class_node(class_node, language):
            continue
        name_node = class_node.child_by_field_name(cs.FIELD_NAME)
        if name_node is None:
            continue
        name = safe_decode_text(name_node)
        if name:
            names.add(name)
    return frozenset(names)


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
    for fn in functions:
        if (reached := _reached(fn, flow)) and _record_flow_slots(
            positions, keywords, fn, reached
        ):
            grown = True
        if fn.name not in producers and _produces_flow_name(
            fn, {*positions, *producers}
        ):
            producers.add(fn.name)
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
        for handed in calls.handed:
            if (
                handed.name in calls.assigned
                or changed
                and (handed.name is None or handed.name in functions)
            ):
                slot = (
                    handed.position if handed.position is not None else handed.keyword
                )
                self._want([(handed.callee, _Need.RECEIVER, slot)])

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


def _record_binding_node(
    node: Node,
    aliases: Mapping[str, str],
    bound: dict[str, set[str]],
    assigned: set[str],
) -> None:
    for variable, factory in _binding(node, aliases):
        bound.setdefault(variable, set()).add(factory)
        if node.type not in (
            cs.TS_GO_SHORT_VAR_DECLARATION,
            cs.TS_CPP_INIT_DECLARATOR,
        ):
            assigned.add(variable)
    if (
        node.type == cs.TS_PY_ASSIGNMENT
        and (target := node.child_by_field_name(cs.TS_FIELD_LEFT)) is not None
        and target.type == cs.TS_PY_IDENTIFIER
        and (text := safe_decode_text(target))
    ):
        assigned.add(text)


def _handed_arg_entry(
    callee_name: str,
    callee_text: str,
    position: int | None,
    keyword: str | None,
    value: Node,
    aliases: Mapping[str, str],
) -> _Handed | None:
    if value.type in _FUNCTION_LITERALS:
        return _Handed(
            callee_name, position, keyword, None, callee_text, _FN_LITERAL_MARKER
        )
    if (value.type == cs.TS_PY_IDENTIFIER or value.type in _MEMBERS) and (
        argument := _written_name(value, aliases)
    ):
        arg_text = safe_decode_text(value) or argument
        return _Handed(callee_name, position, keyword, argument, callee_text, arg_text)
    if (
        value.type == cs.TS_CPP_COMPOUND_LITERAL_EXPRESSION
        and (type_node := value.child_by_field_name(cs.FIELD_TYPE)) is not None
        and (type_name := _written_name(type_node, aliases))
    ):
        arg_text = safe_decode_text(value) or type_name
        return _Handed(callee_name, position, keyword, type_name, callee_text, arg_text)
    return None


def _record_handed_args(
    node: Node,
    callee_name: str,
    callee_text: str,
    aliases: Mapping[str, str],
    handed: list[_Handed],
) -> None:
    for position, keyword, value in _arguments(node):
        entry = _handed_arg_entry(
            callee_name, callee_text, position, keyword, value, aliases
        )
        if entry is not None:
            handed.append(entry)


def _record_call_node(
    node: Node,
    aliases: Mapping[str, str],
    called: set[str],
    chained: set[str],
    handed: list[_Handed],
    attr_calls: set[str],
) -> None:
    callee = node.child_by_field_name(cs.FIELD_FUNCTION)
    if callee is None:
        return
    if callee.type == cs.TS_PY_IDENTIFIER and (text := safe_decode_text(callee)):
        called.add(text)
    if (
        callee.type == cs.TS_PY_ATTRIBUTE
        and (attr := callee.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)) is not None
        and (attr_text := safe_decode_text(attr))
    ):
        attr_calls.add(attr_text)
    inner = callee
    while inner is not None and inner.type in _CALLS:
        inner = inner.child_by_field_name(cs.FIELD_FUNCTION)
    if (
        inner is not callee
        and inner is not None
        and (inner_name := _written_name(inner, aliases))
    ):
        chained.add(inner_name)
    if name := _written_name(callee, aliases):
        callee_text = safe_decode_text(callee) or name
        _record_handed_args(node, name, callee_text, aliases, handed)


def _resolve_aliased_factories(
    bound_by_scope: Mapping[int, Mapping[str, set[str]]],
    called_by_scope: Mapping[int, set[str]],
    parent_scope: Mapping[int, int],
) -> set[str]:
    aliased: set[str] = set()
    for scope_id, called_names in called_by_scope.items():
        cur: int | None = scope_id
        while cur is not None:
            if bound := bound_by_scope.get(cur):
                for variable in called_names & bound.keys():
                    aliased |= bound[variable]
            cur = parent_scope.get(cur)
    return aliased


def _scope_factories(
    root: Node,
    aliases: Mapping[str, str],
    language: cs.SupportedLanguage,
    scope_types: frozenset[str],
) -> tuple[set[str], set[str], list[_Handed], set[str], set[str]]:
    """Walk `root` keeping `bound` and `called` per lexical function scope so
    a variable bound in one function (`f, err := os.Open(...)`) is not paired
    with an unrelated call of the same name in another (`f(pkg)`), while
    nested closures still see bindings from enclosing functions."""
    chained: set[str] = set()
    handed: list[_Handed] = []
    assigned: set[str] = set()
    attr_calls: set[str] = set()
    bound_by_scope: dict[int, dict[str, set[str]]] = {}
    called_by_scope: dict[int, set[str]] = {}
    parent_scope: dict[int, int] = {}
    stack: list[tuple[Node, int]] = [(root, 0)]
    next_scope = 1
    while stack:
        node, scope_id = stack.pop()
        if node is not root and node.type in scope_types:
            parent_scope[next_scope] = scope_id
            scope_id = next_scope
            next_scope += 1
        stack.extend((child, scope_id) for child in node.children)
        if node.type in _BINDINGS:
            _record_binding_node(
                node, aliases, bound_by_scope.setdefault(scope_id, {}), assigned
            )
        if node.type in _CALLS:
            _record_call_node(
                node,
                aliases,
                called_by_scope.setdefault(scope_id, set()),
                chained,
                handed,
                attr_calls,
            )
    aliased = (
        _resolve_aliased_factories(bound_by_scope, called_by_scope, parent_scope)
        if language in _ALIAS_LANGUAGES
        else set()
    )
    return chained, aliased, handed, assigned, attr_calls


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


def _file_calls(
    root: Node, aliases: Mapping[str, str], language: cs.SupportedLanguage
) -> FileCalls:
    """What the file's calls name (`FileCalls`), scoping alias bindings
    (`f = factory(); f(...)`) to their enclosing lexical scope so unrelated
    functions or inner blocks sharing a short variable name do not fabricate
    factory calls."""
    spec = LANGUAGE_SPECS.get(language)
    scope_types = frozenset(spec.function_node_types) if spec else frozenset()
    if language == cs.SupportedLanguage.GO:
        scope_types |= _GO_LEXICAL_SCOPES
    chained, aliased, handed, assigned, attr_calls = _scope_factories(
        root, aliases, language, scope_types
    )
    factories: set[str] = set()
    if language in _CHAINED_LANGUAGES:
        factories |= chained
    if language in _ALIAS_LANGUAGES:
        factories |= aliased
    return FileCalls(
        frozenset(factories),
        tuple(handed),
        frozenset(assigned),
        frozenset(attr_calls),
    )


def extract_file_calls(root: Node, language: cs.SupportedLanguage) -> FileCalls:
    """Extract `FileCalls` directly from a parsed AST without querying
    function definitions (used when recording Go/C++ call-site fingerprints)."""
    aliases = _import_aliases(root) if language in _ALIASING_LANGUAGES else {}
    return _file_calls(root, aliases, language)


def call_site_fingerprint(calls: FileCalls, callables: Collection[str]) -> str:
    """Digest of a Go or C++ file's callback call sites (issue #3835).

    Hashes the sorted unique (callee text, argument position, argument text)
    triples whose argument names a callable in `callables` (or is a function
    literal), together with sorted factory-alias callee names. A comment or
    unrelated body edit keeps the digest, while gaining, changing or dropping
    a callback moves it.
    """
    entries = sorted(
        {
            (handed.callee_text, handed.position, handed.arg_text)
            for handed in calls.handed
            if handed.position is not None
            and (handed.name is None or handed.name in callables)
        }
    )
    parts = [f"{callee}\t{position}\t{arg}" for callee, position, arg in entries]
    parts.extend(f"factory\t{name}" for name in sorted(calls.factories))
    return hashlib.sha256("\n".join(parts).encode(cs.ENCODING_UTF8)).hexdigest()


def _binding(node: Node, aliases: Mapping[str, str]) -> list[tuple[str, str]]:
    """The (name, factory) a `name = factory(...)` binding pairs."""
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
        return [(variable, factory)]
    return []


def _go_binding(
    left: Node, right: Node, aliases: Mapping[str, str]
) -> list[tuple[str, str]]:
    left_items = [c for c in left.named_children if c.type != cs.TS_COMMENT]
    right_items = [c for c in right.named_children if c.type != cs.TS_COMMENT]
    bindings: list[tuple[str, str]] = []
    for name_node, call in zip(left_items, right_items):
        if (
            name_node.type == cs.TS_PY_IDENTIFIER
            and call.type == cs.TS_CALL_EXPRESSION
            and (variable := safe_decode_text(name_node))
            and (function := call.child_by_field_name(cs.FIELD_FUNCTION)) is not None
            and (factory := _written_name(function, aliases))
        ):
            bindings.append((variable, factory))
    return bindings


def _peel_cpp_address_of(node: Node) -> Node | None:
    if node.type != cs.TS_CPP_POINTER_EXPRESSION:
        return None
    operator = node.child_by_field_name(cs.FIELD_OPERATOR)
    argument = node.child_by_field_name(cs.CPP_FIELD_ARGUMENT)
    if (
        operator is not None
        and argument is not None
        and safe_decode_text(operator) == cs.CPP_ADDRESS_OF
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
            key: list[JsonValue](sorted(names))
            for key, names in sorted(self.field_calls.items())
            if names
        }
        field_ctors: dict[str, JsonValue] = {
            cls_qn: {
                "path": meta.path,
                "params": list[JsonValue](meta.params),
                "param_attrs": {k: v for k, v in sorted(meta.param_attrs)},
                "bases": list[JsonValue](meta.bases),
            }
            for cls_qn, meta in sorted(self.field_ctors.items())
        }
        call_site_fps: dict[str, JsonValue] = dict(sorted(self.call_site_fps.items()))
        return {
            "version": _FLOW_STATE_VERSION,
            "field_sites": field_sites,
            "field_calls": field_calls,
            "field_ctors": field_ctors,
            "call_site_fps": call_site_fps,
        }

    @classmethod
    def from_json_dict(cls, raw: JsonValue) -> FlowState:
        if not isinstance(raw, dict) or raw.get("version") != _FLOW_STATE_VERSION:
            return cls()
        return cls(
            field_sites=_decode_field_sites(raw.get("field_sites")),
            field_calls=_decode_str_sets(raw.get("field_calls")),
            field_ctors=_decode_field_ctors(raw.get("field_ctors")),
            call_site_fps=_decode_str_map(raw.get("call_site_fps")),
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
        bound_classes = self._bound_ctor_classes()
        for cls_qn, meta in self.field_ctors.items():
            if meta.path in active and cls_qn in bound_classes:
                classes.add(cls_qn)
                attrs = dict(meta.param_attrs)
                fields.update(attrs.get(p, p) for p in meta.params)
                fields.update(attrs.values())
        by_simple = self._ctors_by_simple_name()
        for key in active:
            if (flow := files.get(key)) is None or (
                flow.language != cs.SupportedLanguage.PYTHON
            ):
                continue
            self._collect_new_site_fields(flow, functions, by_simple, fields, classes)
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
        fields: set[str],
        classes: set[str],
    ) -> None:
        for handed in flow.calls.handed:
            if handed.name is not None and handed.name in functions:
                self._record_new_site_handed(handed, by_simple, fields, classes)

    def _record_new_site_handed(
        self,
        handed: _Handed,
        by_simple: Mapping[str, list[str]],
        fields: set[str],
        classes: set[str],
    ) -> None:
        matched = by_simple.get(handed.callee)
        if not matched:
            if handed.keyword is not None:
                fields.add(handed.keyword)
            return
        slot: int | str | None = (
            handed.keyword if handed.keyword is not None else handed.position
        )
        if slot is None:
            return
        for cls_qn in matched:
            classes.add(cls_qn)
            if (fld := self._resolve_ctor_field(cls_qn, slot)) is not None:
                fields.add(fld)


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
