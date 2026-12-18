"""The names a Lean command uses, and the names it binds.

Lean has no call syntax of its own. `f x` applies `f`; `exact f h` and
`simp [f]` use it as a proof; `:= f` is it. So a use is any name written
where an expression can be, and what is left is telling a use from the
places a name is only being given: a binder, a `let`, a `fun`, a pattern, a
field label, an attribute, a tactic's own name. `lean_uses` walks one
command and sorts each name into one or the other.

A name bound anywhere in the command hides the project's declaration of the
same name for the whole command. That is coarser than Lean's own scoping
and errs toward no edge: a wrong CALLS is worse than a missing one. Which
type a bound `p` in `p.f` is of is read closer: from the binding around the
use, the innermost where the tree shows where each binding ends (a `fun`'s,
a `let`'s or a match arm's body, a declaration's parameters), and from none
where a binding the tree cannot place could stand between.

Patterns are the one place syntax cannot say which a name is: in
`| some x => ...`, `some` is a constructor and `x` a variable. The head of
an applied pattern is read as a use and every other name as a binding.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...types_defs import NodeType
from . import utils as lean_utils
from .names import LeanLookup, LeanNames, lean_candidates
from .recovery import CODE, code_mask

_NAME_LEAVES = frozenset({cs.TS_LEAN_IDENTIFIER, cs.TS_LEAN_ESCAPED_IDENTIFIER})
# A name written as a binder's: after an opening bracket and other names,
# before a `:` that is not `:=`. In a constructor's signature that is what
# it is, however the grammar read it (`(«meta» : Meta)` defeats it).
_BINDER_BEFORE = re.compile(rb"(?:[(\[{]|\xe2\xa6\x83)[ \t\r\n\w'!?\x80-\xff]*\Z")
_BINDER_AFTER = re.compile(rb"[ \t\r\n\w'!?\x80-\xff]*:(?!=)")
_BINDER_WINDOW = 256
_PARAMETER_OPENERS = (b"(", b"[", b"{", "\u2983".encode())
_PARAMETER_CLOSERS = (b")", b"]", b"}", "\u2984".encode())
_COLON = 0x3A
_DEFAULT_MARK = b":="
_DOT = 0x2E

# How the names under a node are read.
_USE = 0
_BIND = 1
_PATTERN = 2
_SKIP = 3

_BINDERS = frozenset(
    {
        cs.TS_LEAN_EXPLICIT_BINDER,
        cs.TS_LEAN_IMPLICIT_BINDER,
        cs.TS_LEAN_INSTANCE_BINDER,
    }
)
_DECLARATIONS = frozenset(
    {*cs.LEAN_FUNCTION_DEFINITION_TYPES, *cs.LEAN_TYPE_DEFINITION_TYPES}
)
# Nodes whose parameters are bound over the rest of them: the type after a
# parameter can name it as the body can.
_PARAMETER_HOLDERS = frozenset(
    {*_DECLARATIONS, cs.TS_LEAN_EXAMPLE, cs.TS_LEAN_WHERE_DECL}
)
# Where a node binds what one of its fields names, when that is not its
# body: `try ... catch e => handler` binds `e` in the handler.
_BOUND_IN: dict[str, tuple[tuple[str, str], ...]] = {
    "try": (("var", "handler"),),
    "if_let": (("pattern", "then"),),
    "do_if_let": (("pattern", "then"),),
    "subtype": (("var", "property"),),
}
# Fields whose names the tree cannot place. `let f (x : T) := value; body`
# binds `x` in the value alone, but the grammar reads `if let some (x : T)
# := o then a else b` as that same `let`, with `x` bound in `a`.
_UNPLACED_FIELDS = frozenset({("let", "parameters")})
# A step of a `do` block or of a tactic proof that binds a name for the
# steps after it, in the block it is a step of.
_STEPS = frozenset({"do_let", "let_bind", "let_mut", "tactic_let", "tactic_have"})
_STEP_BLOCKS = frozenset({"do", "by", "tactic_case"})
# Where a bare name among a node's own children is a binding: `(binders x
# y)`, a `let f x := ...` parameter list, a `case inl h =>` alternative.
_BARE_NAME_BINDS = frozenset({cs.TS_LEAN_BINDERS, "parameters", "tactic_case"})
# (node type, field) of a child whose names are bound, not used.
_BINDING_FIELDS = frozenset(
    {
        (cs.TS_LEAN_EXPLICIT_BINDER, cs.LEAN_FIELD_NAME),
        (cs.TS_LEAN_IMPLICIT_BINDER, cs.LEAN_FIELD_NAME),
        (cs.TS_LEAN_INSTANCE_BINDER, cs.LEAN_FIELD_NAME),
        (cs.TS_LEAN_WHERE_DECL, cs.LEAN_FIELD_NAME),
        (cs.TS_LEAN_WHERE_DECL, cs.LEAN_FIELD_BINDERS),
        ("let", cs.LEAN_FIELD_NAME),
        ("have", cs.LEAN_FIELD_NAME),
        ("let_mut", cs.LEAN_FIELD_NAME),
        ("if", "hyp"),
        ("do_if", "hyp"),
        ("quantifier", cs.LEAN_FIELD_BINDERS),
        ("as_pattern", "binder"),
        ("subtype", "var"),
        ("try", "var"),
        ("do_catch", "var"),
    }
)
# (node type, field) of a child that is a pattern: its names are bound,
# but for the head of each applied one.
_PATTERN_FIELDS = frozenset(
    {
        ("fun", cs.LEAN_FIELD_BINDERS),
        ("let", "pattern"),
        ("do_let", "pattern"),
        ("tactic_let", "pattern"),
        ("let_bind", cs.LEAN_FIELD_NAME),
        ("tactic_have", cs.LEAN_FIELD_NAME),
        ("if_let", "pattern"),
        ("do_if_let", "pattern"),
        ("for_in", "var"),
        ("match_arm", "patterns"),
        ("do_match_arm", "patterns"),
    }
)
# (node type, field) of a child that names nothing in the project: a label,
# a tactic's own name, a declaration's own name.
_SKIPPED_FIELDS = frozenset(
    {
        ("field_assignment", cs.LEAN_FIELD_NAME),
        ("named_argument", cs.LEAN_FIELD_NAME),
        (cs.TS_LEAN_STRUCTURE_FIELD, cs.LEAN_FIELD_NAME),
        (cs.TS_LEAN_CONSTRUCTOR, cs.LEAN_FIELD_NAME),
        ("reassign", cs.LEAN_FIELD_NAME),
        ("tactic_apply", "tactic"),
        (cs.TS_LEAN_DECLARATION, cs.LEAN_FIELD_ATTRIBUTES),
        (cs.TS_LEAN_STRUCTURE, cs.LEAN_FIELD_EXTENDS),
        (cs.TS_LEAN_STRUCTURE, "deriving"),
        (cs.TS_LEAN_INDUCTIVE, "deriving"),
        (cs.TS_LEAN_CLASS_INDUCTIVE, "deriving"),
        *((declaration, cs.LEAN_FIELD_NAME) for declaration in _DECLARATIONS),
    }
)
# Nodes none of whose names is a use: `` `f `` is the name itself, and the
# scope commands name namespaces and modules, not declarations.
_SKIPPED_NODES = frozenset(
    {
        "quoted_name",
        cs.TS_LEAN_ATTRIBUTES,
        cs.TS_LEAN_NAMESPACE,
        cs.TS_LEAN_SECTION,
        cs.TS_LEAN_END,
        cs.TS_LEAN_EXPORT,
        cs.TS_LEAN_IMPORT,
        "universe",
        "include",
        "omit",
        "set_option",
        "syntax",
        "notation",
    }
)
# Tactics whose bare arguments name what they introduce.
_INTRODUCING_TACTICS = frozenset(
    {
        "intro",
        "intros",
        "rintro",
        "rename_i",
        "ext",
        "funext",
        "by_cases",
        "set",
        "generalize",
        "obtain",
        "rcases",
        "cases'",
        "induction'",
        "next",
    }
)
# In a pattern, the nodes whose first part is applied to the rest.
_FUNCTION_KINDS = frozenset({NodeType.FUNCTION, NodeType.METHOD})
_TYPE_KINDS = frozenset({NodeType.CLASS, NodeType.INTERFACE, NodeType.ENUM})
_APPLIED_PATTERNS = frozenset({cs.TS_LEAN_APPLICATION, "constructor_pattern"})
_APPLIED_HEAD_FIELDS = frozenset({cs.LEAN_FIELD_NAME, "constructor"})


class LeanUse(NamedTuple):
    # The name as written, dots and all.
    name: str
    # The identifier it starts at.
    node: Node
    # How many arguments it is applied to; None for a name standing alone.
    arg_count: int | None


class LeanBinding(NamedTuple):
    # The name of the type the binding gave, where it gave one: `(p : Point)`
    # binds `p` of `Point`.
    type_name: str | None
    # The bytes it binds the name over.
    start: int
    end: int
    # Whether those are where Lean binds it, as the tree shows: a body, or
    # the declaration a parameter is of. Otherwise they run from the binder
    # to the command's end, as far as it can reach.
    exact: bool
    # Where the type is read: None for where the name is used; for a section
    # variable, where its `variable` is written.
    scope: lean_utils.LeanScope | None = None


class LeanUses(NamedTuple):
    uses: list[LeanUse]
    # Each name the command binds, with each of its bindings.
    bound: dict[str, list[LeanBinding]]


def _child_mode(parent: Node, field: str | None, child: Node, mode: int) -> int:
    if mode == _SKIP or child.type in _SKIPPED_NODES:
        return _SKIP
    key = (parent.type, field)
    if key in _SKIPPED_FIELDS:
        return _SKIP
    if mode == _PATTERN:
        return _pattern_child_mode(parent, field, child)
    if key in _PATTERN_FIELDS:
        return _PATTERN
    if key in _BINDING_FIELDS:
        # A bracketed binder among them binds through its own `name` field.
        return _BIND if child.type in _NAME_LEAVES else _USE
    if child.type in _NAME_LEAVES:
        return _bare_name_mode(parent)
    return _USE


def _bare_name_mode(parent: Node) -> int:
    # How a name that is a child of `parent` itself, in no binding field,
    # is read.
    if parent.type in _BARE_NAME_BINDS:
        return _BIND
    if parent.type == "tactic_apply":
        tactic = parent.child_by_field_name("tactic")
        introduces = (
            tactic is not None and lean_utils.lean_text(tactic) in _INTRODUCING_TACTICS
        )
        return _BIND if introduces else _USE
    if parent.type == "tactic_rewrite":
        # `rw [h] at h₁ h₂`: the hypotheses rewritten, which are local.
        return _SKIP
    return _USE


def _pattern_child_mode(parent: Node, field: str | None, child: Node) -> int:
    if parent.type in _APPLIED_PATTERNS and field in _APPLIED_HEAD_FIELDS:
        return _USE
    if child.type == cs.TS_LEAN_PROJECTION or field == cs.LEAN_FIELD_TYPE:
        # `Foo.bar x` names a constructor by its full name; `(x : T)` a type.
        return _USE
    if child.type in _BINDERS:
        return _USE
    return _PATTERN


def _bound_type(leaf: Node) -> str | None:
    # The type a bound name was declared with: the name its binder's (or
    # its `let`'s) type starts with.
    parent = leaf.parent
    if parent is None:
        return None
    type_node = parent.child_by_field_name(cs.LEAN_FIELD_TYPE)
    if type_node is None:
        return None
    names = lean_utils.lean_names_in(type_node)
    if not names or names[0][0] != type_node.start_byte:
        return None
    return names[0][1]


def _applied_to(leaf: Node, name_end: int) -> int | None:
    # How many arguments the name is applied to: the applications it is the
    # function of, counted outwards. A dotted name is the projections that
    # span it; the grammar reads `f A.b` as `(f A).b`, so a projection that
    # reaches back past the name is not one of them.
    node = leaf
    while (
        (parent := node.parent) is not None
        and parent.type == cs.TS_LEAN_PROJECTION
        and parent.start_byte == leaf.start_byte
        and parent.end_byte <= name_end
    ):
        node = parent
    count = 0
    while (parent := node.parent) is not None:
        if parent.type == cs.TS_LEAN_APPLICATION:
            field = cs.LEAN_FIELD_NAME
        elif (
            parent.type == cs.TS_LEAN_PROJECTION and node.type == cs.TS_LEAN_APPLICATION
        ):
            # `f a.b c` read as `((f a).b) c`: the projection is of the
            # last argument, and the application goes on around it.
            field = cs.LEAN_FIELD_TERM
        else:
            break
        inner = parent.child_by_field_name(field)
        if inner is None or inner.byte_range != node.byte_range:
            break
        count += parent.type == cs.TS_LEAN_APPLICATION
        node = parent
    return count or None


def _attribute_names_end(node: Node) -> int:
    # `attribute [simp, inline] foo bar`: the attributes are named between
    # the brackets, the declarations after them.
    for child in node.children:
        if not child.is_named and child.type == "]":
            return child.end_byte
    return node.start_byte


def lean_uses(command: Node) -> LeanUses:
    """Every name `command` uses, in source order, and every name it binds."""
    raw = command.text
    if raw is None:
        return LeanUses([], {})
    reader = _UseReader(command, raw)
    start_mode = _SKIP if command.type in _SKIPPED_NODES else _USE
    stack: list[tuple[Node, int]] = [(command, start_mode)]
    while stack:
        node, mode = stack.pop()
        if node.type in _NAME_LEAVES:
            reader.read(node, mode)
        else:
            _push_children(stack, node, mode)
    return LeanUses(reader.uses, reader.bound)


def _push_children(stack: list[tuple[Node, int]], node: Node, mode: int) -> None:
    # The children of `node`, each with how its names are read, so that they
    # come off the stack in source order.
    skip_until = _attribute_names_end(node) if node.type == "attribute" else -1
    children = node.children
    for index in range(len(children) - 1, -1, -1):
        child = children[index]
        child_mode = _child_mode(node, node.field_name_for_child(index), child, mode)
        stack.append((child, _SKIP if child.end_byte <= skip_until else child_mode))


class _UseReader:
    """The names of one command, read leaf by leaf in source order."""

    __slots__ = (
        "_command",
        "_raw",
        "_base",
        "_covered",
        "_parameters",
        "uses",
        "bound",
    )

    def __init__(self, command: Node, raw: bytes) -> None:
        self._command = command
        self._raw = raw
        self._base = command.start_byte
        self._covered = command.start_byte
        self._parameters: dict[int, _Parameters] = {}
        self.uses: list[LeanUse] = []
        self.bound: dict[str, list[LeanBinding]] = {}

    def read(self, leaf: Node, mode: int) -> None:
        start = leaf.start_byte
        if start < self._covered:
            # A later part of a dotted name already read.
            return
        name = lean_utils.lean_name_at(self._command, start - self._base)
        if name is None:
            return
        end = start + len(name.encode(cs.ENCODING_UTF8))
        self._covered = end
        if mode == _SKIP or self._is_member(start):
            return
        if mode in (_BIND, _PATTERN):
            self._bind(name.split(cs.SEPARATOR_DOT, 1)[0], _bound_type(leaf), leaf)
        elif _is_written_parameter(
            leaf, self._raw, start - self._base, end - self._base, self._parameters
        ):
            self._bind(name, None, leaf)
        else:
            self.uses.append(LeanUse(name, leaf, _applied_to(leaf, end)))

    def _is_member(self, start: int) -> bool:
        # `(f x).y`, `.inl`: a member of something that is not a name.
        return start > self._base and self._raw[start - self._base - 1] == _DOT

    def _bind(self, name: str, type_name: str | None, leaf: Node) -> None:
        binding = LeanBinding(type_name, *_binding_span(leaf, self._command))
        self.bound.setdefault(name, []).append(binding)


def _holds(node: Node | None, position: int) -> bool:
    return node is not None and node.start_byte <= position < node.end_byte


def _binding_span(leaf: Node, command: Node) -> tuple[int, int, bool]:
    # Where the name bound at `leaf` is bound: for a declaration's (or an
    # `example`'s, or a `where` helper's) parameter, the rest of it, its type
    # included; for a step of a `do` block or a proof (`let`, `have`), the
    # steps after it; otherwise the body of the nearest node around it that
    # has one the binder is not in (`fun`, `let`, `have`, a match arm, `for`).
    # A binder no such node holds (`intro p` in a tactic block) is bound
    # from where it stands to the command's end, as far as it can reach. So
    # is every body binding of a command the grammar could not read whole:
    # `cases s with | cons s => ?_` reads as a match arm, but its `s` lives
    # on in the tactics after it.
    position = leaf.start_byte
    node = leaf.parent
    while node is not None:
        span = _span_at(node, position, command)
        if span is not None:
            return span
        if node == command:
            break
        node = node.parent
    return position, command.end_byte, False


def _span_at(node: Node, position: int, command: Node) -> tuple[int, int, bool] | None:
    # Where `node` binds the name bound at `position` under it, or None when
    # it binds nothing and its parent decides.
    unplaced = (position, command.end_byte, False)
    if node.type in _STEPS:
        return _step_span(node, command) or unplaced
    if _in_unplaced_field(node, position):
        return unplaced
    body = node.child_by_field_name(cs.LEAN_FIELD_BODY)
    if _holds(body, position):
        return None
    if node.type in _PARAMETER_HOLDERS:
        return position, node.end_byte, True
    bound_in = _bound_in_field(node, position)
    if bound_in is None and body is None:
        return None
    scope = body if bound_in is None else node.child_by_field_name(bound_in)
    if scope is None or command.has_error:
        return unplaced
    return scope.start_byte, scope.end_byte, True


def _step_span(node: Node, command: Node) -> tuple[int, int, bool] | None:
    # The steps after a `do` or proof step, in the block it is a step of.
    block = node.parent
    if block is None or block.type not in _STEP_BLOCKS or command.has_error:
        return None
    return node.end_byte, block.end_byte, True


def _in_unplaced_field(node: Node, position: int) -> bool:
    return any(
        _holds(node.child_by_field_name(field), position)
        for holder, field in _UNPLACED_FIELDS
        if node.type == holder
    )


def _bound_in_field(node: Node, position: int) -> str | None:
    # The field `node` binds what `position` names in, when not its body.
    return next(
        (
            scope_field
            for field, scope_field in _BOUND_IN.get(node.type, ())
            if _holds(node.child_by_field_name(field), position)
        ),
        None,
    )


def lean_bindings_in_scope(
    bound: Mapping[str, Sequence[LeanBinding]],
    scope: lean_utils.LeanScope,
    command: Node,
) -> dict[str, list[LeanBinding]]:
    """The names bound in `command`: its own, and the section variables
    declared before it (`variable (p : Point)`), which Lean binds over the
    whole command, so that each of its own is nearer."""
    merged = {name: list(bindings) for name, bindings in bound.items()}
    # A later `variable` of the same name is the one in scope.
    latest = {variable.name: variable for variable in scope.variables}
    for variable in latest.values():
        binding = LeanBinding(
            variable.type_name,
            command.start_byte,
            command.end_byte,
            True,
            variable.scope,
        )
        merged.setdefault(variable.name, []).insert(0, binding)
    return merged


def lean_bound_type(bindings: Sequence[LeanBinding], position: int) -> str | None:
    """The type the bound name used at `position` is of: the innermost of
    `bindings` around it whose end the tree shows. None when it gave none,
    or when another binding that could be nearer gives another."""
    binding = lean_typed_binding(bindings, position)
    return None if binding is None else binding.type_name


def lean_typed_binding(
    bindings: Sequence[LeanBinding], position: int
) -> LeanBinding | None:
    """The binding whose type the name used at `position` is of, as
    `lean_bound_type` finds it, or None when there is no such type."""
    around = [
        binding for binding in bindings if binding.start <= position < binding.end
    ]
    exact = [binding for binding in around if binding.exact]
    if exact:
        nearest = min(exact, key=lambda binding: binding.end - binding.start)
        # One binder can bind a name twice (`fun (p : A) (p : B)`), and a
        # binding with no end the tree shows, from inside the nearest, may
        # be nearer still.
        rivals = [
            binding
            for binding in around
            if (binding.start, binding.end) == (nearest.start, nearest.end)
            or (not binding.exact and binding.start >= nearest.start)
        ]
    elif around:
        nearest, rivals = around[0], around
    else:
        return None
    if nearest.type_name is None or any(
        binding.type_name != nearest.type_name for binding in rivals
    ):
        return None
    return nearest


class _Parameters(NamedTuple):
    # Where a declaration's parameters end, and the spans of their default
    # values, which are terms: `(f : Nat)` in `(x : Nat := (f : Nat))` is `f`.
    end: int
    defaults: list[tuple[int, int]]


def _is_written_parameter(
    leaf: Node, raw: bytes, start: int, end: int, parameters: dict[int, _Parameters]
) -> bool:
    """Whether the name at `start`..`end` of the command's text is written as
    a parameter, `(name : T)`, where nothing else can be written so: in a
    constructor, or in a declaration's parameters, before the colon of its
    type and outside a default value. However the grammar read it
    (`(«meta» : Meta)` defeats it), it names no declaration. After that
    colon, and in a default, `(f 0 : T)` is `f` applied."""
    if not _BINDER_AFTER.match(raw, end) or not _BINDER_BEFORE.search(
        raw, max(0, start - _BINDER_WINDOW), start
    ):
        return False
    node = leaf.parent
    while node is not None and node.type not in _DECLARATIONS:
        if node.type == cs.TS_LEAN_CONSTRUCTOR:
            return True
        node = node.parent
    if node is None:
        return False
    if node.id not in parameters:
        parameters[node.id] = _declared_parameters(node)
    found = parameters[node.id]
    return leaf.start_byte < found.end and not any(
        default_start <= leaf.start_byte < default_end
        for default_start, default_end in found.defaults
    )


def _declared_parameters(declaration: Node) -> _Parameters:
    # A declaration's parameters end at the first `:` outside any bracket
    # after its name, which opens its type, or at its body. A default value
    # runs from a `:=` in a parameter's own bracket to the bracket's close.
    raw = declaration.text or b""
    base = declaration.start_byte
    name = declaration.child_by_field_name(cs.LEAN_FIELD_NAME)
    begin = name.end_byte - base if name is not None else 0
    mask = code_mask(raw)
    scan = _ParameterScan(base)
    for position in range(begin, len(raw)):
        if mask[position] == CODE and scan.ends_at(raw, position):
            return _Parameters(base + position, scan.defaults)
    return _Parameters(declaration.end_byte, scan.defaults)


class _ParameterScan:
    """The brackets of a declaration's parameters, read one byte of code at
    a time, and the default values found in them."""

    __slots__ = ("_base", "_depth", "_default_start", "defaults")

    def __init__(self, base: int) -> None:
        self._base = base
        self._depth = 0
        self._default_start: int | None = None
        self.defaults: list[tuple[int, int]] = []

    def ends_at(self, raw: bytes, position: int) -> bool:
        """Whether the parameters end at `position`: a `:` outside them."""
        if raw.startswith(_PARAMETER_OPENERS, position):
            self._depth += 1
        elif raw.startswith(_PARAMETER_CLOSERS, position):
            self._close(position)
        elif self._depth == 1 and raw.startswith(_DEFAULT_MARK, position):
            self._default_start = position
        elif not self._depth and raw[position] == _COLON:
            return True
        return False

    def _close(self, position: int) -> None:
        self._depth = max(0, self._depth - 1)
        if not self._depth and self._default_start is not None:
            self.defaults.append(
                (self._base + self._default_start, self._base + position)
            )
            self._default_start = None


class LeanCallee(NamedTuple):
    qualified_name: str
    # Whether Lean's own rule reaches it: by scope, and through the file's
    # imports. False for the one declaration of the name in a file nothing
    # imports.
    exact: bool
    arg_count: int | None


def lean_caller_scope(node: Node) -> lean_utils.LeanScope:
    """What is in scope inside a declaration: where it stands, and its own
    namespace, which Lean opens for its body (`add` inside `Point.double`
    is `Point.add`)."""
    scope = lean_utils.lean_scope_at(node)
    local = lean_utils.lean_local_name(node)
    if not local or cs.SEPARATOR_DOT not in local:
        return scope
    root_prefix = cs.LEAN_ROOT_NAMESPACE + cs.SEPARATOR_DOT
    absolute = local.startswith(root_prefix)
    parts = local.removeprefix(root_prefix).split(cs.SEPARATOR_DOT)[:-1]
    namespace = (*(() if absolute else scope.namespace), *parts)
    return scope._replace(namespace=namespace)


def _declared_function(
    written: str,
    scope: lean_utils.LeanScope,
    module_qn: str,
    names: LeanNames,
) -> LeanLookup | None:
    # What `written` names among the project's functions, the visible first
    # (LeanNames.find).
    found = names.find(lean_candidates(written, scope), module_qn, _FUNCTION_KINDS)
    return found if found.declared else None


def _named(
    use: LeanUse, scope: lean_utils.LeanScope, module_qn: str, names: LeanNames
) -> LeanCallee | None:
    # `a.b.c` is the function `a.b.c`, or `a.b` and a projection of what it
    # returns, or `a` and two.
    written = use.name
    while True:
        found = _declared_function(written, scope, module_qn, names)
        if found is not None:
            if found.qualified_name is None:
                return None
            arg_count = use.arg_count if written == use.name else None
            return LeanCallee(found.qualified_name, found.imported, arg_count)
        if cs.SEPARATOR_DOT not in written:
            return None
        written = written.rsplit(cs.SEPARATOR_DOT, 1)[0]


def _type_namespaces(
    type_name: str,
    scope: lean_utils.LeanScope,
    module_qn: str,
    names: LeanNames,
    class_inheritance: Mapping[str, list[str]],
) -> list[str]:
    # The full Lean names of a project type and of what it extends, nearest
    # first: where `p.f` is looked for when `p` is of that type.
    type_qn = names.resolve(lean_candidates(type_name, scope), module_qn, _TYPE_KINDS)
    found: list[str] = []
    pending = [type_qn] if type_qn is not None else []
    seen: set[str] = set()
    while pending:
        current = pending.pop(0)
        if current in seen:
            continue
        seen.add(current)
        owner = names.declaring_module(current)
        if owner is None:
            continue
        found.append(current[len(owner) + 1 :])
        pending.extend(class_inheritance.get(current, ()))
    return found


def _member(
    type_name: str,
    member: str,
    use: LeanUse,
    scope: lean_utils.LeanScope,
    module_qn: str,
    names: LeanNames,
    class_inheritance: Mapping[str, list[str]],
) -> LeanCallee | None:
    # `p.f x` with `p : T` is `T.f p x`: the function `f` in the namespace
    # of `T`, or of a type `T` extends. `p.f.g` is that and a projection.
    namespaces = _type_namespaces(type_name, scope, module_qn, names, class_inheritance)
    written = member
    while True:
        found = _member_lookup(namespaces, type_name, written, scope, module_qn, names)
        if found.declared:
            if found.qualified_name is None:
                return None
            # The receiver is the function's first argument.
            applied = (use.arg_count or 0) if written == member else 0
            return LeanCallee(found.qualified_name, found.imported, applied + 1)
        if cs.SEPARATOR_DOT not in written:
            return None
        written = written.rsplit(cs.SEPARATOR_DOT, 1)[0]


def _member_lookup(
    namespaces: list[str],
    type_name: str,
    written: str,
    scope: lean_utils.LeanScope,
    module_qn: str,
    names: LeanNames,
) -> LeanLookup:
    # The function `written` names in the namespace of a type, nearest first.
    for namespace in namespaces:
        found = names.lookup(f"{namespace}.{written}", module_qn, _FUNCTION_KINDS)
        if found.declared:
            return found
    # A type the project does not declare can still have functions the
    # project declares in its namespace (`def List.total`).
    return _declared_function(
        f"{type_name}.{written}", scope, module_qn, names
    ) or LeanLookup(False, None)


def lean_awaited_name(
    use: LeanUse,
    bound: Mapping[str, Sequence[LeanBinding]],
    scope: lean_utils.LeanScope,
    module_qn: str,
    names: LeanNames,
) -> str | None:
    """The name a use that resolved to no function waits on: the last part
    of what it names, as a declaring file offers it (`helper` for
    `Util.helper` and for `p.helper`). None for a local and a reserved word,
    which no file can declare, and for a name the project declares already
    (a type, or one declared twice): nothing new would settle it."""
    head, _, member = use.name.partition(cs.SEPARATOR_DOT)
    if (head in bound and not member) or head in cs.LEAN_RESERVED_WORDS:
        return None
    if not member and names.find(lean_candidates(use.name, scope), module_qn).declared:
        return None
    return use.name.rsplit(cs.SEPARATOR_DOT, 1)[-1]


def resolve_lean_use(
    use: LeanUse,
    bound: Mapping[str, Sequence[LeanBinding]],
    scope: lean_utils.LeanScope,
    module_qn: str,
    names: LeanNames,
    class_inheritance: Mapping[str, list[str]],
) -> LeanCallee | None:
    """The project function a use names, or None: a local, a field, a type,
    or something the project does not declare."""
    head, _, member = use.name.partition(cs.SEPARATOR_DOT)
    if head not in bound:
        return _named(use, scope, module_qn, names)
    if not member:
        return None
    binding = lean_typed_binding(bound[head], use.node.start_byte)
    if binding is None or binding.type_name is None:
        return None
    type_scope = scope if binding.scope is None else binding.scope
    return _member(
        binding.type_name, member, use, type_scope, module_qn, names, class_inheritance
    )


def lean_signature_end(declaration: Node) -> int:
    """Where a declaration's signature ends: at its `:=`, its `where` or its
    first match arm. Its own name names nothing before that, as the
    declaration does not exist until it is declared."""
    for child in declaration.children:
        if child.type == cs.TS_LEAN_MATCH_ARM or (
            not child.is_named and child.type in cs.LEAN_BODY_OPENERS
        ):
            return child.start_byte
    return declaration.end_byte


def lean_callers(root: Node) -> tuple[list[Node], list[Node]]:
    """A file's commands as the declarations that are callers of their own,
    and everything else, whose uses are the file's.

    A function declaration is found where a command can be: at the top, in
    a `declaration` holding its attributes, under `open ... in`, or in an
    error the parser recovered from.
    """
    functions: list[Node] = []
    others: list[Node] = []
    stack = [root]
    while stack:
        node = stack.pop()
        children = node.children
        for index in range(len(children) - 1, -1, -1):
            child = children[index]
            if _names_no_command(node, index, child):
                continue
            if child.type in cs.LEAN_FUNCTION_DEFINITION_TYPES:
                functions.append(child)
            elif _holds_commands(child):
                stack.append(child)
            else:
                others.append(child)
    functions.sort(key=lambda node: node.start_byte)
    others.sort(key=lambda node: node.start_byte)
    return functions, others


def _names_no_command(node: Node, index: int, child: Node) -> bool:
    # A comment, a token, or what `open` names: namespaces and the names it
    # brings in.
    if not child.is_named or child.type == cs.TS_LEAN_COMMENT:
        return True
    return node.type == cs.TS_LEAN_OPEN and bool(node.field_name_for_child(index))


def _holds_commands(node: Node) -> bool:
    # A node whose own children are the commands to read: one that holds a
    # function declaration, or an `open ... in`.
    wraps = node.type in (cs.TS_LEAN_DECLARATION, cs.TS_LEAN_OPEN, cs.TS_ERROR)
    return (wraps and _holds_function(node)) or _opens_for_a_command(node)


def _opens_for_a_command(node: Node) -> bool:
    # `open Foo in` and the command it opens `Foo` for: what that command
    # uses is read inside the opening, as Lean reads it.
    return node.type == cs.TS_LEAN_OPEN and any(
        not child.is_named and child.type == cs.LEAN_TOKEN_IN for child in node.children
    )


def _holds_function(node: Node) -> bool:
    stack = [node]
    while stack:
        current = stack.pop()
        for child in current.children:
            if not child.is_named:
                continue
            if child.type in cs.LEAN_FUNCTION_DEFINITION_TYPES:
                return True
            if child.type in (cs.TS_LEAN_DECLARATION, cs.TS_LEAN_OPEN, cs.TS_ERROR):
                stack.append(child)
    return False
