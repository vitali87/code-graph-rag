"""Names and scopes of Lean 4 declarations.

Two things in Lean's syntax are not in the tree where the other languages
keep them, and every Lean pass reads them through here so that the
definition and call passes agree on a name:

- A file is one flat run of commands. `namespace A` and `end A` are siblings
  of the declarations between them, so a declaration's namespace is whatever
  is open where it stands (`lean_scope_at`), not an ancestor.
- The grammar's identifier is narrower than Lean's: it has no subscripts
  (`h₁`) and few letter-like symbols (`𝒜`), and reads `beq_nil₂` as
  `beq_nil` and an error. A name is therefore read from the source text
  with Lean's own identifier rule, at the place the tree says a name is
  (`lean_name_at`).
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...language_spec import decode_node_text
from .recovery import CODE, code_mask, quotations

_DOTTED_NAME = re.compile(rf"\s*({cs.LEAN_DOTTED_NAME_PATTERN})")
# How far past a keyword a name is looked for: a name is on the keyword's
# line or the next, never a screen away.
_NAME_WINDOW = 512

# The keyword tokens a declaration opens with; its name follows the last.
_DECLARATION_KEYWORDS = frozenset(
    {
        cs.TS_LEAN_KW_DEF,
        cs.TS_LEAN_KW_THEOREM,
        cs.TS_LEAN_KW_LEMMA,
        cs.TS_LEAN_KW_ABBREV,
        cs.TS_LEAN_KW_INSTANCE,
        cs.TS_LEAN_KW_STRUCTURE,
        cs.TS_LEAN_KW_CLASS,
        cs.TS_LEAN_INDUCTIVE,
        cs.TS_LEAN_OPAQUE,
        cs.TS_LEAN_AXIOM,
        cs.TS_LEAN_CONSTANT,
    }
)
_DECLARATION_TYPES = frozenset(
    {*cs.LEAN_FUNCTION_DEFINITION_TYPES, *cs.LEAN_TYPE_DEFINITION_TYPES}
)
# The nodes a scope command can sit under besides the file itself: an error
# the parser recovered from, and the command an `open ... in` wraps.
_SCOPE_CONTAINERS = frozenset({cs.TS_ERROR, cs.TS_LEAN_OPEN})
_SCOPE_CACHE_SIZE = 8
# The leaves a name is made of.
_NAME_LEAVES = frozenset({cs.TS_LEAN_IDENTIFIER, cs.TS_LEAN_ESCAPED_IDENTIFIER})
_DOT_BYTE = b"."


class LeanScope(NamedTuple):
    """What is in scope at one place in a Lean file."""

    # The open namespaces, outermost first, each as its dotted parts.
    namespace: tuple[str, ...]
    # Namespaces opened whole (`open Foo`), in the order they were opened.
    opened: tuple[LeanOpen, ...]
    # Names opened one at a time (`open Foo (a b)`): the short name and what
    # it stands for.
    opened_names: dict[str, LeanAlias]
    # What an `open Foo hiding a b` leaves out of `Foo`.
    hidden: dict[str, frozenset[str]]
    # The section variables (`variable (p : Point)`) declared so far, in the
    # order they were: Lean binds each in every command after it, until the
    # section or namespace it is in ends.
    variables: tuple[LeanVariable, ...] = ()


class LeanVariable(NamedTuple):
    """A name a `variable` command binds, the name its type starts with,
    where it gives one, and the scope the command is written in, where that
    type is read: inside a namespace with a `Point` of its own, `p` keeps
    the `Point` it was declared with."""

    name: str
    type_name: str | None
    scope: LeanScope


class LeanOpen(NamedTuple):
    """A namespace opened whole, `open Foo`: `Foo` as written, and the full
    names it can be, nearest first. Lean finds the namespace when the open
    runs, so a namespace the use is nested in does not change it."""

    name: str
    forms: tuple[str, ...]


class LeanAlias(NamedTuple):
    """What `open Foo (a)` makes `a` stand for: `Foo.a`, read in the scope
    the open was written in. Lean resolves it when the open runs, so a later
    `open`, or a namespace the use is nested in, does not change it."""

    target: str
    scope: LeanScope


def lean_open(name: str, scope: LeanScope) -> LeanOpen:
    """What `open name` opens, written where `scope` holds. Lean finds an
    opened namespace as it finds a name: `open B` under `namespace A` opens
    `A.B` where there is one, and `open A B C` opens `A.B.C` through the
    `A.B` it opened before. The root `B` comes last."""
    namespaces = [
        cs.SEPARATOR_DOT.join(scope.namespace[:depth])
        for depth in range(len(scope.namespace), 0, -1)
    ]
    nearer = [f"{namespace}.{name}" for namespace in namespaces]
    nearer.extend(
        f"{form}.{name}" for earlier in scope.opened for form in earlier.forms
    )
    kept = [form for form in dict.fromkeys(nearer) if form != name][
        : cs.LEAN_OPEN_FORMS_LIMIT - 1
    ]
    return LeanOpen(name, (*kept, name))


_MUTUAL_WORD = cs.LEAN_KEYWORD_MUTUAL.encode()
# A line that is `mutual`, and perhaps a comment after it.
_MUTUAL_LINE = re.compile(
    rb"^[ \t]*(?P<keyword>" + _MUTUAL_WORD + rb")(?=[ \t]*(?:--|/-|\r?$))",
    re.MULTILINE,
)


class _Frame(NamedTuple):
    is_namespace: bool
    name: str | None
    opened: list[LeanOpen]
    opened_names: dict[str, LeanAlias]
    hidden: dict[str, frozenset[str]]
    variables: list[LeanVariable]
    # A `mutual` block, which the next bare `end` closes before anything.
    is_mutual: bool = False


class _Snapshot(NamedTuple):
    start_byte: int
    scope: LeanScope


class _LocalOpen(NamedTuple):
    # An `open ... in <command>`: what it opens, over that command alone.
    start_byte: int
    end_byte: int
    opened: tuple[LeanOpen, ...]
    opened_names: dict[str, LeanAlias]
    hidden: dict[str, frozenset[str]]


class _ScopeIndex(NamedTuple):
    # Kept with the index: while the root is referenced its tree is alive, so
    # no other tree can be given the same node id.
    root: Node
    snapshots: list[_Snapshot]
    local_opens: list[_LocalOpen]


class _ThreadScopes(threading.local):
    def __init__(self) -> None:
        self.by_root: OrderedDict[int, _ScopeIndex] = OrderedDict()


_SCOPES = _ThreadScopes()
_EMPTY_SCOPE = LeanScope((), (), {}, {})


def lean_name_at(node: Node, offset: int) -> str | None:
    """The dotted Lean name written in `node`'s text from `offset` on.

    Read with Lean's identifier rule, not the grammar's, so a name keeps the
    subscripts and letter-like symbols the grammar splits it at.
    """
    raw = node.text
    if raw is None or offset < 0:
        return None
    window = decode_node_text(raw[offset : offset + _NAME_WINDOW])
    found = _DOTTED_NAME.match(window)
    return found.group(1) if found else None


def lean_node_name(node: Node) -> str | None:
    """The dotted Lean name that starts where `node` does.

    For an identifier, an escaped identifier or a dotted reference: the text
    the grammar gave the node, extended over what Lean reads as part of the
    same name.
    """
    parent = node.parent
    if parent is None:
        return lean_name_at(node, 0)
    return lean_name_at(parent, node.start_byte - parent.start_byte)


def _name_offset(node: Node) -> int | None:
    # The end of the keyword run a declaration opens with (`class inductive`
    # is two keywords), as an offset into the declaration's own text.
    end: int | None = None
    for child in node.children:
        if child.is_named or child.type not in _DECLARATION_KEYWORDS:
            if end is not None or child.is_named:
                break
            continue
        end = child.end_byte
    return None if end is None else end - node.start_byte


def _declared_name(node: Node) -> str | None:
    offset = _name_offset(node)
    return None if offset is None else lean_name_at(node, offset)


def _is_instance(node: Node) -> bool:
    return node.type == cs.TS_LEAN_DEFINITION and any(
        not child.is_named and child.type == cs.TS_LEAN_KW_INSTANCE
        for child in node.children
    )


def lean_names_in(node: Node) -> list[tuple[int, str]]:
    """Every dotted name written under `node`, in source order, each with the
    byte it starts at.

    A dotted name is one name by Lean's lexical rule, wherever the grammar
    puts the dot: it reads `f A.b` as `(f A).b`, and a subscript as the end
    of an identifier. A name that follows a dot (`(f x).y`, `.inl`) is a
    member of something that is not a name, and is left out.
    """
    raw = node.text
    if raw is None:
        return []
    base = node.start_byte
    found: list[tuple[int, str]] = []
    covered = base
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type not in _NAME_LEAVES:
            stack.extend(reversed(current.children))
            continue
        start = current.start_byte
        if start < covered:
            continue
        name = lean_name_at(node, start - base)
        if name is None:
            continue
        covered = start + len(name.encode(cs.ENCODING_UTF8))
        if raw[start - base - 1 : start - base] == _DOT_BYTE and start > base:
            continue
        found.append((start, name))
    return found


def _instance_type_names(node: Node | None) -> list[str]:
    # The capitalised names of an instance's type, in source order, each by
    # its last dotted part: `ToString (Option α)` is `ToString`, `Option`.
    if node is None:
        return []
    names = [name.rsplit(cs.SEPARATOR_DOT, 1)[-1] for _, name in lean_names_in(node)]
    return [name for name in names if name[:1].isupper()]


def lean_instance_name(node: Node) -> str | None:
    """The name Lean gives an anonymous `instance`: `inst` and the
    capitalised names of its type (`instance : Add Point` is `instAddPoint`).

    Lean also appends the classes an instance assumes (`...OfMonad`); those
    are left out, and two instances this names alike are told apart by line.
    """
    type_names = _instance_type_names(node.child_by_field_name(cs.LEAN_FIELD_TYPE))
    if not type_names:
        return None
    return cs.LEAN_INSTANCE_NAME_PREFIX + "".join(type_names)


def lean_local_name(node: Node) -> str | None:
    """A declaration's own name as written, without its namespace."""
    # A keyword token has its keyword as its type (`structure` is both the
    # declaration and the word that opens it); only the declaration is named.
    if not node.is_named or node.type not in _DECLARATION_TYPES:
        return None
    if _is_instance(node):
        if node.child_by_field_name(cs.LEAN_FIELD_NAME) is None:
            written = _declared_name(node)
            # `instance : T` and `instance [C a] : T` have no name: what
            # follows the keyword is the type's colon or a binder.
            return written or lean_instance_name(node)
    return _declared_name(node)


def lean_simple_name(node: Node) -> str | None:
    """The last part of a declaration's name: `add` for `Point.add`."""
    local = lean_local_name(node)
    return local.rsplit(cs.SEPARATOR_DOT, 1)[-1] if local else None


def lean_keyword(node: Node) -> str | None:
    """The keyword a declaration is written with: `def`, `theorem`,
    `instance`, `structure`, `class`, `inductive`."""
    kind = node.child_by_field_name(cs.LEAN_FIELD_KIND)
    if kind is not None:
        return kind.type
    return next(
        (
            child.type
            for child in node.children
            if not child.is_named and child.type in _DECLARATION_KEYWORDS
        ),
        None,
    )


def _attributed(node: Node) -> Node:
    # The `declaration` that holds a declaration's attributes, or the
    # declaration itself when it has none.
    parent = node.parent
    if parent is not None and parent.type == cs.TS_LEAN_DECLARATION:
        return parent
    return node


def _modifiers_before(node: Node) -> list[str]:
    found: list[str] = []
    current = node.prev_sibling
    while (
        current is not None
        and not current.is_named
        and current.type in cs.LEAN_MODIFIER_KEYWORDS
    ):
        found.append(current.type)
        current = current.prev_sibling
    found.reverse()
    return found


def lean_modifiers(node: Node) -> list[str]:
    """The modifiers written before a declaration's keyword, in order:
    `private`, `protected`, `noncomputable`, ..."""
    outer = _attributed(node)
    before_attributes = _modifiers_before(outer) if outer is not node else []
    return [*before_attributes, *_modifiers_before(node)]


def lean_decorators(node: Node) -> list[str]:
    """A declaration's attributes, one per entry of its `@[...]` lists."""
    outer = _attributed(node)
    if outer is node:
        return []
    decorators: list[str] = []
    for attributes in outer.children_by_field_name(cs.LEAN_FIELD_ATTRIBUTES):
        for entry in attributes.named_children:
            if entry.type != cs.TS_LEAN_ATTRIBUTE_ENTRY or entry.text is None:
                continue
            text = " ".join(decode_node_text(entry.text).split())
            if text and text not in decorators:
                decorators.append(text)
    return decorators


def lean_modifiers_and_decorators(node: Node) -> tuple[list[str], list[str]]:
    """What a Lean declaration records as its modifiers and decorators.

    A function's modifiers end with its keyword unless that is `def`:
    `theorem`, `lemma`, `abbrev`, `instance`, `opaque` and `axiom` say what
    kind of declaration it is, which no other property does.
    """
    modifiers = lean_modifiers(node)
    keyword = lean_keyword(node)
    if (
        node.type in cs.LEAN_FUNCTION_DEFINITION_TYPES
        and keyword
        and keyword != cs.TS_LEAN_KW_DEF
    ):
        modifiers.append(keyword)
    return modifiers, lean_decorators(node)


def lean_is_private(node: Node) -> bool:
    return cs.TS_LEAN_KW_PRIVATE in lean_modifiers(node)


def lean_decorated_start_row(node: Node) -> int:
    """The row a declaration's attributes start on, or its own."""
    return _attributed(node).start_point[0]


def lean_is_type_class(node: Node) -> bool:
    """Whether a type declaration is a type class: `class`, or `class
    inductive`."""
    return node.type == cs.TS_LEAN_CLASS_INDUCTIVE or (
        node.type == cs.TS_LEAN_STRUCTURE and lean_keyword(node) == cs.TS_LEAN_KW_CLASS
    )


def lean_text(node: Node | None) -> str | None:
    """A node's source text on one line, or None when it has none."""
    if node is None or node.text is None:
        return None
    return " ".join(decode_node_text(node.text).split()) or None


def lean_binders(node: Node) -> list[Node]:
    """A declaration's binders in order: each `(a b : T)`, `{α}`, `[C α]`,
    or a bare name. `def` holds them in one `binders` node, `instance`
    directly."""
    found: list[Node] = []
    for child in node.children_by_field_name(cs.LEAN_FIELD_BINDERS):
        if child.type == cs.TS_LEAN_BINDERS:
            found.extend(child.named_children)
        elif child.is_named:
            found.append(child)
    return [binder for binder in found if binder.type != cs.TS_ERROR]


def lean_binder_names(binder: Node) -> list[Node]:
    """The identifiers a binder (or a structure field) binds: itself when it
    is a bare name, else the children under its `name` field."""
    if binder.type in _NAME_LEAVES:
        return [binder]
    return [
        child
        for child in binder.children_by_field_name(cs.LEAN_FIELD_NAME)
        if child.type in _NAME_LEAVES
    ]


def lean_base_names(node: Node) -> list[str]:
    """The types a `structure` or `class` extends, each by the name its
    base starts with: `extends Point, Functor F` is `Point`, `Functor`."""
    bases: list[str] = []
    for base in node.children_by_field_name(cs.LEAN_FIELD_EXTENDS):
        if not base.is_named:
            continue
        names = lean_names_in(base)
        if names:
            bases.append(names[0][1])
    return bases


def _single_argument(text: str) -> str | None:
    # The text of an application's one argument: a name, or one bracketed
    # group that runs to the end. None when there are none or several.
    text = text.strip()
    if not text:
        return None
    if _DOTTED_NAME.fullmatch(text):
        return text
    if text[0] != "(" or text[-1] != ")":
        return None
    depth = 0
    for index, character in enumerate(text):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0 and index != len(text) - 1:
                return None
    return text[1:-1] if depth == 0 else None


def lean_instance_parts(node: Node) -> tuple[str, str] | None:
    """The class and the type of `instance : C T`, each by name: `(Area,
    Box)` for `instance [Area α] : Area (Box α)`.

    Only a class applied to one type: `Coe Nat Int` relates two types and is
    neither's alone. Read from the type's text, since the grammar puts the
    dot of a dotted argument (`Area Geo.Box`) on the application.
    """
    if not _is_instance(node):
        return None
    text = lean_text(node.child_by_field_name(cs.LEAN_FIELD_TYPE))
    if text is None:
        return None
    head = _DOTTED_NAME.match(text)
    if head is None:
        return None
    argument = _single_argument(text[head.end() :])
    if argument is None:
        return None
    type_name = _DOTTED_NAME.match(argument)
    if type_name is None:
        return None
    return head.group(1), type_name.group(1)


def lean_declaration_name(node: Node) -> str | None:
    """A declaration's full dotted name: its namespace, then its own name.

    `_root_.A.b` is `A.b` whatever is open. None for a node that declares
    nothing, or whose name the source does not give.
    """
    local = lean_local_name(node)
    if not local:
        return None
    root_prefix = cs.LEAN_ROOT_NAMESPACE + cs.SEPARATOR_DOT
    if local.startswith(root_prefix):
        return local.removeprefix(root_prefix) or None
    namespace = lean_scope_at(node).namespace
    return cs.SEPARATOR_DOT.join((*namespace, local))


def _field_names(node: Node, field: str) -> list[str]:
    # The dotted names written under one field. A dotted name is several
    # children of the field (`A`, `.`, `B`); a new name starts at a child
    # that does not follow a dot.
    names: list[str] = []
    after_dot = False
    for child in node.children_by_field_name(field):
        if not child.is_named:
            after_dot = child.type == cs.SEPARATOR_DOT
            continue
        if not after_dot:
            name = lean_node_name(child)
            if name:
                names.append(name)
        after_dot = False
    return names


def _open_parts(
    node: Node,
) -> tuple[tuple[str, ...], dict[str, str], dict[str, frozenset[str]]]:
    namespaces = _field_names(node, cs.LEAN_FIELD_NAMESPACE)
    only = _field_names(node, cs.LEAN_FIELD_ONLY)
    hiding = _field_names(node, cs.LEAN_FIELD_HIDING)
    if only:
        # `open Foo (a b)`: the listed names alone, each from `Foo`.
        return (
            (),
            {
                name: cs.SEPARATOR_DOT.join((namespace, name))
                for namespace in namespaces
                for name in only
            },
            {},
        )
    hidden = (
        {namespace: frozenset(hiding) for namespace in namespaces} if hiding else {}
    )
    return tuple(namespaces), {}, hidden


def _wrapped_command(open_node: Node) -> Node | None:
    # The command an `open ... in` applies to: the one named child that is
    # not part of the open's own name lists.
    for index, child in enumerate(open_node.children):
        if child.is_named and open_node.field_name_for_child(index) is None:
            return child
    return None


def _close(frames: list[_Frame], name: str | None) -> None:
    # `end A` closes the innermost scope named `A`, and those inside it. A
    # bare `end` closes a `mutual` block or an anonymous section; a
    # namespace is closed by name, so a bare `end` under one closes nothing.
    if name is None:
        if len(frames) > 1 and (frames[-1].is_mutual or frames[-1].name is None):
            frames.pop()
        return
    # `end A.B` closes the innermost scopes that together are `A.B`: two
    # namespaces, `A` then `B`, or one section named `A.B`.
    for index in range(len(frames) - 1, 0, -1):
        names = [frame.name for frame in frames[index:]]
        if None not in names and cs.SEPARATOR_DOT.join(map(str, names)) == name:
            del frames[index:]
            return
    for index in range(len(frames) - 1, 0, -1):
        if frames[index].name == name:
            del frames[index:]
            return


def _scope_of(frames: list[_Frame]) -> LeanScope:
    namespace: list[str] = []
    opened: list[LeanOpen] = []
    opened_names: dict[str, LeanAlias] = {}
    hidden: dict[str, frozenset[str]] = {}
    variables: list[LeanVariable] = []
    for frame in frames:
        if frame.is_namespace and frame.name:
            namespace.extend(frame.name.split(cs.SEPARATOR_DOT))
        opened.extend(name for name in frame.opened if name not in opened)
        opened_names.update(frame.opened_names)
        for name, names in frame.hidden.items():
            hidden[name] = hidden.get(name, frozenset()) | names
        variables.extend(frame.variables)
    return LeanScope(
        tuple(namespace), tuple(opened), opened_names, hidden, tuple(variables)
    )


def _variables_of(command: Node, here: LeanScope) -> list[LeanVariable]:
    # `variable (p : Point) {q r : Point} [inst : Add Point]`: each name a
    # binder declares, with the name its type starts with.
    found: list[LeanVariable] = []
    for binder in command.named_children:
        type_node = binder.child_by_field_name(cs.LEAN_FIELD_TYPE)
        names = lean_names_in(type_node) if type_node is not None else []
        type_name = (
            names[0][1]
            if type_node is not None and names and names[0][0] == type_node.start_byte
            else None
        )
        found.extend(
            LeanVariable(name, type_name, here)
            for name in _field_names(binder, cs.LEAN_FIELD_NAME)
        )
    return found


def _scope_commands(root: Node) -> list[Node]:
    # The scope commands of a file in source order, found where a command
    # can be: at the top, in a recovered error, or wrapped by `open ... in`.
    commands: list[Node] = []
    stack = [root]
    while stack:
        node = stack.pop()
        for child in reversed(node.children):
            if not child.is_named:
                continue
            if child.type in (
                cs.TS_LEAN_NAMESPACE,
                cs.TS_LEAN_SECTION,
                cs.TS_LEAN_END,
                cs.TS_LEAN_OPEN,
                cs.TS_LEAN_VARIABLE,
            ):
                commands.append(child)
            if child.type in _SCOPE_CONTAINERS:
                stack.append(child)
    commands.sort(key=lambda node: (node.start_byte, -node.end_byte))
    return commands


def lean_import_is_private(statement: Node) -> bool:
    """Whether an `import` is the importing file's alone: in a file of Lean's
    module system (one that opens with `module`), every import but a `public`
    one. Outside it, every import is passed on to what imports the file."""
    if statement.child_by_field_name(cs.LEAN_FIELD_VISIBILITY) is not None:
        return False
    root = _root_of(statement)
    return any(child.type == cs.TS_LEAN_MODULE_HEADER for child in root.named_children)


def _mutual_lines(root: Node) -> list[int]:
    """Where each `mutual` that opens a block ends: a line that is the word
    alone, or with a comment after it. The grammar has no rule for the
    keyword and reads it as a name, often of the command above it (`open A`
    then `mutual` is `open A mutual` to it), so the blocks it opens are found
    in the text. One a syntax quotation holds is the macro's text."""
    text = root.text
    if text is None or _MUTUAL_WORD not in text:
        return []
    mask = code_mask(text)
    quoted = quotations(text, mask)
    return [
        root.start_byte + found.end()
        for found in _MUTUAL_LINE.finditer(text)
        if mask[found.start("keyword")] == CODE
        and not any(start < found.start() < end for start, end in quoted)
    ]


def _build_index(root: Node) -> _ScopeIndex:
    frames = [_Frame(False, None, [], {}, {}, [])]
    snapshots = [_Snapshot(0, _EMPTY_SCOPE)]
    local_opens: list[_LocalOpen] = []
    mutual_ends = _mutual_lines(root)
    next_mutual = 0
    for command in _scope_commands(root):
        # A `mutual` block opens where its line ends, so every command after
        # it is inside, and its `end` closes it first.
        while (
            next_mutual < len(mutual_ends)
            and mutual_ends[next_mutual] <= command.start_byte
        ):
            frames.append(_Frame(False, None, [], {}, {}, [], is_mutual=True))
            snapshots.append(_Snapshot(mutual_ends[next_mutual], _scope_of(frames)))
            next_mutual += 1
        if _apply_scope_command(command, frames, local_opens):
            # A wrapped command starts inside its `open`, so the open's own
            # snapshot would hide it; an open that wraps nothing ends its
            # line.
            snapshots.append(_Snapshot(command.end_byte, _scope_of(frames)))
    return _ScopeIndex(root, snapshots, local_opens)


def _apply_scope_command(
    command: Node, frames: list[_Frame], local_opens: list[_LocalOpen]
) -> bool:
    # Open, close or change the scope `command` does. False when what
    # follows it is in the scope before it: a nameless `namespace`, or an
    # `open ... in`, which covers only the command it wraps.
    match command.type:
        case cs.TS_LEAN_NAMESPACE:
            names = _field_names(command, cs.LEAN_FIELD_NAME)
            if not names:
                return False
            # `namespace A.B` opens `A`, then `B` inside it: `end B` closes
            # `B` alone.
            for part in names[0].split(cs.SEPARATOR_DOT):
                frames.append(_Frame(True, part, [], {}, {}, []))
        case cs.TS_LEAN_SECTION:
            names = _field_names(command, cs.LEAN_FIELD_NAME)
            frames.append(_Frame(False, names[0] if names else None, [], {}, {}, []))
        case cs.TS_LEAN_END:
            names = _field_names(command, cs.LEAN_FIELD_NAME)
            _close(frames, names[0] if names else None)
        case cs.TS_LEAN_VARIABLE:
            here = _with_local_opens(_scope_of(frames), local_opens, command.start_byte)
            frames[-1].variables.extend(_variables_of(command, here))
        case _:
            return _apply_open(command, frames, local_opens)
    return True


def _apply_open(
    command: Node, frames: list[_Frame], local_opens: list[_LocalOpen]
) -> bool:
    # An `open`: into the innermost scope, or, for `open ... in`, over the
    # command it wraps alone (and then False).
    names, targets, hidden = _open_parts(command)
    # Read where the open is written, inside any `open ... in` around it:
    # `open A in open B (f) in` finds `B` as `A.B`.
    here = _with_local_opens(_scope_of(frames), local_opens, command.start_byte)
    opened: list[LeanOpen] = []
    for name in names:
        if name != cs.LEAN_KEYWORD_MUTUAL:
            opened.append(
                lean_open(name, here._replace(opened=(*here.opened, *opened)))
            )
    opened_names = {name: LeanAlias(target, here) for name, target in targets.items()}
    wrapped = _wrapped_command(command)
    if wrapped is not None:
        local_opens.append(
            _LocalOpen(
                wrapped.start_byte,
                wrapped.end_byte,
                tuple(opened),
                opened_names,
                hidden,
            )
        )
        return False
    top = frames[-1]
    top.opened.extend(opened)
    top.opened_names.update(opened_names)
    top.hidden.update(hidden)
    return True


def _root_of(node: Node) -> Node:
    current = node
    while (parent := current.parent) is not None:
        current = parent
    return current


def _index_for(root: Node) -> _ScopeIndex:
    cache = _SCOPES.by_root
    index = cache.get(root.id)
    if index is None:
        index = _build_index(root)
        cache[root.id] = index
        if len(cache) > _SCOPE_CACHE_SIZE:
            cache.popitem(last=False)
    else:
        cache.move_to_end(root.id)
    return index


def lean_scope_at(node: Node) -> LeanScope:
    """The namespaces open, and the names opened, where `node` starts."""
    index = _index_for(_root_of(node))
    position = node.start_byte
    scope = _EMPTY_SCOPE
    low, high = 0, len(index.snapshots)
    while low < high:
        middle = (low + high) // 2
        if index.snapshots[middle].start_byte <= position:
            low = middle + 1
        else:
            high = middle
    if low:
        scope = index.snapshots[low - 1].scope
    return _with_local_opens(scope, index.local_opens, position)


def _with_local_opens(
    scope: LeanScope, local_opens: list[_LocalOpen], position: int
) -> LeanScope:
    # `scope` and what the `open ... in`s around `position` bring in.
    covering = [
        local for local in local_opens if local.start_byte <= position < local.end_byte
    ]
    if not covering:
        return scope
    opened = list(scope.opened)
    opened_names = dict(scope.opened_names)
    hidden = dict(scope.hidden)
    for local in covering:
        opened.extend(name for name in local.opened if name not in opened)
        opened_names.update(local.opened_names)
        for name, names in local.hidden.items():
            hidden[name] = hidden.get(name, frozenset()) | names
    return LeanScope(
        scope.namespace, tuple(opened), opened_names, hidden, scope.variables
    )
