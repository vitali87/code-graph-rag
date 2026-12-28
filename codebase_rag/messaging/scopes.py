"""What the names in a source file stand for at one point of it."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field

from ..parsers.io_access.brokers.base import Broker
from .arguments import Value
from .facts import File, Name

_SELF = frozenset({"self", "this"})


@dataclass(slots=True)
class Meaning:
    """What a variable was given: a client, a topic object or a topic's name.

    Without a `value` the variable is read by its own name: a function, or a
    constant of the module, which other files import too.
    """

    value: Name | None = field(default_factory=Name)
    client: Broker | None = None
    # The topic, queue or exchange that an object stands for.
    handle: Name | None = None
    items: tuple[Name, ...] = ()
    fields: dict[str, Name] = field(default_factory=dict)

    def shared(self) -> Meaning:
        """The same for a constant of the module, which is read by name."""
        return Meaning(value=None, client=self.client, handle=self.handle)

    def joined(self, other: Meaning) -> Meaning:
        """What a variable stands for that was given either of the two.

        A topic must be certain. A client of one broker stays one beside a
        placeholder such as `None`.
        """
        same = self.value in (None, other.value)
        handles = {self.handle, other.handle} - {None}
        return Meaning(
            value=self.value if same else Name(),
            client=_either(self.client, other.client),
            handle=Name() if len(handles) > 1 else next(iter(handles), None),
            items=self.items if self.items == other.items else (),
            fields=self.fields if self.fields == other.fields else {},
        )


def _either(first: Broker | None, second: Broker | None) -> Broker | None:
    if first and second:
        return first if first == second else None
    return first or second


@dataclass(slots=True)
class _Variable:
    # Which declaration this is. An assignment keeps the number of the one it
    # changes, and 0 stands for a variable that no block declares.
    number: int
    meaning: Meaning
    # Whether the declaration itself, or an assignment since, gave a meaning.
    given: bool = True
    # Set by an assignment inside a block to a variable declared outside it.
    outer: bool = False


@dataclass(slots=True)
class _Frame:
    # A module or a class body, whose names hold wherever they are declared.
    member: bool
    variables: dict[str, _Variable] = field(default_factory=dict)
    libraries: list[Broker] = field(default_factory=list)


class Scopes:
    """The variables in force while a reader walks a file from top to bottom.

    Each name keeps its declarations innermost last, so a lookup costs the
    same however deep the blocks are nested.
    """

    def __init__(self, file: File) -> None:
        self.file = file
        self._names: dict[str, list[_Variable]] = defaultdict(list)
        self._members: dict[str, list[_Variable]] = defaultdict(list)
        self._frames = [_Frame(member=True)]
        self._libraries: Counter[Broker] = Counter()
        self._declared = 0

    @property
    def member(self) -> bool:
        return self._frames[-1].member

    def enter(self, *, member: bool = False) -> None:
        self._frames.append(_Frame(member))

    def leave(self) -> None:
        frame = self._frames.pop()
        self._libraries.subtract(frame.libraries)
        for name, variable in frame.variables.items():
            self._names[name].pop()
            if frame.member:
                self._members[name].pop()
            if variable.outer:
                self._join(name, variable.meaning)

    def declare(
        self,
        name: str,
        meaning: Meaning | None = None,
        *,
        given: bool = True,
    ) -> None:
        """Give `name` a meaning until the end of the block being read."""
        self._declared += 1
        self._bind(name, meaning or Meaning(), self._declared, given=given)

    def _bind(
        self,
        name: str,
        meaning: Meaning,
        number: int,
        *,
        given: bool = True,
        outer: bool = False,
    ) -> None:
        frame = self._frames[-1]
        meaning = self._settled(meaning)
        if frame.member:
            meaning = self._publish(name, meaning, given=given)
        variable = _Variable(number, meaning, given, outer)
        for stacks in (self._names, self._members) if frame.member else (self._names,):
            if name in frame.variables:
                stacks[name].pop()
            stacks[name].append(variable)
        frame.variables[name] = variable

    def assign(self, name: str, meaning: Meaning, *, inherited: bool = True) -> None:
        """Give a declared variable another meaning.

        After the block, one that was declared outside it may still have the
        meaning it had before. One that nothing declares is the module's own,
        unless it can also be `inherited` from a class in another file.
        """
        here = self._frames[-1].variables.get(name)
        declared = self._names.get(name)
        if not declared and not inherited:
            self.declare(name, meaning)
            return
        self._bind(
            name,
            meaning,
            declared[-1].number if declared else 0,
            outer=here is None or here.outer,
        )

    def _settled(self, meaning: Meaning) -> Meaning:
        # `b = a` keeps what `a` means now, whatever `a` is given later.
        return Meaning(
            value=self.topic(meaning.value) if meaning.value else None,
            client=meaning.client,
            handle=self.topic(meaning.handle) if meaning.handle else None,
            items=tuple(self.topic(item) for item in meaning.items),
            fields={key: self.topic(name) for key, name in meaning.fields.items()},
        )

    def _publish(self, name: str, meaning: Meaning, *, given: bool) -> Meaning:
        """Record a constant that the rest of the file, or another, reads."""
        top = len(self._frames) == 1
        known = meaning.handle or meaning.value
        if given and known is not None and (top or known != Name()):
            self._constant(name, known, certain=top)
        for key, value in meaning.fields.items():
            self.file.constants[f"{name}.{key}"] = value
        if meaning.items:
            self.file.sequences[name] = meaning.items
        return meaning.shared() if top else meaning

    def _constant(self, name: str, value: Name, *, certain: bool) -> None:
        # Two classes of a file can each hold an `ORDERS` of their own.
        previous = self.file.constants.get(name, value)
        known = certain or previous == value
        self.file.constants[name] = value if known else Name()

    def _join(self, name: str, meaning: Meaning) -> None:
        stack = self._names[name]
        if not stack:
            self._global(name, meaning)
            return
        variable = stack[-1]
        if variable.meaning.value is None:
            self._reassigned(name, meaning)
            meaning = meaning.shared()
        variable.meaning = (
            variable.meaning.joined(meaning) if variable.given else meaning
        )
        variable.given = True

    def _reassigned(self, name: str, meaning: Meaning) -> None:
        known = meaning.handle or meaning.value
        if known is not None:
            self._constant(name, known, certain=False)

    def _global(self, name: str, meaning: Meaning) -> None:
        self._reassigned(name, meaning)
        variable = _Variable(0, meaning.shared())
        self._names[name].append(variable)
        self._members[name].append(variable)
        self._frames[0].variables[name] = variable

    def _find(self, path: str) -> _Variable | None:
        head, dot, rest = path.partition(".")
        if not dot:
            stack = self._names.get(path)
        elif head in _SELF:
            stack = self._members.get(rest)
        else:
            return None
        return stack[-1] if stack else None

    def topic(self, name: Name) -> Name:
        """The topic a name stands for here, or the name itself when only the
        module it is declared in can tell."""
        head, dot, rest = name.reference.partition(".")
        stack = self._names.get(head)
        if not stack or head in _SELF:
            return name
        meaning = stack[-1].meaning
        if not dot and meaning.handle is not None:
            return meaning.handle
        if meaning.value is None:
            return name
        if not dot:
            return meaning.value
        if meaning.value.reference:
            return Name(reference=f"{meaning.value.reference}.{rest}").bounded()
        return meaning.fields.get(rest, Name())

    def topics(self, value: Value) -> Iterator[Name]:
        variable = self._find(value.name.reference)
        if not value.items and variable and variable.meaning.items:
            yield from variable.meaning.items
            return
        for name in value.names():
            yield self.topic(name)

    def handler(self, path: str) -> str:
        """The function a callback names, or nothing where a variable of the
        same name hides it."""
        head, dot, rest = path.partition(".")
        stack = self._names.get(head)
        if not stack or head in _SELF or stack[-1].meaning.value is None:
            return path
        known = stack[-1].meaning.value.reference
        return f"{known}{dot}{rest}" if known else ""

    def handle(self, receiver: str) -> Name | None:
        variable = self._find(receiver)
        return variable.meaning.handle if variable else None

    def client(self, receiver: str) -> Broker | None:
        if variable := self._find(receiver):
            return variable.meaning.client
        # `services.template` is the field declared as `template`, never a
        # parameter of the method being read.
        stack = self._members.get(receiver.rpartition(".")[2])
        return stack[-1].meaning.client if stack and "." in receiver else None

    def registration(self, receiver: str) -> str:
        """An identity for the client a handler is registered with."""
        variable = self._find(receiver)
        if variable is None or not variable.number:
            return receiver
        return f"{receiver}#{variable.number}"

    def callback(self, receiver: str, path: str) -> None:
        # Two handlers for one client leave it open which of them a
        # subscription gets.
        key, handler = self.registration(receiver), self.handler(path)
        known = self.file.callbacks.setdefault(key, handler)
        if known != handler:
            self.file.callbacks[key] = ""

    def add_library(self, broker: Broker) -> None:
        self._libraries[broker] += 1
        self._frames[-1].libraries.append(broker)

    def uses(self, broker: Broker) -> bool:
        return self._libraries[broker] > 0

    def only_library(self) -> Broker | None:
        used = [broker for broker, count in self._libraries.items() if count > 0]
        return used[0] if len(used) == 1 else None
