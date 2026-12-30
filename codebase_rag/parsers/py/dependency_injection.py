"""Resolve pytest injection statically, without importing the suite."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from tree_sitter import Node

from ... import constants as cs
from ...types_defs import NodeType
from ..utils import safe_decode_text

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping
    from pathlib import Path

    from .type_inference import PythonTypeInferenceEngine


@dataclass(frozen=True, slots=True)
class Fixture:
    """A fixture's definition, by where its function is and not by its node.

    A node keeps its whole file's tree alive, past what the AST cache allows.
    """

    module: str
    qn: str
    # What tests request it by: its `name=`, or the function's own name.
    name: str
    explicit: bool
    autouse: bool
    requests: tuple[str, ...]
    span: tuple[int, int]

    def bound_as(self, binding: str) -> str:
        """What a module that binds the function as `binding` offers it as."""
        return self.name if self.explicit else binding


@dataclass(frozen=True, slots=True)
class Injection:
    fixture: Fixture
    # Whether a parameter receives it, not a mark or `autouse` alone.
    by_parameter: bool


@dataclass(frozen=True, slots=True)
class _Marks:
    """What the marks on one function, class or module say of its tests."""

    uses: frozenset[str] = frozenset()
    # Parameters `parametrize` fills, which no fixture then does.
    direct: frozenset[str] = frozenset()

    def __or__(self, other: _Marks) -> _Marks:
        return _Marks(self.uses | other.uses, self.direct | other.direct)


@dataclass(frozen=True, slots=True)
class _Scope:
    """One class or module: its fixtures by the name bound there."""

    bindings: Mapping[str, Fixture]
    marks: _Marks = _Marks()

    def fixture(self, name: str) -> Fixture | None:
        return self.offered().get(name)

    def offered(self) -> dict[str, Fixture]:
        return {
            fixture.bound_as(binding): fixture
            for binding, fixture in self.bindings.items()
        }


@dataclass(frozen=True, slots=True)
class _View:
    """Where a test's fixtures are looked up: the scopes, nearest first, and
    the names a mark gives a value instead."""

    owners: tuple[str, ...]
    direct: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class _Uses:
    view: _View
    injections: dict[str, Injection]
    is_test: bool


_NOTHING = _Uses(_View(()), {}, False)
_EMPTY_SCOPE = _Scope({})


def _name(node: Node) -> str:
    name = node.child_by_field_name(cs.FIELD_NAME)
    return (safe_decode_text(name) or "") if name is not None else ""


def _undecorated(node: Node) -> Node:
    if node.type != cs.TS_PY_DECORATED_DEFINITION:
        return node
    return node.child_by_field_name(cs.FIELD_DEFINITION) or node


def _definitions(body: Node, kind: str) -> Iterator[Node]:
    """The functions or classes written directly in `body`."""
    for child in body.named_children:
        if (definition := _undecorated(child)).type == kind:
            yield definition


def _decorators(definition: Node) -> list[Node]:
    """The expressions that decorate `definition`."""
    parent = definition.parent
    if parent is None or parent.type != cs.TS_PY_DECORATED_DEFINITION:
        return []
    return [
        decorator.named_children[0]
        for decorator in parent.named_children
        if decorator.type == cs.TS_PY_DECORATOR and decorator.named_children
    ]


def _enclosing(definition: Node) -> Node | None:
    scope = definition.parent
    if scope is not None and scope.type == cs.TS_PY_DECORATED_DEFINITION:
        scope = scope.parent
    return scope


def _callee(expression: Node) -> Node:
    return expression.child_by_field_name(cs.TS_FIELD_FUNCTION) or expression


def _arguments(call: Node) -> tuple[list[Node], dict[str, Node]]:
    """A call's positional arguments, and its keyword arguments' values."""
    positional: list[Node] = []
    keywords: dict[str, Node] = {}
    if (args := call.child_by_field_name(cs.FIELD_ARGUMENTS)) is None:
        return positional, keywords
    for arg in args.named_children:
        if arg.type != cs.TS_PY_KEYWORD_ARGUMENT:
            if arg.type != cs.TS_COMMENT:
                positional.append(arg)
        elif (value := arg.child_by_field_name(cs.FIELD_VALUE)) is not None:
            keywords[_name(arg)] = value
    return positional, keywords


def _string(node: Node) -> str | None:
    """A string literal's text; None for anything else, an f-string too."""
    if node.type != cs.TS_PY_STRING:
        return None
    parts = node.named_children
    if any(part.type == cs.TS_PY_INTERPOLATION for part in parts):
        return None
    return "".join(
        safe_decode_text(part) or ""
        for part in parts
        if part.type == cs.TS_PY_STRING_CONTENT
    )


def _elements(node: Node) -> list[Node]:
    """A list's or tuple's elements, or the one expression `node` is."""
    if node.type not in (cs.TS_PY_LIST, cs.TS_PY_TUPLE):
        return [node]
    return [child for child in node.named_children if child.type != cs.TS_COMMENT]


def _strings(nodes: Iterable[Node]) -> frozenset[str]:
    return frozenset(text for node in nodes if (text := _string(node)))


def _direct_names(call: Node) -> frozenset[str]:
    """The parameters a `parametrize` mark gives a value of its own: all it
    names but those `indirect` hands to their fixtures."""
    positional, keywords = _arguments(call)

    def argument(index: int, name: str) -> Node | None:
        return positional[index] if index < len(positional) else keywords.get(name)

    argnames = argument(cs.PYTEST_ARGNAMES_INDEX, cs.PYTEST_ARGNAMES)
    if argnames is None:
        return frozenset()
    # One string lists the names with commas between them.
    names = frozenset(
        part.strip()
        for text in _strings(_elements(argnames))
        for part in text.split(cs.CHAR_COMMA)
    )
    indirect = argument(cs.PYTEST_INDIRECT_INDEX, cs.PYTEST_INDIRECT)
    if indirect is None:
        return names
    if indirect.type == cs.TS_PY_TRUE:
        return frozenset()
    return names - _strings(_elements(indirect))


def _module_marks(body: Node) -> list[Node]:
    """The marks a module's or a class's `pytestmark` holds."""
    marks: list[Node] = []
    for statement in body.named_children:
        if statement.type != cs.TS_PY_EXPRESSION_STATEMENT:
            continue
        for assignment in statement.named_children:
            if assignment.type != cs.TS_PY_ASSIGNMENT:
                continue
            target = assignment.child_by_field_name(cs.FIELD_LEFT)
            value = assignment.child_by_field_name(cs.FIELD_RIGHT)
            if (
                target is not None
                and value is not None
                and safe_decode_text(target) == cs.PYTEST_MODULE_MARKS
            ):
                marks = _elements(value)
    return marks


def _parameters(function: Node) -> tuple[str, ...]:
    """The parameters pytest fills: those without a default."""
    params = function.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return ()
    names: list[str] = []
    for param in params.named_children:
        if param.type == cs.TS_PY_TYPED_PARAMETER and param.named_children:
            param = param.named_children[0]
        if param.type == cs.TS_PY_IDENTIFIER and (name := safe_decode_text(param)):
            names.append(name)
    return tuple(name for name in names if name not in cs.PY_RECEIVER_PARAM_NAMES)


def _first_yield(function: Node) -> Node | None:
    """The first `yield` of the function's own body."""
    body = function.child_by_field_name(cs.FIELD_BODY)
    stack = [body] if body is not None else []
    while stack:
        node = stack.pop()
        if node.type == cs.TS_PY_YIELD:
            return node
        if (
            node.type not in cs.PY_CALLABLE_CLOSURE_TYPES
            and node.type != cs.TS_PY_CLASS_DEFINITION
        ):
            stack.extend(reversed(node.named_children))
    return None


class PytestFixtures:
    """One cache per call pass, none of it holding a syntax node.

    A fixture can request the parent fixture of the same name. A sentinel is
    kept while a module's scope is being read, to break the cycles of an
    invalid suite.
    """

    def __init__(self, engine: PythonTypeInferenceEngine) -> None:
        self.engine = engine
        self._conftests: dict[Path, str] | None = None
        self._scopes: dict[str, _Scope] = {}
        self._chains: dict[str, tuple[str, ...]] = {}
        # The last function asked about: the call pass asks several times.
        self._last: (
            tuple[tuple[str, int, tuple[Fixture, _View] | None], _Uses] | None
        ) = None
        # The fixture whose type is being read and the test it is read for,
        # whose nearer fixtures the fixture's own parameters then receive.
        self._requester: tuple[Fixture, _View] | None = None

    def clear(self) -> None:
        self._conftests = None
        self._scopes.clear()
        self._chains.clear()
        self._last = None

    # --- what a call pass asks ------------------------------------------------

    def injections(self, caller: Node, module: str) -> dict[str, Injection]:
        """The fixtures `caller` requests itself, by the name it uses."""
        return self._uses(caller, module).injections

    def requested(self, caller: Node, module: str) -> dict[str, str]:
        """The fixtures pytest runs for `caller`: {qualified name: the name
        each is requested by}.

        A fixture's own request of `store` is an edge from that fixture to
        the `store` it sees. Where a test sees a nearer one, pytest hands the
        fixture that one instead, so the test is what reaches it.
        """
        uses = self._uses(caller, module)
        found = {use.fixture.qn: name for name, use in uses.injections.items()}
        if uses.is_test:
            for name, fixture in self._nearer_dependencies(uses):
                found.setdefault(fixture.qn, name)
        return found

    def parameter_types(self, caller: Node, module: str) -> dict[str, str]:
        """The types of the values pytest passes to `caller`'s parameters."""
        uses = self._uses(caller, module)
        return {
            name: inferred
            for name, use in uses.injections.items()
            if use.by_parameter
            and (inferred := self._value_type(use.fixture, uses.view))
        }

    # --- which fixtures a function requests -------------------------------------

    def _uses(self, caller: Node, module: str) -> _Uses:
        if caller.type != cs.TS_PY_FUNCTION_DEFINITION:
            return _NOTHING
        key = (module, caller.start_byte, self._requester)
        if self._last is None or self._last[0] != key:
            self._last = (key, self._read_uses(caller, module))
        return self._last[1]

    def _read_uses(self, caller: Node, module: str) -> _Uses:
        is_fixture = self._declared(caller, module) is not None
        name = _name(caller)
        if not is_fixture and not name.startswith(cs.PYTEST_TEST_PREFIX):
            return _NOTHING
        if (owner := self._owner(caller, module)) is None:
            return _NOTHING
        if not is_fixture:
            return self._test_uses(caller, module, owner)
        if (fixture := self._scope(owner).bindings.get(name)) is None:
            return _NOTHING
        if self._requester is not None and self._requester[0] == fixture:
            view = self._requester[1]
        else:
            view = _View(self._chain(owner))
        found = {
            wanted: Injection(target, True)
            for wanted in fixture.requests
            if (target := self._lookup(wanted, view, fixture)) is not None
        }
        return _Uses(view, found, False)

    def _test_uses(self, caller: Node, module: str, owner: str) -> _Uses:
        owners = self._chain(owner)
        scopes = [self._scope(scope) for scope in owners]
        marks = self._marks(_decorators(caller), module)
        for scope in scopes:
            marks |= scope.marks
        view = _View(owners, marks.direct)
        parameters = _parameters(caller)
        wanted = {
            *parameters,
            *marks.uses,
            # A nearer fixture replaces an autouse one without repeating the
            # option: pytest still requests the name.
            *(
                name
                for scope in scopes
                for name, fixture in scope.offered().items()
                if fixture.autouse
            ),
        }
        found: dict[str, Injection] = {}
        for name in sorted(wanted - marks.direct):
            if (fixture := self._lookup(name, view)) is not None:
                found[name] = Injection(fixture, name in parameters)
            else:
                # A conftest.py added later may offer it.
                self.engine.import_processor.note_unresolved(
                    module, cs.PYTEST_WAITING_PREFIX + name
                )
        return _Uses(view, found, True)

    def _nearer_dependencies(self, uses: _Uses) -> Iterator[tuple[str, Fixture]]:
        """What the test's fixtures request and find nearer to the test than
        they would by themselves, through any number of fixtures."""
        pending = [use.fixture for use in uses.injections.values()]
        seen = set(pending)
        while pending:
            fixture = pending.pop()
            own = _View(self._chain(fixture.qn.rpartition(cs.SEPARATOR_DOT)[0]))
            for name in fixture.requests:
                target = self._lookup(name, uses.view, fixture)
                if target is None:
                    continue
                if target != self._lookup(name, own, fixture):
                    yield name, target
                if target not in seen:
                    seen.add(target)
                    pending.append(target)

    def _lookup(
        self, name: str, view: _View, requester: Fixture | None = None
    ) -> Fixture | None:
        """The nearest fixture offered as `name`; for a fixture requesting
        its own name, the next one it overrides."""
        if name in view.direct:
            return None
        found = [
            fixture
            for owner in view.owners
            if (fixture := self._scope(owner).fixture(name)) is not None
        ]
        if requester in found:
            found = [
                fixture
                for fixture in found[found.index(requester) :]
                if fixture != requester
            ]
        return found[0] if found else None

    # --- scopes ----------------------------------------------------------------

    def _owner(self, function: Node, module: str) -> str | None:
        """The class or module `function` is written in; None for one nested
        in a function or a branch, which pytest does not collect."""
        names: list[str] = []
        scope = _enclosing(function)
        while scope is not None and scope.type == cs.TS_PY_BLOCK:
            owner = scope.parent
            if owner is None or owner.type != cs.TS_PY_CLASS_DEFINITION:
                return None
            names.append(_name(owner))
            scope = _enclosing(owner)
        if scope is None or scope.type != cs.TS_PY_MODULE:
            return None
        return cs.SEPARATOR_DOT.join([module, *reversed(names)])

    def _module_of(self, qualified_name: str) -> str | None:
        """The project module `qualified_name` is, or is defined in."""
        paths = self.engine.module_qn_to_file_path
        while qualified_name and qualified_name not in paths:
            qualified_name = qualified_name.rpartition(cs.SEPARATOR_DOT)[0]
        return qualified_name or None

    def _chain(self, owner: str) -> tuple[str, ...]:
        """The scopes a function in `owner` sees fixtures of, nearest first:
        its class and that class's bases in Python's lookup order, the
        classes around it, its module, and each conftest.py above."""
        if (known := self._chains.get(owner)) is not None:
            return known
        module = self._module_of(owner)
        if module is None:
            return ()
        owners: list[str] = []
        scope = owner
        while scope != module:
            owners.extend(self.engine._get_mro(scope))
            scope = scope.rpartition(cs.SEPARATOR_DOT)[0]
        chain = tuple(dict.fromkeys([*owners, module, *self._conftests_above(module)]))
        self._chains[owner] = chain
        return chain

    def _conftests_above(self, module: str) -> list[str]:
        paths = self.engine.module_qn_to_file_path
        if self._conftests is None:
            self._conftests = {
                file.parent: qn
                for qn, file in paths.items()
                if file.name == cs.PYTEST_CONFTEST
            }
        return [
            qn
            for folder in paths[module].parents
            if (qn := self._conftests.get(folder)) is not None and qn != module
        ]

    def _scope(self, owner: str) -> _Scope:
        if (known := self._scopes.get(owner)) is not None:
            return known
        self._scopes[owner] = _EMPTY_SCOPE
        if (module := self._module_of(owner)) is None:
            return _EMPTY_SCOPE
        path = self.engine.module_qn_to_file_path[module]
        if (entry := self.engine.ast_cache.load(path)) is None:
            return _EMPTY_SCOPE
        if entry[1] != cs.SupportedLanguage.PYTHON:
            return _EMPTY_SCOPE
        if owner == module:
            scope = self._module_scope(entry[0], module, path)
        else:
            scope = self._class_scope(entry[0], module, owner)
        self._scopes[owner] = scope
        return scope

    def _module_scope(self, root: Node, module: str, path: Path) -> _Scope:
        own = self._defined(root, module, module)
        # A `pytestmark` in a conftest.py marks no test.
        marks = (
            _Marks()
            if path.name == cs.PYTEST_CONFTEST
            else self._marks(_module_marks(root), module)
        )
        # Known before the imports are followed: two modules can import from
        # each other.
        self._scopes[module] = _Scope(own, marks)
        return _Scope({**self._imported(module), **own}, marks)

    def _class_scope(self, root: Node, module: str, owner: str) -> _Scope:
        body = root
        definition = None
        for name in owner.removeprefix(module + cs.SEPARATOR_DOT).split(
            cs.SEPARATOR_DOT
        ):
            definition = next(
                (
                    node
                    for node in _definitions(body, cs.TS_PY_CLASS_DEFINITION)
                    if _name(node) == name
                ),
                None,
            )
            block = definition and definition.child_by_field_name(cs.FIELD_BODY)
            if block is None:
                return _EMPTY_SCOPE
            body = block
        marks = _module_marks(body)
        if definition is not None:
            marks = [*_decorators(definition), *marks]
        return _Scope(self._defined(body, module, owner), self._marks(marks, module))

    def _defined(self, body: Node, module: str, owner: str) -> dict[str, Fixture]:
        """The fixtures written in `body`, by their functions' names."""
        found: dict[str, Fixture] = {}
        for function in _definitions(body, cs.TS_PY_FUNCTION_DEFINITION):
            if (declared := self._declared(function, module)) is None:
                continue
            explicit, autouse = declared
            name = _name(function)
            found[name] = Fixture(
                module=module,
                qn=owner + cs.SEPARATOR_DOT + name,
                name=explicit or name,
                explicit=explicit is not None,
                autouse=autouse,
                requests=_parameters(function),
                span=(function.start_byte, function.end_byte),
            )
        return found

    def _imported(self, module: str) -> dict[str, Fixture]:
        """The fixtures `module` imports, by the name each import binds."""
        starred: dict[str, Fixture] = {}
        named: dict[str, Fixture] = {}
        for local, target in self._imports(module).items():
            if not local.startswith(cs.IMPORTED_NAME_WILDCARD):
                if (fixture := self._fixture_at(target)) is not None:
                    named[local] = fixture
            elif target in self.engine.module_qn_to_file_path:
                starred.update(
                    (binding, fixture)
                    for binding, fixture in self._scope(target).bindings.items()
                    if not binding.startswith(cs.CHAR_UNDERSCORE)
                )
        return {**starred, **named}

    def _fixture_at(self, target: str) -> Fixture | None:
        """The fixture an import's target names, through any re-export."""
        module, _, name = target.rpartition(cs.SEPARATOR_DOT)
        if module not in self.engine.module_qn_to_file_path:
            return None
        kind = self.engine.function_registry.get(target)
        # Reading the module costs a parse: only a function, or a name the
        # module passes on, can be a fixture.
        if kind is None:
            imports = self._imports(module)
            if name not in imports and not any(
                local.startswith(cs.IMPORTED_NAME_WILDCARD) for local in imports
            ):
                return None
        elif kind != NodeType.FUNCTION:
            return None
        return self._scope(module).bindings.get(name)

    # --- decorators and marks ---------------------------------------------------

    def _imports(self, module: str) -> Mapping[str, str]:
        return self.engine.import_processor.import_mapping.get(module, {})

    def _resolved(self, expression: Node, module: str) -> str:
        """The qualified name a decorator's or a mark's name stands for,
        followed through the project's own re-exports."""
        spelled = "".join((safe_decode_text(expression) or "").split())
        seen: set[tuple[str, str]] = set()
        while (module, spelled) not in seen:
            seen.add((module, spelled))
            head, dot, rest = spelled.partition(cs.SEPARATOR_DOT)
            imports = self._imports(module)
            if (target := imports.get(head)) is None:
                starred = cs.IMPORTED_NAME_WILDCARD + cs.PYTEST_MODULE in imports
                return (
                    f"{cs.PYTEST_MODULE}{cs.SEPARATOR_DOT}{spelled}"
                    if starred
                    else spelled
                )
            spelled = target + dot + rest
            if (owner := self._module_of(spelled)) is None:
                return spelled
            inside = spelled[len(owner) + 1 :]
            if owner.rpartition(cs.SEPARATOR_DOT)[2] == cs.PYTEST_MODULE:
                # pytest's own repository defines the package.
                return f"{cs.PYTEST_MODULE}{cs.SEPARATOR_DOT}{inside}"
            module, spelled = owner, inside
        return ""

    def _declared(self, function: Node, module: str) -> tuple[str | None, bool] | None:
        """A fixture's explicit name, if any, and whether it is autouse; None
        for a function no fixture decorator is on."""
        for decorator in _decorators(function):
            if self._resolved(_callee(decorator), module) in cs.PYTEST_FIXTURE_NAMES:
                keywords = _arguments(decorator)[1]
                name = keywords.get(cs.FIELD_NAME)
                autouse = keywords.get(cs.PYTEST_AUTOUSE)
                return (
                    (_string(name) or None) if name is not None else None,
                    autouse is not None and autouse.type == cs.TS_PY_TRUE,
                )
        return None

    def _marks(self, expressions: Iterable[Node], module: str) -> _Marks:
        marks = _Marks()
        for expression in expressions:
            if expression.type != cs.TS_PY_CALL:
                continue
            match self._resolved(_callee(expression), module):
                case cs.PYTEST_USEFIXTURES:
                    marks |= _Marks(uses=_strings(_arguments(expression)[0]))
                case cs.PYTEST_PARAMETRIZE:
                    marks |= _Marks(direct=_direct_names(expression))
        return marks

    # --- the value a fixture hands over -----------------------------------------

    def _value_type(self, fixture: Fixture, view: _View) -> str | None:
        """The type of the value `fixture` gives a function that looks its
        fixtures up in `view`."""
        # One without parameters gives the same value everywhere.
        seen = (*view.owners, "", *sorted(view.direct)) if fixture.requests else ()
        return self.engine._answers.type_of(
            (cs.PyTypeQuestion.FIXTURE, fixture.qn, *fixture.span, *seen),
            partial(self._read_value_type, fixture, view),
        )

    def _read_value_type(self, fixture: Fixture, view: _View) -> str | None:
        if (function := self._function(fixture)) is None:
            return None
        requester, self._requester = self._requester, (fixture, view)
        try:
            inferred = self._body_type(function, fixture)
        finally:
            self._requester = requester
        if not inferred:
            return None
        return self.engine._get_project_class_qn(inferred, fixture.module) or inferred

    def _function(self, fixture: Fixture) -> Node | None:
        """The fixture's function, from the tree the AST cache has now."""
        path = self.engine.module_qn_to_file_path[fixture.module]
        if (entry := self.engine.ast_cache.load(path)) is None:
            return None
        node = entry[0].descendant_for_byte_range(*fixture.span)
        while node is not None and node.type != cs.TS_PY_FUNCTION_DEFINITION:
            node = node.parent
        # A file rewritten since then has something else there.
        if node is None or _name(node) != fixture.qn.rpartition(cs.SEPARATOR_DOT)[2]:
            return None
        return node

    def _body_type(self, function: Node, fixture: Fixture) -> str | None:
        engine = self.engine
        if (yielded := _first_yield(function)) is None:
            return engine._analyze_method_return_statements(
                function, fixture.qn, fixture.module
            )
        # A generator fixture injects the value it yields, not the iterator
        # its annotation names.
        annotation = function.child_by_field_name(cs.FIELD_RETURN_TYPE)
        if annotation is not None:
            text = (safe_decode_text(annotation) or "").strip().strip("\"'")
            if element := engine._yield_annotation_type(text, fixture.module):
                return element
        delegates = any(child.type == cs.TS_PY_FROM for child in yielded.children)
        if delegates or not yielded.named_children:
            return None
        return engine._analyze_return_expression(
            yielded.named_children[0], fixture.qn, fixture.module
        )
