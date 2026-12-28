"""Resolve pytest injection statically, without importing the suite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text

if TYPE_CHECKING:
    from pathlib import Path

    from .type_inference import PythonTypeInferenceEngine


@dataclass(frozen=True, slots=True)
class Fixture:
    module: str
    qn: str
    node: Node
    autouse: bool


@dataclass(frozen=True, slots=True)
class Injection:
    fixture: Fixture
    parameter: Node | None


def _name(node: Node) -> str:
    name = node.child_by_field_name(cs.FIELD_NAME)
    return (safe_decode_text(name) or "") if name is not None else ""


def _options(node: Node) -> tuple[str, bool] | None:
    parent = node.parent
    if parent is None or parent.type != cs.TS_PY_DECORATED_DEFINITION:
        return None
    for decorator in parent.named_children:
        if decorator.type != cs.TS_PY_DECORATOR or not decorator.named_children:
            continue
        expr = decorator.named_children[0]
        head = expr.child_by_field_name(cs.TS_FIELD_FUNCTION) or expr
        if safe_decode_text(head) not in cs.PYTEST_FIXTURE_NAMES:
            continue
        alias = _name(node)
        auto = False
        if args := expr.child_by_field_name(cs.FIELD_ARGUMENTS):
            for arg in args.named_children:
                if arg.type != cs.TS_PY_KEYWORD_ARGUMENT:
                    continue
                if (value := arg.child_by_field_name(cs.FIELD_VALUE)) is None:
                    continue
                if _name(arg) == cs.FIELD_NAME and value.type == cs.TS_PY_STRING:
                    alias = (safe_decode_text(value) or "").strip("\"'")
                if _name(arg) == cs.PYTEST_AUTOUSE:
                    auto = value.type == cs.TS_PY_TRUE
        return alias, auto
    return None


def _scope(caller: Node) -> Node | None:
    scope = caller.parent
    if scope is not None and scope.type == cs.TS_PY_DECORATED_DEFINITION:
        scope = scope.parent
    return scope


def _parametrized(caller: Node) -> set[str]:
    parent = caller.parent
    names: set[str] = set()
    if parent is None or parent.type != cs.TS_PY_DECORATED_DEFINITION:
        return names
    for decorator in parent.named_children:
        if decorator.type != cs.TS_PY_DECORATOR or not decorator.named_children:
            continue
        expr = decorator.named_children[0]
        head = expr.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if head is None or safe_decode_text(head) != cs.PYTEST_PARAMETRIZE:
            continue
        args = expr.child_by_field_name(cs.FIELD_ARGUMENTS)
        if not args or not args.named_children:
            continue
        first = args.named_children[0]
        if first.type != cs.TS_PY_STRING:
            continue
        if any(
            _name(arg) == cs.PYTEST_INDIRECT
            and (value := arg.child_by_field_name(cs.FIELD_VALUE))
            and value.type == cs.TS_PY_TRUE
            for arg in args.named_children
        ):
            continue
        text = (safe_decode_text(first) or "").strip("\"'")
        names.update(part.strip() for part in text.split(cs.CHAR_COMMA))
    return names


def _parameters(caller: Node) -> dict[str, Node]:
    result: dict[str, Node] = {}
    if params := caller.child_by_field_name(cs.FIELD_PARAMETERS):
        for param in params.named_children:
            if param.type == cs.TS_PY_TYPED_PARAMETER and param.named_children:
                param = param.named_children[0]
            if param.type == cs.TS_PY_IDENTIFIER and (key := safe_decode_text(param)):
                result[key] = param
    result.pop(cs.PY_KEYWORD_SELF, None)
    result.pop(cs.PY_KEYWORD_CLS, None)
    return result


class PytestFixtures:
    """One cache per call pass. A fixture can request the parent fixture
    of the same name. Install a sentinel before following return values to
    break cycles in invalid suites.
    """

    def __init__(self, engine: PythonTypeInferenceEngine) -> None:
        self.engine = engine
        self._conftests: dict[Path, str] | None = None
        self._scopes: dict[str, dict[str, Fixture]] = {}
        self._uses: dict[tuple[str, Node], dict[str, Injection]] = {}
        self._types: dict[str, str | None] = {}

    def clear(self) -> None:
        self._conftests = None
        self._scopes.clear()
        self._uses.clear()
        self._types.clear()

    def _definitions(self, module: str, owner: str, body: Node) -> dict[str, Fixture]:
        if owner not in self._scopes:
            found: dict[str, Fixture] = {}
            for child in body.named_children:
                if child.type != cs.TS_PY_DECORATED_DEFINITION:
                    continue
                fn = child.child_by_field_name(cs.FIELD_DEFINITION)
                if fn is None or fn.type != cs.TS_PY_FUNCTION_DEFINITION:
                    continue
                if options := _options(fn):
                    name, auto = options
                    qn = owner + cs.SEPARATOR_DOT + _name(fn)
                    found[name] = Fixture(module, qn, fn, auto)
            self._scopes[owner] = found
        return self._scopes[owner]

    def _parents(self, module: str) -> list[dict[str, Fixture]]:
        paths = self.engine.module_qn_to_file_path
        if (path := paths.get(module)) is None:
            return []
        if self._conftests is None:
            self._conftests = {
                file.parent: qn
                for qn, file in paths.items()
                if file.name == cs.PYTEST_CONFTEST
            }
        parents: list[dict[str, Fixture]] = []
        for folder in path.parents:
            if (qn := self._conftests.get(folder)) is None or qn == module:
                continue
            if qn not in self._scopes:
                if entry := self.engine.ast_cache.load(paths[qn]):
                    self._definitions(qn, qn, entry[0])
            if qn in self._scopes:
                parents.append(self._scopes[qn])
        return parents

    def injections(self, caller: Node, module: str) -> dict[str, Injection]:
        if caller.type != cs.TS_PY_FUNCTION_DEFINITION:
            return {}
        key = (module, caller)
        if key in self._uses:
            return self._uses[key]
        is_fixture = _options(caller) is not None
        name = _name(caller)
        if not is_fixture and not name.startswith(cs.PYTEST_TEST_PREFIX):
            return {}
        scope = _scope(caller)
        scopes: list[dict[str, Fixture]] = []
        owner = module
        if scope is not None and scope.type == cs.TS_PY_BLOCK:
            cls = scope.parent
            if cls is None or cls.type != cs.TS_PY_CLASS_DEFINITION:
                return {}
            owner += cs.SEPARATOR_DOT + _name(cls)
            scopes.append(self._definitions(module, owner, scope))
            scope = _scope(cls)
        if scope is None or scope.type != cs.TS_PY_MODULE:
            return {}
        scopes.append(self._definitions(module, module, scope))
        scopes.extend(self._parents(module))
        requested = _parameters(caller)
        caller_qn = owner + cs.SEPARATOR_DOT + name
        visible: dict[str, Fixture] = {}
        for definitions in scopes:
            for alias, fixture in definitions.items():
                if fixture.qn != caller_qn:
                    visible.setdefault(alias, fixture)
        direct = _parametrized(caller)
        result = {
            alias: Injection(fixture, requested.get(alias))
            for alias, fixture in visible.items()
            if alias not in direct
            and (alias in requested or (fixture.autouse and not is_fixture))
        }
        self._uses[key] = result
        return result

    def result_type(self, fixture: Fixture) -> str | None:
        if fixture.qn in self._types:
            return self._types[fixture.qn]
        self._types[fixture.qn] = None
        engine = self.engine
        inferred = engine._analyze_method_return_statements(
            fixture.node, fixture.qn, fixture.module
        )
        # Generator fixtures inject the yielded value, not the iterator.
        stack = list(fixture.node.named_children)
        while stack:
            node = stack.pop()
            if (
                node.type in cs.PY_CALLABLE_CLOSURE_TYPES
                or node.type == cs.TS_PY_CLASS_DEFINITION
            ):
                continue
            if node.type == cs.TS_PY_YIELD and node.named_children:
                inferred = (
                    engine._analyze_return_expression(
                        node.named_children[0], fixture.qn, fixture.module
                    )
                    or inferred
                )
                break
            stack.extend(node.named_children)
        if inferred:
            self._types[fixture.qn] = (
                engine._get_project_class_qn(inferred, fixture.module) or inferred
            )
        return self._types[fixture.qn]
