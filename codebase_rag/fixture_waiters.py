"""Which test files a changed `conftest.py` makes a sync read again.

pytest looks a requested fixture up by name in the conftest.py files above
the test. One that is added, or gains a fixture, can take that name over from
a conftest.py further out while no edge joins it to the tests yet, so the
callers of the changed file do not name them. What the graph holds does: each
CALLS edge pytest makes carries the name it was requested by, and a module
records the names it requests and finds nowhere.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from tree_sitter import Node

from . import constants as cs
from .types_defs import ResultRow

_IMPORT_STATEMENTS = frozenset(
    {cs.TS_PY_IMPORT_STATEMENT, cs.TS_PY_IMPORT_FROM_STATEMENT}
)


@dataclass(frozen=True, slots=True)
class OfferedFixtures:
    """What a Python file may offer as fixtures, read without resolving a
    name: every decorated function and import counts, and `everything` is
    set by a star import."""

    names: frozenset[str]
    autouse: bool
    everything: bool


@dataclass(frozen=True, slots=True)
class FixtureRequest:
    """One CALLS edge pytest makes: `caller` requests `name`, found in
    `target`."""

    caller: str
    caller_path: str
    name: str
    target: str
    target_path: str


def offered_fixtures(root: Node) -> OfferedFixtures:
    names: set[str] = set()
    autouse = everything = False
    for statement in root.named_children:
        if statement.type == cs.TS_PY_DECORATED_DEFINITION:
            names |= _decorated_names(statement)
            autouse = autouse or _is_autouse(statement)
        elif statement.type in _IMPORT_STATEMENTS:
            bound = _imported_names(statement)
            everything = everything or bound is None
            names |= bound or set()
    return OfferedFixtures(frozenset(names), autouse, everything)


def _text(node: Node | None) -> str:
    if node is None or node.text is None:
        return ""
    return node.text.decode(cs.ENCODING_UTF8, errors="replace")


def _decorator_keywords(decorated: Node) -> Iterable[tuple[str, Node]]:
    for decorator in decorated.named_children:
        if decorator.type != cs.TS_PY_DECORATOR or not decorator.named_children:
            continue
        arguments = decorator.named_children[0].child_by_field_name(cs.FIELD_ARGUMENTS)
        for argument in arguments.named_children if arguments is not None else ():
            value = argument.child_by_field_name(cs.FIELD_VALUE)
            if argument.type == cs.TS_PY_KEYWORD_ARGUMENT and value is not None:
                yield _text(argument.child_by_field_name(cs.FIELD_NAME)), value


def _decorated_names(decorated: Node) -> set[str]:
    definition = decorated.child_by_field_name(cs.FIELD_DEFINITION)
    if definition is None or definition.type != cs.TS_PY_FUNCTION_DEFINITION:
        return set()
    names = {_text(definition.child_by_field_name(cs.FIELD_NAME))}
    names.update(
        _text(value).strip("\"'")
        for keyword, value in _decorator_keywords(decorated)
        if keyword == cs.FIELD_NAME and value.type == cs.TS_PY_STRING
    )
    return names


def _is_autouse(decorated: Node) -> bool:
    return any(
        keyword == cs.PYTEST_AUTOUSE and value.type == cs.TS_PY_TRUE
        for keyword, value in _decorator_keywords(decorated)
    )


def _imported_names(statement: Node) -> set[str] | None:
    """The names an import binds; None for a star import."""
    if any(child.type == cs.TS_WILDCARD_IMPORT for child in statement.children):
        return None
    names: set[str] = set()
    for imported in statement.children_by_field_name(cs.FIELD_NAME):
        alias = imported.child_by_field_name(cs.FIELD_ALIAS)
        names.add(_text(alias if alias is not None else imported))
    return names


def conftest_modules(module_paths: Mapping[str, Path]) -> dict[Path, str]:
    """The module of each folder's conftest.py."""
    return {
        path.parent: module
        for module, path in module_paths.items()
        if path.name == cs.PYTEST_CONFTEST
    }


def conftests_above(path: Path | None, conftests: Mapping[Path, str]) -> list[str]:
    """The conftest.py modules a Python file at `path` takes fixtures from."""
    if not conftests or path is None or path.suffix != cs.EXT_PY:
        return []
    return [conftests[folder] for folder in path.parents if folder in conftests]


def folder_prefix(path: str) -> str:
    """The prefix of every path a conftest.py at `path` serves."""
    folder = PurePosixPath(path).parent.as_posix()
    return "" if folder == "." else f"{folder}{cs.SEPARATOR_SLASH}"


def conftests_serving(
    changed: Iterable[str], importers: Iterable[ResultRow]
) -> list[tuple[str, str]]:
    """(changed file, conftest.py that offers its fixtures) pairs: a changed
    conftest.py itself, and each one that imports from a changed module."""
    pairs = {
        (path, path)
        for path in changed
        if PurePosixPath(path).name == cs.PYTEST_CONFTEST
    }
    for row in importers:
        conftest, target = row.get(cs.KEY_CALLER_PATH), row.get(cs.KEY_TARGET_PATH)
        if (
            isinstance(conftest, str)
            and isinstance(target, str)
            and PurePosixPath(conftest).name == cs.PYTEST_CONFTEST
        ):
            pairs.add((target, conftest))
    return sorted(pairs)


def tests_under(
    folder: str, offered: OfferedFixtures, functions: Iterable[ResultRow]
) -> set[str]:
    """The test files under `folder`, where `offered` may hold a fixture they
    run without naming it."""
    tests: set[str] = set()
    autouse = offered.autouse or offered.everything
    for row in functions:
        path, name = row.get(cs.KEY_PATH), row.get(cs.KEY_NAME)
        if not isinstance(path, str) or not isinstance(name, str):
            continue
        if path.startswith(folder) and name.startswith(cs.PYTEST_TEST_PREFIX):
            tests.add(path)
        decorators = row.get(cs.KEY_DECORATORS)
        # An imported fixture is autouse where it is defined.
        if name in offered.names and isinstance(decorators, list):
            autouse = autouse or any(cs.PYTEST_AUTOUSE in str(d) for d in decorators)
    return tests if autouse else set()


def rebound_requests(
    changed: str,
    folder: str,
    offered: OfferedFixtures,
    requests: Iterable[FixtureRequest],
) -> set[str]:
    """The files under `folder` that request a fixture `offered` may now be
    the nearest of, themselves or through the fixtures they request."""
    own: dict[str, set[str]] = {}
    calls: dict[str, set[str]] = {}
    under: dict[str, str] = {}
    for request in requests:
        calls.setdefault(request.caller, set()).add(request.target)
        # One already found under the folder is as near as the changed file.
        if (
            request.caller_path != changed
            and not request.target_path.startswith(folder)
            and (offered.everything or request.name in offered.names)
        ):
            own.setdefault(request.caller, set()).add(request.name)
        if request.caller_path.startswith(folder):
            under[request.caller] = request.caller_path
    reaching = _reaching(set(own), calls)
    return {path for caller, path in under.items() if caller in reaching}


def _reaching(targets: set[str], calls: Mapping[str, set[str]]) -> set[str]:
    """`targets` and everything that requests one of them, at any distance."""
    requesters: dict[str, set[str]] = {}
    for caller, fixtures in calls.items():
        for fixture in fixtures:
            requesters.setdefault(fixture, set()).add(caller)
    reached = set(targets)
    pending = list(targets)
    while pending:
        for caller in requesters.get(pending.pop(), ()):
            if caller not in reached:
                reached.add(caller)
                pending.append(caller)
    return reached


def fixture_requests(rows: Iterable[ResultRow]) -> list[FixtureRequest]:
    """`CYPHER_FIXTURE_REQUESTS`'s rows, without those that miss a column."""
    found: list[FixtureRequest] = []
    for row in rows:
        values = [
            row.get(key)
            for key in (
                cs.KEY_CALLER_QN,
                cs.KEY_CALLER_PATH,
                cs.KEY_REQUESTED_AS,
                cs.KEY_TARGET_QN,
                cs.KEY_TARGET_PATH,
            )
        ]
        texts = [value for value in values if isinstance(value, str)]
        if len(texts) == len(values):
            found.append(FixtureRequest(*texts))
    return found
