"""File-based HTTP routes. Read exported names from the AST, never run a config."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from .. import constants as cs
from ..constants import file_routes as fr
from ..constants.file_routes import Framework
from ..utils.json_io import loads_json
from ..utils.path_utils import is_regular_file, is_symlink_entry
from .endpoint_prefixes import UNKNOWN_LEAD, _decode
from .endpoint_routes import (
    _HTTP_METHODS,
    _JS_PATH_LITERALS,
    METHOD_ANY,
    RouteRegistration,
    _js_handler,
    _literal_path,
    _object_entries,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from pathlib import Path

    from tree_sitter import Node, Parser


def _read(path: Path) -> str | None:
    if is_symlink_entry(path) or not is_regular_file(path):
        return None
    try:
        if path.stat().st_size <= fr.CONFIG_LIMIT:
            return path.read_text(encoding=cs.ENCODING_UTF8)
    except (OSError, ValueError):
        return None
    return None


def _dependencies(directory: Path) -> set[str]:
    try:
        manifest = loads_json(_read(directory / cs.DEP_FILE_PACKAGE_JSON) or "{}")
    except ValueError:
        return set()
    names: set[str] = set()
    if isinstance(manifest, dict):
        for key in cs.PACKAGE_JSON_DEP_KEYS:
            deps = manifest.get(key)
            if isinstance(deps, dict):
                names.update(deps)
    return names


def _unwrap(node: Node | None) -> Node | None:
    while node and node.type in (
        cs.TS_AS_EXPRESSION,
        cs.TS_SATISFIES_EXPRESSION,
        cs.TS_PARENTHESIZED_EXPRESSION,
    ):
        node = node.named_child(0)
    return node


def _config_object(root: Node) -> Node | None:
    bindings: dict[str, Node] = {}
    exported = None
    for statement in root.named_children:
        if statement.type == cs.TS_EXPORT_STATEMENT:
            exported = statement.child_by_field_name(cs.FIELD_VALUE) or exported
        elif statement.type == cs.TS_EXPRESSION_STATEMENT:
            assignment = statement.named_child(0)
            if _is_module_export(assignment):
                exported = assignment.child_by_field_name(cs.TS_FIELD_RIGHT)
        elif statement.type == cs.TS_LEXICAL_DECLARATION:
            bindings.update(_initialised(statement))
    node = _unwrap(exported)
    if node and node.type == cs.TS_PY_IDENTIFIER:
        node = _unwrap(bindings.get(_decode(node) or ""))
    return node if node and node.type == cs.TS_OBJECT else None


def _is_module_export(node: Node) -> bool:
    if node.type != cs.TS_ASSIGNMENT_EXPRESSION:
        return False
    return _decode(node.child_by_field_name(cs.TS_FIELD_LEFT)) == fr.MODULE_EXPORTS


def _initialised(declaration: Node) -> Iterator[tuple[str, Node]]:
    for variable in declaration.named_children:
        name = _decode(variable.child_by_field_name(cs.TS_FIELD_NAME))
        value = variable.child_by_field_name(cs.FIELD_VALUE)
        if name and value:
            yield name, value


def _base_path(config: Path, parser: Parser | None) -> str:
    source = _read(config)
    if parser is None or not source or fr.BASE_PATH not in source:
        return ""
    obj = _config_object(parser.parse(source.encode(cs.ENCODING_UTF8)).root_node)
    if obj is None or (value := _object_entries(obj).get(fr.BASE_PATH)) is None:
        return ""
    if (
        value.type in (cs.TS_STRING, cs.TS_TEMPLATE_STRING)
        and not value.named_child_count
    ):
        return ""
    return (_literal_path(value, _JS_PATH_LITERALS) or UNKNOWN_LEAD).rstrip("/")


@dataclass(frozen=True)
class _Route:
    path: str
    methods: Mapping[str, tuple[str, ...]]
    alternatives: tuple[str, ...] = ()


_VERBS = {verb: (verb,) for verb in _HTTP_METHODS}
_DEFAULT = {fr.DEFAULT: (METHOD_ANY,)}


def _segment(part: str) -> str:
    if match := fr.OPTIONAL_CATCH_ALL.fullmatch(part):
        return "{..." + match[1] + "?}"
    if match := fr.CATCH_ALL.fullmatch(part):
        return "{..." + match[1] + "}"
    return fr.PARAMETER.sub(r"{\1}", part)


def _path(parts: tuple[str, ...]) -> str:
    return "/" + "/".join(
        _segment(part) for part in parts if not fr.GROUP.fullmatch(part)
    )


def is_route_config(path: Path) -> bool:
    return path.name == cs.DEP_FILE_PACKAGE_JSON or path.name in fr.ROUTE_CONFIGS


def _svelte_route(parts: tuple[str, ...]) -> _Route | None:
    # Emit both paths for an optional directory. Keep nested optionals
    # from multiplying endpoint registrations without bound.
    paths = [""]
    for part in parts:
        if fr.GROUP.fullmatch(part):
            continue
        if optional := fr.OPTIONAL_PARAMETER.fullmatch(part):
            if len(paths) * 2 > fr.MAX_ROUTE_VARIANTS:
                return None
            paths += [path + "/{" + optional[1] + "}" for path in paths]
        else:
            paths = [path + "/" + _segment(part) for path in paths]
    return _Route(paths[0] or "/", _VERBS, tuple(paths[1:]))


def _remix(parts: tuple[str, ...]) -> _Route | None:
    if len(parts) != 1 and not (len(parts) == 2 and parts[1] == fr.ROUTE):
        return None
    segments = []
    for part in parts[0].split("."):
        if part.startswith("_"):
            continue
        part = part.removesuffix("_")
        if part == "$":
            part = "{...splat}"
        elif part.startswith("$"):
            part = "{" + part[1:] + "}"
        segments.append(part)
    return _Route(_path(tuple(segments)), fr.REMIX_METHODS)


def _index(parts: tuple[str, ...]) -> tuple[str, ...]:
    return parts[:-1] if parts and parts[-1] == fr.INDEX else parts


def _nitro(parts: tuple[str, ...]) -> _Route:
    base, dot, suffix = parts[-1].rpartition(".")
    if dot and suffix.upper() in _VERBS:
        return _Route(
            _path(_index((*parts[:-1], base))), {fr.DEFAULT: (suffix.upper(),)}
        )
    return _Route(_path(_index(parts)), _DEFAULT)


def _next_app(prefix: str, tail: tuple[str, ...]) -> _Route | None:
    folders = tail[1:-1]
    if any(part.startswith(("_", "@")) for part in folders):
        return None
    return _Route(prefix + _path(folders), _VERBS)


class _Convention(NamedTuple):
    framework: Framework
    holds: Callable[[tuple[str, ...]], bool]
    """Whether a path, from its routes folder on, follows this convention."""
    route: Callable[[str, tuple[str, ...]], _Route | None]


# In the order they are tried: Next's `app` folder also holds Remix's.
_CONVENTIONS = (
    _Convention(
        Framework.NEXT,
        lambda tail: tail[0] == fr.APP and tail[-1] == fr.ROUTE,
        _next_app,
    ),
    _Convention(
        Framework.NEXT,
        lambda tail: tail[:2] == (fr.PAGES, fr.API) and len(tail) > 2,
        lambda prefix, tail: _Route(prefix + _path(_index(tail[1:])), _DEFAULT),
    ),
    _Convention(
        Framework.SVELTE,
        lambda tail: tail[:2] == fr.SVELTE_ROUTES and tail[-1] == fr.SVELTE_SERVER,
        lambda _prefix, tail: _svelte_route(tail[2:-1]),
    ),
    _Convention(
        Framework.NUXT,
        lambda tail: tail[:2] == fr.NUXT_ROUTES and len(tail) > 2,
        lambda _prefix, tail: _nitro(tail[1:]),
    ),
    _Convention(
        Framework.REMIX,
        lambda tail: tail[:2] == fr.REMIX_ROUTES,
        lambda _prefix, tail: _remix(tail[2:]),
    ),
    _Convention(
        Framework.ASTRO,
        lambda tail: tail[:2] == fr.ASTRO_ROUTES,
        lambda _prefix, tail: _Route(_path(_index(tail[2:])), _VERBS),
    ),
)


class FileRoutes:
    """Cache framework checks per project root for a single emission pass."""

    def __init__(
        self, repo: Path, parsers: Mapping[cs.SupportedLanguage, Parser]
    ) -> None:
        self._repo = repo
        self._parsers = parsers
        self._prefixes: dict[tuple[Path, Framework], str | None] = {}

    def _prefix(self, directory: Path, framework: Framework) -> str | None:
        key = (directory, framework)
        if key not in self._prefixes:
            self._prefixes[key] = self._detect(directory, framework)
        return self._prefixes[key]

    def _detect(self, directory: Path, framework: Framework) -> str | None:
        for suffix in fr.CONFIG_SUFFIXES:
            config = directory / (framework + suffix)
            if not is_regular_file(config) or is_symlink_entry(config):
                continue
            if framework != Framework.NEXT:
                return ""
            language = (
                cs.SupportedLanguage.TS
                if config.suffix in cs.TS_EXTENSIONS
                else cs.SupportedLanguage.JS
            )
            return _base_path(config, self._parsers.get(language))
        return "" if _dependencies(directory) & fr.DEPENDENCIES[framework] else None

    def _route(self, path: Path) -> _Route | None:
        if not path.is_relative_to(self._repo) or path.stem.endswith(".d"):
            return None
        parts = path.relative_to(self._repo).with_suffix("").parts
        for i in reversed(range(len(parts) - 1)):
            if parts[i] not in (fr.APP, fr.SRC, fr.PAGES, fr.NUXT_ROUTES[0]):
                continue
            root, tail = self._repo.joinpath(*parts[:i]), parts[i:]
            for convention in _CONVENTIONS:
                if convention.holds(tail):
                    prefix = self._mounted(root, convention.framework)
                    if prefix is not None:
                        return convention.route(prefix, tail)
        return None

    def _mounted(self, root: Path, framework: Framework) -> str | None:
        if framework == Framework.NEXT and root.name == fr.SRC and root != self._repo:
            root = root.parent
        return self._prefix(root, framework)

    def registrations(self, path: Path, root: Node) -> list[RouteRegistration]:
        if path.suffix not in cs.JS_TS_ALL_EXTENSIONS or not (
            route := self._route(path)
        ):
            return []
        return [
            RouteRegistration(method, template, name, "", start)
            for export, name, start in _exports(root)
            for method in route.methods.get(export, ())
            for template in (route.path, *route.alternatives)
        ]


type _Export = tuple[str, str | None, tuple[int, int] | None]


def _declared(declaration: Node, default: bool) -> Iterator[_Export]:
    if declaration.type == cs.TS_FUNCTION_DECLARATION:
        if name := _decode(declaration.child_by_field_name(cs.TS_FIELD_NAME)):
            yield fr.DEFAULT if default else name, name, None
    for variable in declaration.named_children:
        if variable.type == cs.TS_VARIABLE_DECLARATOR:
            yield from _exported_variable(variable)


def _exported_variable(variable: Node) -> Iterator[_Export]:
    binding = variable.child_by_field_name(cs.TS_FIELD_NAME)
    value = _unwrap(variable.child_by_field_name(cs.FIELD_VALUE))
    if not binding or not value or value.type in cs.JS_INERT_VALUE_TYPES:
        return
    if binding.type == cs.TS_OBJECT_PATTERN:
        for item in binding.named_children:
            target = item.child_by_field_name(cs.FIELD_VALUE) or item
            if name := _decode(target):
                yield name, None, None
    elif name := _decode(binding):
        handler, start = _js_handler(value)
        yield name, name if start else handler, start


def _exports(root: Node) -> Iterator[_Export]:
    for statement in root.named_children:
        if statement.type == cs.TS_EXPORT_STATEMENT:
            yield from _exported(statement)


def _exported(statement: Node) -> Iterator[_Export]:
    tokens = {child.type for child in statement.children}
    if fr.TYPE_ONLY in tokens:
        return
    if declaration := statement.child_by_field_name(cs.FIELD_DECLARATION):
        yield from _declared(declaration, fr.DEFAULT in tokens)
    elif value := statement.child_by_field_name(cs.FIELD_VALUE):
        target = _unwrap(value)
        if target and target.type not in cs.JS_INERT_VALUE_TYPES:
            yield fr.DEFAULT, *_js_handler(target)
    else:
        external = statement.child_by_field_name(cs.FIELD_SOURCE) is not None
        for clause in statement.named_children:
            if clause.type == cs.TS_EXPORT_CLAUSE:
                yield from _listed(clause, external)


def _listed(clause: Node, external: bool) -> Iterator[_Export]:
    for spec in clause.named_children:
        if any(child.type == fr.TYPE_ONLY for child in spec.children):
            continue
        name = _decode(spec.child_by_field_name(cs.TS_FIELD_NAME))
        alias = _decode(spec.child_by_field_name(cs.FIELD_ALIAS))
        if name:
            yield alias or name, None if external else name, None
