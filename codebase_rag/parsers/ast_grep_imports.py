"""Resolve structural imports against the modules in this index, in either file order."""

from __future__ import annotations

import posixpath
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from loguru import logger

from .. import constants as cs
from .. import logs as ls
from ..services import QueryProtocol
from ..utils.path_utils import is_regular_file
from . import ast_grep_perl
from .flat_module import flat_module_qn
from .legacy.model import NAMES as LEGACY_READERS

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from ast_grep_py import SgNode

    from ..services import IngestorProtocol
    from ..types_defs import PropertyDict

RUBY = "ruby"
BASH = "bash"
NIX = "nix"
SOLIDITY = "solidity"
ELIXIR = "elixir"
HASKELL = "haskell"
KOTLIN = "kotlin"
SWIFT = "swift"
NAMED_LANGUAGES = frozenset({ELIXIR, HASKELL, KOTLIN})
_RUBY_LIB = "lib"
_RUBY_TEST_ROOTS = frozenset({"spec", "test"})
_EXPAND_PATH = re.compile(r"""File\.expand_path\(\s*(['"])([^'"]+)\1,\s*__dir__\s*\)""")
_HIDING = "hiding"
_IMPORT_LIST = "import_list"
_IMPORT_NAME = "import_name"
_RUBY_EXT = ".rb"
_RELATIVE = "require_relative"
_SWIFT_SOURCES = "Sources"
_NIX_DEFAULT = "default.nix"
_PACKAGE = "package_header"
_IMPORT_ALIAS = "import_alias"
_WILDCARD = "wildcard_import"
_TYPE_ALIAS = "type_alias"
_PROPERTY = "property_declaration"
_HEADER = "header"
_ALIAS = "alias"
_AS = "as"
_METHOD = "method"
_SIMPLE_IDENTIFIER = "simple_identifier"
_CURRENT = "./"
_PARENT = "../"

CYPHER_STRUCTURAL_IMPORTS = (
    "MATCH (m:Module)-[:IMPORTS]->(t) "
    "WHERE m.qualified_name STARTS WITH $project_prefix "
    "AND any(ext IN $extensions WHERE m.path ENDS WITH ext) "
    "RETURN DISTINCT m.path AS caller_path, t.qualified_name AS to_qn"
)


def previous_targets(
    graph: IngestorProtocol, project: str, extensions: list[str], changed: set[str]
) -> dict[str, set[str]]:
    previous: dict[str, set[str]] = {}
    if isinstance(graph, QueryProtocol):
        try:
            rows = graph.fetch_all(
                CYPHER_STRUCTURAL_IMPORTS,
                {
                    cs.KEY_PROJECT_PREFIX: project + cs.SEPARATOR_DOT,
                    "extensions": extensions,
                },
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="structural importers")
            rows = []
        for row in rows:
            caller = row.get(cs.KEY_CALLER_PATH)
            target = row.get(cs.KEY_TO_QN)
            if (
                isinstance(caller, str)
                and isinstance(target, str)
                and caller not in changed
            ):
                previous.setdefault(caller, set()).add(target)

    return previous


def outside(path: Path, repo: Path) -> bool:
    return not is_regular_file(path) or not path.resolve().is_relative_to(
        repo.resolve()
    )


def read_unchanged(path: Path, repo: Path) -> str | None:
    if outside(path, repo):
        return None
    return path.read_text(encoding=cs.ENCODING_UTF8)


class Import(NamedTuple):
    target: str
    symbol: str | None = None
    alias: str | None = None
    relative: bool = False
    site: tuple[int, int, int, int] | None = None
    load_path: str | None = None


@dataclass(frozen=True, slots=True)
class Source:
    language: str
    imports: tuple[Import, ...] = ()
    exports: tuple[str, ...] = ()
    overloads: frozenset[str] = frozenset()


def _child(node: SgNode, kind: str) -> SgNode | None:
    return next((n for n in node.children() if n.is_named() and n.kind() == kind), None)


def _kotlin_exported_name(node: SgNode) -> SgNode | None:
    if node.kind() == _PROPERTY:
        # File-level vals, including constants, are importable in Kotlin.
        var = _child(node, cs.TS_VARIABLE_DECLARATION)
        return _child(var, _SIMPLE_IDENTIFIER) if var else None
    if node.kind() == _TYPE_ALIAS:
        return _child(node, cs.TS_TYPE_IDENTIFIER)
    if name := node.field(cs.FIELD_NAME):
        return name
    if node.kind() in ("class_declaration", "object_declaration", "object_literal"):
        return _child(node, cs.TS_TYPE_IDENTIFIER)
    if node.kind() == cs.TS_FUNCTION_DECLARATION:
        return _child(node, _SIMPLE_IDENTIFIER)
    return None


def _kotlin_exports(root: SgNode) -> Iterator[tuple[str, bool]]:
    header = _child(root, _PACKAGE)
    identifier = _child(header, cs.TS_IDENTIFIER) if header else None
    package = identifier.text() if identifier else ""
    if package:
        yield package + ".*", False
    for node in root.children():
        if name := _kotlin_exported_name(node):
            yield (
                (f"{package}.{name.text()}" if package else name.text()),
                node.kind() == cs.TS_FUNCTION_DECLARATION,
            )


def source(root: SgNode, language: str, refs: Iterable[Import]) -> Source:
    if language == KOTLIN:
        symbols = list(_kotlin_exports(root))
        return Source(
            language,
            tuple(refs),
            tuple(name for name, _ in symbols),
            frozenset(name for name, overload in symbols if overload),
        )
    return Source(language, tuple(refs), _declared_modules(root, language))


def _elixir_module(call: SgNode) -> str | None:
    """The full name of the module or protocol a call defines."""
    target = call.field("target")
    if not target or target.text() not in ("defmodule", "defprotocol"):
        return None
    if not (name := _first_alias(call)):
        return None
    path = [name]
    for ancestor in call.ancestors():
        outer = ancestor.field("target")
        if outer and outer.text() == "defmodule" and (parent := _first_alias(ancestor)):
            path.append(parent)
    return ".".join(reversed(path))


def _first_alias(call: SgNode) -> str | None:
    args = _child(call, cs.TS_ARGUMENTS)
    alias = _child(args, _ALIAS) if args else None
    return alias.text() if alias else None


def _declared_modules(root: SgNode, language: str) -> tuple[str, ...]:
    names: list[str | None] = []
    if language == HASKELL:
        header = _child(root, _HEADER)
        if header and (module := _child(header, "module")):
            names.append(module.text())
    elif language == ELIXIR:
        names.extend(map(_elixir_module, root.find_all(kind=cs.TS_PY_CALL)))
    return tuple(name for name in names if name)


def _solidity_imports(node: SgNode, target: str) -> Iterator[Import]:
    children = [c for c in node.children() if c.kind() != cs.TS_COMMENT]
    if not any(c.kind() == "{" for c in children):
        alias = node.field(cs.FIELD_ALIAS)
        yield Import(target, alias=alias.text() if alias else None)
        return
    for i, child in enumerate(children):
        if child.kind() != cs.TS_IDENTIFIER or children[i - 1].kind() == _AS:
            continue
        alias = (
            children[i + 2].text()
            if i + 2 < len(children) and children[i + 1].kind() == _AS
            else None
        )
        yield Import(target, child.text(), alias)


def _ruby_import(node: SgNode, target: str) -> Import:
    if expanded := _EXPAND_PATH.fullmatch(target):
        return Import(expanded[2], relative=True)
    method = node.field(_METHOD)
    return Import(target, relative=bool(method and method.text() == _RELATIVE))


def _kotlin_import(node: SgNode, target: str) -> Import:
    if _child(node, _WILDCARD):
        target += ".*"
    rename = _child(node, _IMPORT_ALIAS)
    alias = rename.text().split()[-1] if rename else None
    return Import(target, target.rsplit(".", 1)[-1], alias)


def _elixir_group(args: SgNode) -> tuple[str, SgNode] | None:
    """The base and the members of `alias Base.{One, Two}`."""
    dot = _child(args, "dot")
    base = _child(dot, _ALIAS) if dot else None
    members = _child(dot, "tuple") if dot else None
    return (base.text(), members) if base and members else None


def _elixir_renamed(args: SgNode) -> str | None:
    renamed = None
    for pair in args.find_all(kind=cs.TS_PAIR):
        key = pair.field(cs.FIELD_KEY)
        value = pair.field(cs.FIELD_VALUE)
        if key and key.text().strip() == "as:" and value:
            renamed = value.text()
    return renamed


def _elixir_imports(node: SgNode, target: str) -> Iterator[Import]:
    args = _child(node, cs.TS_ARGUMENTS)
    if args and (group := _elixir_group(args)):
        base, members = group
        for member in members.children():
            if member.kind() == _ALIAS:
                yield Import(f"{base}.{member.text()}", member.text())
        return
    target = _first_alias(node) or target
    renamed = _elixir_renamed(args) if args else None
    yield Import(target, target.rsplit(".", 1)[-1], renamed)


def _haskell_imports(node: SgNode, target: str) -> Iterator[Import]:
    # `hiding (x)` lists what is left out. `import Orphans ()`
    # names nothing, but still brings in the module's instances.
    listing = _child(node, _IMPORT_LIST)
    hiding = any(child.kind() == _HIDING for child in node.children())
    named = (
        [n for n in listing.children() if n.kind() == _IMPORT_NAME]
        if listing and not hiding
        else []
    )
    if not named:
        yield Import(target)
    for item in named:
        yield Import(
            target, next((n.text() for n in item.children() if n.is_named()), None)
        )


def imports(language: str, node: SgNode, target: str) -> Iterator[Import]:
    match language:
        case ast_grep_perl.LANGUAGE:
            if path := ast_grep_perl.load_path(node, target):
                yield Import(target, load_path=path)
        case "ruby":
            yield _ruby_import(node, target)
        case "solidity":
            yield from _solidity_imports(node, target)
        case "kotlin":
            yield _kotlin_import(node, target)
        case "elixir":
            yield from _elixir_imports(node, target)
        case "haskell":
            yield from _haskell_imports(node, target)
        case "swift":
            module, _, symbol = target.partition(".")
            yield Import(module, symbol or None)
        case _:
            yield Import(target)


def _path_target(source: str, target: str) -> str:
    # Work only on relative keys. No import can cause a filesystem read.
    return posixpath.normpath(posixpath.join(posixpath.dirname(source), target))


def _path_names(key: str, file: Source) -> Iterable[str]:
    """The names a file can be imported by because of where it lies."""
    if file.language == ast_grep_perl.LANGUAGE:
        return ast_grep_perl.providers(key)
    parts = key.split("/")
    if file.language == RUBY:
        return [
            "/".join(parts[i + 1 :])
            for i, part in enumerate(parts)
            if part == _RUBY_LIB
        ]
    if file.language == SWIFT and _SWIFT_SOURCES in parts:
        # `Sources/<module>/<file>.swift`
        return parts[parts.index(_SWIFT_SOURCES) + 1 : -1][:1]
    if file.language == HASKELL and not file.exports:
        names = Path(key).with_suffix("").parts
        return [".".join(names[names.index("src") + 1 if "src" in names else 0 :])]
    return ()


def _emit_external(
    ingestor: IngestorProtocol, importer: tuple[str, str, str], target: str
) -> None:
    ingestor.ensure_node_batch(
        cs.NodeLabel.EXTERNAL_MODULE,
        {
            cs.KEY_NAME: target,
            cs.KEY_QUALIFIED_NAME: target,
            cs.KEY_PATH: target,
        },
    )
    ingestor.ensure_relationship_batch(
        importer,
        cs.RelationshipType.IMPORTS,
        (cs.NodeLabel.EXTERNAL_MODULE, cs.KEY_QUALIFIED_NAME, target),
    )


def _import_properties(ref: Import) -> PropertyDict:
    props: PropertyDict = {}
    if ref.site:
        (
            props[cs.KEY_LINE],
            props[cs.KEY_COL],
            props[cs.KEY_END_LINE],
            props[cs.KEY_END_COL],
        ) = ref.site
    if ref.symbol:
        props[cs.KEY_IMPORTED_NAME] = ref.symbol
    if ref.alias or (ref.symbol and ref.symbol != cs.IMPORTED_NAME_WILDCARD):
        props[cs.KEY_ALIAS] = ref.alias or ref.symbol
    return props


class Index:
    def __init__(self, project: str, sources: Mapping[str, Source]) -> None:
        self.project = project
        self.sources = sources
        self.providers: dict[tuple[str, str], set[str]] = defaultdict(set)
        for key, file in sources.items():
            for name in file.exports:
                self.providers[(file.language, name)].add(key)
            for name in _path_names(key, file):
                self.providers[(file.language, name)].add(key)

    def _resolve(self, key: str, ref: Import) -> set[str]:
        lang = self.sources[key].language
        target = ref.load_path or ref.target
        if lang in LEGACY_READERS and ref.relative:
            local = _path_target(key.casefold(), target)
            if candidates := self.providers.get((lang, local)):
                return candidates
        if lang == RUBY and not target.endswith(_RUBY_EXT):
            target += _RUBY_EXT
        if lang == RUBY and not ref.relative:
            return self._required_ruby(key, target)
        if lang in (BASH, SOLIDITY, NIX, RUBY):
            return self._written_path(key, lang, target)
        if lang == KOTLIN:
            # An import of an enum member or companion declaration names
            # its declaring type first.
            while target and (lang, target) not in self.providers:
                target = target.rpartition(".")[0]
        return self.providers.get((lang, target), set())

    def _required_ruby(self, key: str, target: str) -> set[str]:
        # A test runner adds its own spec/test directory to the
        # load path. Do not bind helpers in a sibling package.
        for directory in Path(key).parents:
            if directory.name in _RUBY_TEST_ROOTS:
                local = (directory / target).as_posix()
                if local in self.sources:
                    return {local}
        return self.providers.get((RUBY, target), set())

    def _written_path(self, key: str, lang: str, target: str) -> set[str]:
        if lang in (SOLIDITY, NIX) and not target.startswith((_CURRENT, _PARENT)):
            return set()
        path = _path_target(key, target)
        if lang == NIX and path not in self.sources:
            path = posixpath.join(path, _NIX_DEFAULT)
        source = self.sources.get(path)
        return {path} if source and source.language == lang else set()

    def targets(self, key: str, ref: Import) -> list[str]:
        candidates = self._resolve(key, ref)
        if (
            len(candidates) > 1
            and self.sources[key].language != SWIFT
            and ref.symbol != cs.IMPORTED_NAME_WILDCARD
            and not all(
                ref.target in self.sources[path].overloads for path in candidates
            )
        ):
            return []
        return [
            flat_module_qn(self.project, Path(path), distinguish_suffix=True)
            for path in sorted(candidates)
        ]

    def moved(self, old: Mapping[str, set[str]]) -> set[str]:
        changed = set()
        for key, previous in old.items():
            if key not in self.sources:
                continue
            current = {
                qn
                for ref in self.sources[key].imports
                for qn in (self.targets(key, ref) or [ref.target])
            }
            current.discard(
                flat_module_qn(self.project, Path(key), distinguish_suffix=True)
            )
            if current != previous:
                changed.add(key)
        return changed

    def emit(self, ingestor: IngestorProtocol, pending: Iterable[str]) -> None:
        for key in pending:
            source = flat_module_qn(self.project, Path(key), distinguish_suffix=True)
            importer = (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, source)
            for ref in self.sources[key].imports:
                targets = self.targets(key, ref)
                if not targets:
                    _emit_external(ingestor, importer, ref.target)
                    continue
                props = _import_properties(ref)
                for qn in targets:
                    if qn != source:
                        ingestor.ensure_relationship_batch(
                            importer,
                            cs.RelationshipType.IMPORTS,
                            (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, qn),
                            properties=props or None,
                        )
