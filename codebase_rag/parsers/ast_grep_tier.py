# ast-grep pattern-driven language tier (issue #414). For languages with no
# tree-sitter LanguageSpec, this extracts Module/Function/Class nodes and
# DEFINES/IMPORTS edges from per-language YAML pattern configs, so adding a
# new language is a config file rather than a hand-written tree-sitter
# traversal. Legacy readers use the same placement and import stages
# and also report a subset of statically named calls.
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, cast

from loguru import logger

from .. import constants as cs
from .. import logs as ls
from ..language_spec import parser_extension
from ..utils.path_utils import cached_relative_path, cached_resolve_posix
from . import ast_grep_imports as imports
from . import ast_grep_instances as instances
from . import ast_grep_perl, ast_grep_ruby
from .ast_grep_elixir import definition_head
from .ast_grep_scope import (
    Declaration,
    DeclKind,
    PlacedDefinition,
    place_declarations,
    place_flat,
    type_path,
)
from .controller_routes import kotlin_routes
from .endpoints import _emit_endpoint
from .flat_module import emit_flat_module, flat_module_qn
from .legacy import fortran
from .legacy.index import Project as LegacyProject
from .legacy.index import read_file as read_legacy_file
from .legacy.model import FORTRAN
from .legacy.model import NAMES as LEGACY_READERS

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from ast_grep_py import SgNode

    from ..services import IngestorProtocol

_PATTERNS_DIR = Path(__file__).parent / "ast_grep_patterns"
# leading bare name of a captured signature, for `name_head` rules
_LEADING_IDENTIFIER_RE = re.compile(r"[A-Za-z_]\w*[!?]?", re.ASCII)
# Metavar conventions contributors must follow in the YAML patterns.
_NAME_METAVAR = "NAME"
_PATH_METAVAR = "PATH"
# Child node kinds that carry a declaration's name, tried in order when a
# kind rule's node exposes no `name` field. Grammars differ on which one
# they use (kotlin: simple_identifier, haskell/solidity: identifier or a
# *_id node), so the fallback list spans them rather than per-language.
_NAME_CHILD_KINDS = (
    "name",
    "identifier",
    "simple_identifier",
    "type_identifier",
    "constructor",
    "module_id",
    "variable",
)


@dataclass(frozen=True)
class _Rule:
    """One matcher from a config: either an ast-grep pattern or a node kind.

    A pattern captures its result in the $NAME/$PATH metavar. A `kind` rule
    matches a node type instead, which is what grammars need when modifiers
    sit outside the matched construct (`private suspend fun f()` is still a
    kotlin `function_declaration`, but no fixed pattern spells every modifier
    combination). Kind rules take the name from the node's `name` field, or
    else its first `_NAME_CHILD_KINDS` child.
    """

    pattern: str | None = None
    kind: str | None = None
    # for kind rules whose name lives on a non-standard child kind
    name_child: str | None = None
    name_paths: tuple[str, ...] = ()
    # kind rules only: skip matches without a child of this kind. Needed when
    # one grammar node covers several concepts (a nix `binding` is a function
    # only when its value is a `function_expression`; without this every
    # attribute in a set would be emitted as a Function).
    has_child: str | None = None
    # Parent bindings can supply a namespace without defining a symbol.
    binding_scopes: bool = False
    # Multiple equations directly inside the same binding group form one span.
    group_clauses: bool = False
    definition_macros: tuple[str, ...] = ()
    # pattern rules only: keep just the leading identifier of the capture.
    # Elixir defs are macro calls, so the only pattern that matches a
    # zero-arg or guarded `def` captures the whole signature
    # (`guarded(x) when is_integer(x)`); this trims it to `guarded`.
    name_head: bool = False
    # kind rules only: the child naming the type a declaration adds itself to
    # (kotlin `fun Client.get()` has a receiver_type child), so it is named
    # under that type instead of colliding with every other `get`.
    receiver_child: str | None = None

    @property
    def label(self) -> str:
        return self.pattern if self.pattern is not None else f"kind={self.kind}"


def _require_exactly_one_selector(
    pattern: object, kind: object, path_name: str, section: str
) -> None:
    # A rule selects nodes by `pattern` OR by `kind`, never both and never
    # neither. Compared as bools so an empty string counts as absent.
    if bool(pattern) == bool(kind):
        raise ValueError(
            f"{path_name}: each {section} rule needs exactly one of 'pattern' or 'kind'"
        )


def _require_selector_applies(
    fields: Mapping[str, object], pattern: object, kind: object, path_name: str
) -> None:
    # Each modifier is meaningful for only one kind of selector.
    for field, needs, needed_by in (
        ("name_head", pattern, "pattern"),
        ("has_child", kind, "kind"),
        ("binding_scopes", kind, "kind"),
        ("definition_macros", kind, "kind"),
        ("name_child", kind, "kind"),
        ("name_paths", kind, "kind"),
        ("receiver_child", kind, "kind"),
    ):
        if fields.get(field) and not needs:
            raise ValueError(
                f"{path_name}: '{field}' applies to '{needed_by}' rules only"
            )


def _parse_rule(raw: object, path_name: str, section: str) -> _Rule:
    if isinstance(raw, str):
        return _Rule(pattern=raw)
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path_name}: {section} rules must be a string or a mapping")
    fields = cast("Mapping[str, object]", raw)
    pattern = fields.get("pattern")
    kind = fields.get("kind")
    _require_exactly_one_selector(pattern, kind, path_name, section)
    _require_selector_applies(fields, pattern, kind, path_name)
    name_child = fields.get("name_child")
    has_child = fields.get("has_child")
    receiver_child = fields.get("receiver_child")
    name_paths = fields.get("name_paths")
    macros = fields.get("definition_macros", [])
    if not isinstance(macros, list) or not all(isinstance(m, str) for m in macros):
        raise ValueError(f"{path_name}: 'definition_macros' must be a list of names")
    if fields.get("binding_scopes") and not (
        section == "functions" and name_child and has_child
    ):
        raise ValueError(
            f"{path_name}: 'binding_scopes' needs a function rule with 'name_child' and 'has_child'"
        )
    if name_paths and not isinstance(name_paths, list):
        raise ValueError(f"{path_name}: 'name_paths' must be a list")
    return _Rule(
        pattern=str(pattern) if pattern else None,
        kind=str(kind) if kind else None,
        name_child=str(name_child) if name_child else None,
        name_paths=tuple(cast("list[str]", name_paths or [])),
        has_child=str(has_child) if has_child else None,
        binding_scopes=bool(fields.get("binding_scopes")),
        group_clauses=bool(fields.get("group_clauses")),
        definition_macros=tuple(macros),
        name_head=bool(fields.get("name_head")),
        receiver_child=str(receiver_child) if receiver_child else None,
    )


def _parse_rules(raw: object, path_name: str, section: str) -> tuple[_Rule, ...]:
    if not raw:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"{path_name}: '{section}' must be a list of rules")
    return tuple(_parse_rule(item, path_name, section) for item in raw)


@dataclass(frozen=True)
class _LangConfig:
    # the config's `language`, falling back to the file stem; only displayed
    language: str
    ast_grep_id: str
    functions: tuple[_Rule, ...]
    classes: tuple[_Rule, ...]
    imports: tuple[_Rule, ...]
    # Declarations that add members to a type named elsewhere (swift
    # `extension T`) rather than declaring one.
    type_extensions: tuple[_Rule, ...] = ()
    # Multiple clauses must be grouped before assigning unique scoped names.
    scoped_names: bool = False


def _require_scoped_names(
    scoped_names: bool,
    functions: tuple[_Rule, ...],
    type_extensions: tuple[_Rule, ...],
    path_name: str,
) -> None:
    # Extended and receiver types only exist as a scope to name members
    # under; with flat names they would be silently ignored.
    if scoped_names:
        return
    if any(rule.binding_scopes for rule in functions):
        raise ValueError(f"{path_name}: 'binding_scopes' needs 'scoped_names: true'")
    if type_extensions or any(rule.receiver_child for rule in functions):
        raise ValueError(
            f"{path_name}: 'type_extensions' and 'receiver_child' need 'scoped_names: true'"
        )


def _pattern_config_paths() -> list[Path]:
    return sorted(_PATTERNS_DIR.glob("*.yaml"))


def load_pattern_configs() -> dict[str, _LangConfig]:
    """Load every ast_grep_patterns/*.yaml, keyed by file extension."""
    import yaml

    configs: dict[str, _LangConfig] = {}
    for path in _pattern_config_paths():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        extensions = data.get("extensions")
        ast_grep_id = data.get("ast_grep_id")
        if not extensions or not ast_grep_id:
            raise ValueError(
                f"{path.name}: 'extensions' and 'ast_grep_id' are required"
            )
        if isinstance(extensions, str):
            extensions = [ext.strip() for ext in extensions.split(",") if ext.strip()]
        functions = _parse_rules(data.get("functions"), path.name, "functions")
        type_extensions = _parse_rules(
            data.get("type_extensions"), path.name, "type_extensions"
        )
        scoped_names = bool(data.get("scoped_names"))
        _require_scoped_names(scoped_names, functions, type_extensions, path.name)
        config = _LangConfig(
            language=str(data.get("language") or path.stem),
            ast_grep_id=str(ast_grep_id),
            functions=functions,
            classes=_parse_rules(data.get("classes"), path.name, "classes"),
            imports=_parse_rules(data.get("imports"), path.name, "imports"),
            type_extensions=type_extensions,
            scoped_names=scoped_names,
        )
        for extension in extensions:
            configs[extension] = config
    return configs


@cache
def structural_tier_extensions() -> frozenset[str]:
    """File extensions handled by this tier, for consumers that must skip them.

    Analyses built on the call graph (dead code) cannot say anything about a
    language parsed here, since this tier has no complete call graph. Reading the
    shipped configs keeps those consumers correct as languages are added.
    Returns empty if the [ast-grep] extra is absent, matching the disabled tier.
    """
    try:
        return frozenset(load_pattern_configs())
    except Exception:  # noqa: BLE001
        return frozenset()


def ast_grep_importable() -> bool:
    """Whether ast-grep-py imports, which decides if this tier runs at all.

    Probed by importing rather than by `find_spec`, so an install that is
    present but broken counts as absent, exactly as the tier experiences it.
    The parser fingerprint records the answer: installing the extra must
    re-parse files an earlier sync could only give a File node (#2634).
    """
    try:
        import ast_grep_py  # noqa: F401
    except ImportError:
        return False
    return True


def grammar_available(language: str) -> bool:
    """Check a non-bundled grammar after checking the ast-grep dependency."""
    if language == FORTRAN:
        return fortran.language() is not None
    return language != ast_grep_perl.LANGUAGE or ast_grep_perl.available()


def structural_tier_languages() -> dict[str, tuple[str, ...]]:
    """Each configured language's name, mapped to the extensions routed to it.

    Grouped from the same loader the tier uses, so a language listed here is
    exactly one the tier parses once the [ast-grep] extra is installed.
    Raises what `load_pattern_configs` raises: a caller that lists languages
    decides for itself how to report a config it cannot read.
    """
    languages: dict[str, list[str]] = {}
    for extension, config in load_pattern_configs().items():
        languages.setdefault(config.language, []).append(extension)
    return {name: tuple(extensions) for name, extensions in languages.items()}


def structural_tier_config_names() -> tuple[str, ...]:
    """Each configured language's name, read from the config file names.

    Needs no YAML parser: PyYAML comes with the [ast-grep] extra, and a
    listing must still name the languages that extra adds when it is missing
    (Greptile review of PR 2508). The file stem is also the name
    `load_pattern_configs` falls back to.
    """
    return tuple(path.stem for path in _pattern_config_paths())


def _leading_identifier(text: str) -> str | None:
    """The bare name at the head of a captured signature.

    `guarded(x) when is_integer(x)` -> `guarded`, `zero_arg` -> `zero_arg`.
    Returns None when the capture does not start with an identifier, so a
    stray match is dropped rather than emitted under a junk name.
    """
    match = _LEADING_IDENTIFIER_RE.match(text.strip())
    return match.group(0) if match else None


def _binding_path(node: SgNode, rule: _Rule) -> tuple[str, ...]:
    # Nix attribute sets and calls like mkOptionType { ... } have a binding
    # name but no graph node. A lambda binding already owns its descendants
    # through place_declarations, including its unique @line suffix.
    names: list[str] = []
    for ancestor in node.ancestors():
        if ancestor.kind() != rule.kind:
            continue
        children = ancestor.children()
        if any(child.kind() == rule.has_child for child in children):
            break
        for child in children:
            if child.kind() == rule.name_child:
                names.append(child.text())
                break
    return tuple(reversed(names))


def _declaration(
    kind: DeclKind, name: str, node: SgNode, rule: _Rule
) -> Declaration | None:
    """A matched node as a Declaration; None for an unreadable extension."""
    receiver: str | None = None
    if kind == DeclKind.EXTENSION:
        # Its position is claimed even when this returns None, so an
        # extension of a type this cannot name (`extension [String]`) never
        # falls through to the classes rule as a Class of that name.
        extended = type_path(name)
        if extended is None:
            return None
        name = extended
    elif rule.receiver_child:
        for child in node.children():
            if child.kind() == rule.receiver_child:
                receiver = type_path(child.text())
                break
    implementation = None
    if kind == DeclKind.TYPE:
        name, implementation = instances.instance_head(node, name)
    node_range = node.range()
    return Declaration(
        kind=kind,
        name=name,
        start=node_range.start.index,
        end=node_range.end.index,
        start_line=node_range.start.line + 1,
        end_line=node_range.end.line + 1,
        start_col=node_range.start.column,
        receiver=receiver,
        binding_path=_binding_path(node, rule) if rule.binding_scopes else (),
        implementation=implementation,
    )


def _cover(first: Declaration, other: Declaration) -> Declaration:
    # Rules can visit equations out of source order.
    if first.start > other.start:
        first, other = other, first
    return first._replace(
        end=max(first.end, other.end), end_line=max(first.end_line, other.end_line)
    )


def _strip_quotes(text: str) -> str:
    if len(text) >= 2 and text[0] in "\"'" and text[-1] == text[0]:
        return text[1:-1]
    return text


def _scoped(language: str, declaration: Declaration, node: SgNode) -> Declaration:
    if language == ast_grep_ruby.LANGUAGE:
        return ast_grep_ruby.scoped(declaration, node)
    if language == ast_grep_perl.LANGUAGE:
        return ast_grep_perl.scoped(declaration, node)
    return declaration


class _Clauses:
    """The functions of one file that are written as several clauses."""

    def __init__(self, declarations: list[Declaration]) -> None:
        self._declarations = declarations
        self._first: dict[tuple[int, int, str], int] = {}
        self._spans: dict[int, list[tuple[int, int]]] = {}

    def join(self, declaration: Declaration, node: SgNode) -> bool:
        """Whether an earlier clause's declaration now covers this one too."""
        if (parent := node.parent()) is None:
            return False
        # A where/let has its own group even inside a single
        # equation. Using only the function name would join
        # the two workers of two sibling lets.
        span = parent.range()
        key = (span.start.index, span.end.index, declaration.local_name)
        if key not in self._first:
            self._first[key] = len(self._declarations)
            return False
        index = self._first[key]
        first = self._declarations[index]
        self._spans.setdefault(index, [(first.start, first.end)]).append(
            (declaration.start, declaration.end)
        )
        self._declarations[index] = _cover(first, declaration)
        return True

    def finish(self) -> None:
        for index, found in self._spans.items():
            self._declarations[index] = self._declarations[index]._replace(
                clauses=tuple(sorted(found))
            )


def _written_site(node: SgNode, lines: list[str]) -> tuple[int, int, int, int]:
    # Graph sites use byte columns. ast-grep counts characters.
    start, end = node.range().start, node.range().end
    return (
        start.line + 1,
        len(lines[start.line][: start.column].encode(cs.ENCODING_UTF8)),
        end.line + 1,
        len(lines[end.line][: end.column].encode(cs.ENCODING_UTF8)),
    )


class AstGrepTier:
    """Structural extractor for languages without a tree-sitter LanguageSpec."""

    __slots__ = (
        "_ingestor",
        "_repo_path",
        "_project_name",
        "_configs",
        "_languages_without_extra",
        "_unparsed",
        "_legacy",
        "_sources",
        "_pending_imports",
        "module_qn_to_file_path",
    )

    def __init__(
        self, ingestor: IngestorProtocol, repo_path: Path, project_name: str
    ) -> None:
        self._ingestor = ingestor
        self._legacy = LegacyProject()
        self._sources: dict[str, imports.Source] = {}
        self._pending_imports: list[str] = []
        self._repo_path = repo_path
        self._project_name = project_name
        self._configs: dict[str, _LangConfig] = {}
        # Extension -> language for the files this tier would parse, filled
        # only while ast-grep-py is missing, so a sync can name what it left
        # as bare File nodes instead of warning before it has seen a file.
        self._languages_without_extra: dict[str, str] = {}
        self._unparsed: Counter[str] = Counter()
        # Every Module this tier emitted, as the definition processor keeps
        # its own: the findings pass visits only the modules it is handed, so
        # without this the Ruby rule packs never ran (issue #2781).
        self.module_qn_to_file_path: dict[str, Path] = {}
        try:
            configs = load_pattern_configs()
        except ImportError:
            # pyyaml belongs to the [ast-grep] extra as well; without it the
            # tier cannot even tell which languages it would cover.
            logger.debug(ls.AST_GREP_TIER_UNAVAILABLE)
            return
        except Exception as exc:  # noqa: BLE001
            # a malformed shipped config must not crash GraphUpdater
            # construction; disable the tier and surface the reason.
            logger.warning("ast-grep language tier disabled: {error}", error=exc)
            return
        if ast_grep_importable():
            self._configs = configs
            return
        logger.debug(ls.AST_GREP_TIER_UNAVAILABLE)
        self._languages_without_extra = {
            extension: config.language for extension, config in configs.items()
        }

    def _config(self, suffix: str) -> _LangConfig | None:
        config = self._configs.get(suffix)
        if config is not None and not grammar_available(config.ast_grep_id):
            self._languages_without_extra[suffix] = config.language
            return None
        return config

    def handles(self, suffix: str) -> bool:
        return self._config(suffix) is not None

    def note_unparsed(self, suffix: str) -> None:
        """Count a file this tier would have parsed with the [ast-grep] extra."""
        language = self._languages_without_extra.get(suffix)
        if language is not None:
            self._unparsed[language] += 1

    def reset_unparsed(self) -> None:
        self._legacy = LegacyProject()
        self._unparsed.clear()
        self._sources.clear()
        self._pending_imports.clear()

    def warn_unparsed(self) -> None:
        """Name, once per sync, the files left as bare File nodes.

        Silent when the run met no such file, so a repository without any
        tier language is never told about an extra it does not need.
        """
        if not self._unparsed:
            return
        languages = cs.SEPARATOR_COMMA_SPACE.join(
            f"{language}: {count}" for language, count in sorted(self._unparsed.items())
        )
        logger.warning(
            '{count} file(s) ({languages}) were indexed as plain File nodes, with no modules, functions, classes or imports: the ast-grep tier parses these languages and needs the ast-grep extra. Install it, e.g. uv tool install "code-graph-rag[treesitter-full,ast-grep,semantic]" or pip install "code-graph-rag[ast-grep]", then sync again.',
            count=self._unparsed.total(),
            languages=languages,
        )

    def _controller_actions(
        self, root: SgNode, language: str, path: str, placed: list[PlacedDefinition]
    ) -> list[PlacedDefinition]:
        from ..constants.controller_routes import KOTLIN
        from ..path_filters import matches_test_path

        if language != KOTLIN or not placed or matches_test_path(path):
            return placed
        gate = getattr(self._ingestor, "rel_enabled", None)
        if callable(gate) and not gate(cs.RelationshipType.EXPOSES):
            return placed
        routes: dict[int, list[str]] = {}
        for offset, identity in kotlin_routes(root):
            routes.setdefault(offset, []).append(identity)
        return [
            d._replace(endpoints=tuple(routes[d.start_index]))
            if d.label == cs.NodeLabel.METHOD and d.start_index in routes
            else d
            for d in placed
        ]

    def process_file(
        self, file_path: Path, structural_elements: dict[Path, str | None]
    ) -> None:
        config = self._configs.get(parser_extension(file_path))
        if config is None:
            return
        if not grammar_available(config.ast_grep_id):
            return
        if config.ast_grep_id in LEGACY_READERS:
            self._process_legacy(file_path, structural_elements, config.ast_grep_id)
            return
        try:
            source = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return
        from ast_grep_py import SgRoot

        try:
            root = SgRoot(source, config.ast_grep_id).root()
        except (RuntimeError, ValueError) as exc:
            logger.warning(ls.AST_GREP_PARSE_FAILED, path=file_path, error=exc)
            return

        module_qn = self._emit_module(file_path, structural_elements)
        self.module_qn_to_file_path[module_qn] = file_path
        relative_path = cached_relative_path(file_path, self._repo_path).as_posix()
        absolute_path = cached_resolve_posix(file_path)

        declarations = self._collect_declarations(root, config, file_path)
        if config.ast_grep_id == instances.HASKELL:
            instances.include_signatures(root, declarations)
        placed = (
            place_declarations(
                declarations,
                module_qn,
                ruby=config.ast_grep_id == ast_grep_ruby.LANGUAGE,
            )
            if config.scoped_names
            else place_flat(declarations, module_qn)
        )
        placed = self._controller_actions(
            root, config.ast_grep_id, relative_path, placed
        )
        for definition in placed:
            self._emit_definition(definition, relative_path, absolute_path)
        instances.emit_implementations(self._ingestor, placed, declarations, module_qn)
        self._sources[relative_path] = self._source(root, config, file_path, source)
        self._pending_imports.append(relative_path)

    def _process_legacy(
        self,
        path: Path,
        structural_elements: dict[Path, str | None],
        language: str,
    ) -> None:
        try:
            unit = read_legacy_file(language, path)
        except (OSError, UnicodeDecodeError):
            return
        if unit is None:
            return
        module = self._emit_module(path, structural_elements)
        self.module_qn_to_file_path[module] = path
        relative = cached_relative_path(path, self._repo_path).as_posix()
        absolute = cached_resolve_posix(path)
        placed, self._sources[relative] = self._legacy.register(
            language, relative, module, unit
        )
        for definition in placed:
            self._emit_definition(definition, relative, absolute)
        self._pending_imports.append(relative)

    def _collect_declarations(
        self, root: SgNode, config: _LangConfig, file_path: Path
    ) -> list[Declaration]:
        # Functions, then types, each group deduped on its own so a class and
        # a function sharing a line both land. Extensions share the types'
        # group and go first: swift spells `extension T` with the same kind as
        # `class T`, and the classes rule must not read it as a second T.
        functions = ((DeclKind.FUNCTION, config.functions),)
        types = (
            (DeclKind.EXTENSION, config.type_extensions),
            (DeclKind.TYPE, config.classes),
        )
        return [
            *self._collect_group(root, functions, file_path, config.ast_grep_id),
            *self._collect_group(root, types, file_path, config.ast_grep_id),
        ]

    def _collect_group(
        self,
        root: SgNode,
        group: tuple[tuple[DeclKind, tuple[_Rule, ...]], ...],
        file_path: Path,
        language: str,
    ) -> list[Declaration]:
        declarations: list[Declaration] = []
        clauses = _Clauses(declarations)
        claimed: set[tuple[int, int]] = set()
        for kind, rules in group:
            for rule in rules:
                for node in self._find_all(root, rule, file_path):
                    declaration = self._claim(kind, rule, node, claimed)
                    if declaration is None:
                        continue
                    declaration = _scoped(language, declaration, node)
                    if not rule.group_clauses or not clauses.join(declaration, node):
                        declarations.append(declaration)
        clauses.finish()
        return declarations

    def _claim(
        self,
        kind: DeclKind,
        rule: _Rule,
        node: SgNode,
        claimed: set[tuple[int, int]],
    ) -> Declaration | None:
        arity = None
        if rule.definition_macros:
            if (head := definition_head(node, rule.definition_macros)) is None:
                return None
            name, arity = head
        else:
            name = self._definition_name(node, rule)
            if name is None:
                return None
        start = node.range().start
        # Keyed on (line, column), not line alone: overlapping rules for the
        # SAME declaration start at the same column, so a specific pattern
        # (def self.$NAME) still wins over a general one (def $NAME), while
        # two distinct declarations sharing a line (`fun a() {}; fun b() {}`)
        # keep their own nodes instead of the second vanishing.
        position = (start.line, start.column)
        if position in claimed:
            return None
        claimed.add(position)
        declaration = _declaration(kind, name, node, rule)
        if declaration and arity is not None:
            return declaration._replace(arity=arity)
        return declaration

    def _definition_name(self, node: SgNode, rule: _Rule) -> str | None:
        """The declared name of a matched node, or None if it has none."""
        if rule.pattern is not None:
            name_node = node.get_match(_NAME_METAVAR)
            if name_node is None:
                return None
            text = name_node.text()
            return _leading_identifier(text) if rule.name_head else text
        # kind rule: prefer the grammar's `name` field, then a named child of
        # a known identifier kind. A config may pin an explicit child kind
        # when a grammar puts something else first.
        if rule.name_child:
            for child in node.children():
                if child.kind() == rule.name_child:
                    return child.text()
        if rule.name_paths:
            for path in rule.name_paths:
                candidates = [node]
                for kind in path.split("/"):
                    candidates = [
                        child
                        for candidate in candidates
                        for child in candidate.children()
                        if child.kind() == kind
                    ]
                if candidates:
                    return candidates[0].text().replace(".", cs.CPP_TEMPLATE_ARG_DOT)
            return None
        if rule.name_child:
            return None
        field = node.field("name")
        if field is not None:
            return field.text()
        for child in node.children():
            if child.kind() in _NAME_CHILD_KINDS:
                return child.text()
        return None

    def _source(
        self, root: SgNode, config: _LangConfig, file_path: Path, source: str
    ) -> imports.Source:
        return imports.source(
            root,
            config.ast_grep_id,
            self._extract_imports(root, config, file_path, source),
        )

    def _extract_imports(
        self, root: SgNode, config: _LangConfig, file_path: Path, source: str
    ) -> Iterator[imports.Import]:
        lines: list[str] = []
        for rule in config.imports:
            for node in self._find_all(root, rule, file_path):
                target = self._import_target(node, rule)
                if not target:
                    continue
                lines = lines or source.split("\n")
                site = _written_site(node, lines)
                for ref in imports.imports(
                    config.ast_grep_id, node, _strip_quotes(target)
                ):
                    yield ref._replace(site=site)

    def _import_target(self, node: SgNode, rule: _Rule) -> str | None:
        if rule.pattern is None:
            return self._definition_name(node, rule)
        target = node.get_match(_PATH_METAVAR)
        return target.text() if target is not None else None

    def _find_all(self, root: SgNode, rule: _Rule, file_path: Path) -> list[SgNode]:
        try:
            if rule.pattern is not None:
                return root.find_all(pattern=rule.pattern)
            # `_parse_rule` gives every rule exactly one selector; a rule built
            # with neither matches nothing rather than failing the whole file.
            if rule.kind is None:
                return []
            matches = root.find_all(kind=rule.kind)
            if rule.has_child:
                matches = [
                    node
                    for node in matches
                    if any(c.kind() == rule.has_child for c in node.children())
                ]
            return matches
        except RuntimeError as exc:
            logger.warning(
                ls.AST_GREP_BAD_RULE, rule=rule.label, path=file_path, error=exc
            )
            return []

    def _emit_module(
        self, file_path: Path, structural_elements: dict[Path, str | None]
    ) -> str:
        """Emit the file's Module node and return its qualified name.

        The name carries the extension (`app.rb` -> `<project>.app_rb`) for
        every tier language, not only the ones that can collide. Graphs
        indexed before this carry the unsuffixed names and keep them until
        re-indexed, so a graph holding both vintages holds both shapes; a
        query written against the old shape will not match a re-indexed
        module (issue #1429).
        """
        return emit_flat_module(
            self._ingestor,
            self._repo_path,
            self._project_name,
            file_path,
            structural_elements,
            # Several tier languages declare two extensions (.sh/.bash,
            # .kt/.kts, .ex/.exs), and Module is keyed on qualified_name, so
            # dropping the suffix merges a colliding pair onto one node
            # (issue #1429).
            distinguish_suffix=True,
        )

    def _emit_definition(
        self,
        definition: PlacedDefinition,
        relative_path: str,
        absolute_path: str,
    ) -> None:
        """Emit one definition node and the edge from what defines it."""
        self._ingestor.ensure_node_batch(
            definition.label,
            {
                cs.KEY_QUALIFIED_NAME: definition.qualified_name,
                cs.KEY_NAME: definition.name,
                cs.KEY_MODIFIERS: [],
                cs.KEY_DECORATORS: [],
                cs.KEY_START_LINE: definition.start_line,
                cs.KEY_END_LINE: definition.end_line,
                cs.KEY_DOCSTRING: None,
                # no visibility analysis for these languages; mark exported
                # so dead-code does not false-flag everything.
                cs.KEY_IS_EXPORTED: True,
                cs.KEY_PATH: relative_path,
                cs.KEY_ABSOLUTE_PATH: absolute_path,
                # No ast_fingerprint props: SgNode carries no tree-sitter
                # tree, so structural clone detection cannot cover the
                # pattern-tier languages; `cgr duplicates` reports them as
                # skipped rather than analyzed.
            },
        )
        for identity in definition.endpoints:
            _emit_endpoint(
                self._ingestor, definition.label, definition.qualified_name, identity
            )
        self._ingestor.ensure_relationship_batch(
            (definition.parent_label, cs.KEY_QUALIFIED_NAME, definition.parent_qn),
            definition.relationship,
            (definition.label, cs.KEY_QUALIFIED_NAME, definition.qualified_name),
        )

    def finish_imports(self) -> None:
        # Both ends now exist, including forward references and cycles.
        if self._pending_imports:
            imports.Index(self._project_name, self._sources).emit(
                self._ingestor, self._pending_imports
            )
        self._legacy.emit(self._ingestor)
        self._legacy = LegacyProject()
        self._pending_imports.clear()
        self._sources.clear()

    def import_waiters(
        self, keys: Iterable[str], changed: set[str], graph: IngestorProtocol
    ) -> set[str]:
        """Seed unchanged providers and re-parse only importers whose targets moved."""
        if not self._configs:
            return set()
        languages = {
            c.ast_grep_id for key in changed if (c := self._config(Path(key).suffix))
        }
        if not languages:
            return set()
        # A procedure can be called by name without an import. A new
        # provider can make an old call ambiguous, even without a prior edge.
        waiters: set[str] = set()
        if readers := languages.intersection(LEGACY_READERS):
            suffixes = tuple(
                ext for ext, cfg in self._configs.items() if cfg.ast_grep_id in readers
            )
            keys = tuple(keys)
            waiters.update(key for key in keys if key.endswith(suffixes))
            languages -= readers
            if not languages:
                return waiters
        extensions = [
            suffix
            for suffix, config in self._configs.items()
            if config.ast_grep_id in languages
        ]
        previous = imports.previous_targets(
            graph, self._project_name, extensions, changed
        )
        suffixes = tuple(extensions)
        for key in keys:
            if not key.endswith(suffixes):
                continue
            file_path = self._repo_path / key
            if (config := self._configs.get(file_path.suffix)) is None:
                continue
            # Path languages only need the importers' ASTs. The other
            # languages expose declarations independent of file names.
            if (
                config.ast_grep_id not in imports.NAMED_LANGUAGES
                and key not in previous
            ):
                self._sources[key] = imports.Source(config.ast_grep_id)
                continue
            if (facts := self._read_source(file_path, config)) is not None:
                self._sources[key] = facts
        return waiters | imports.Index(self._project_name, self._sources).moved(
            previous
        )

    def seed_unchanged(
        self, keys: Iterable[str], changed: set[str], graph: IngestorProtocol
    ) -> None:
        """Read what the changed files can import or call, and re-parse none of it."""
        for key in self.import_waiters(keys, changed, graph) - changed:
            path = self._repo_path / key
            config = self._config(path.suffix)
            if config is None or config.ast_grep_id not in LEGACY_READERS:
                continue
            try:
                if imports.outside(path, self._repo_path):
                    continue
                unit = read_legacy_file(config.ast_grep_id, path)
            except (OSError, UnicodeDecodeError):
                continue
            if unit is not None:
                self._sources[key] = self._legacy.provide(
                    config.ast_grep_id,
                    key,
                    flat_module_qn(
                        self._project_name, Path(key), distinguish_suffix=True
                    ),
                    unit,
                )

    def _read_source(
        self, file_path: Path, config: _LangConfig
    ) -> imports.Source | None:
        from ast_grep_py import SgRoot

        try:
            source = imports.read_unchanged(file_path, self._repo_path)
            if source is None:
                return None
            root = SgRoot(source, config.ast_grep_id).root()
            return self._source(root, config, file_path, source)
        except (OSError, RuntimeError, ValueError):
            return None
