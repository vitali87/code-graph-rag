"""Where a name is written in the project's code (issue #2564).

A rename's plan comes from graph edges, and the indexer misses sites in
known ways (#2542 Rust re-exports, #2544 Java static imports, #2546 method
references, ...). Applying only the sites the graph knows then leaves the
others under the old name and breaks the build while reporting success. This
reads the source, so the rename can cross-check its plan against what is
actually written.

Only identifier tokens count, as the patcher defines them: an occurrence in
a comment or a string is prose, and anything the patcher would refuse to
rewrite could not be renamed as a guessed site either. Of those, the ones
that cannot name the symbol are left out: a token that binds the name (a
parameter, an assignment or loop target, a definition), a bare use such a
binding shadows, and a token that labels an argument or a key. Whatever the
markers below do not recognise counts, so an unfamiliar grammar refuses a
rename rather than lets one break the build.

A call through an object is the exception, since every type may have a
method of the name and `d.get(x)` on a dict is not `Cache.get`. A function
is reached through its module only, and a method through an object only in
a file that may hold one of its class: one that names the class or imports
from the module defining it (`cache = make_cache()`). Such a method call is
certain only where the source shows the object is of that class (`self` in
its body, the class itself, a variable declared or built as one); the rest
is held to the plan but never rewritten on a guess. A class name alone does
not show which class it is when another one shares it, so a spelling counts
as the class only where it reaches the class's own module, by the module's
path (`import_paths`), and a bare one as the scope around it binds it.
"""

import re
import unicodedata
from collections.abc import Callable, Iterator
from enum import Enum, auto
from functools import cached_property, partial
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from ..config import load_ignore_patterns
from ..language_spec import get_language_for_extension, language_family
from ..parser_loader import load_parsers
from ..parsers.java.utils import unwrap_receiver as unwrap_java_receiver
from ..utils.path_utils import (
    declaration_implementations,
    module_stem,
    walk_eligible_files,
)
from ..utils.qn_markers import strip_arity_marker, strip_dup_marker
from ..utils.source_encoding import grammar_bytes
from .import_paths import (
    ImportRead,
    ImportReader,
    ModulePath,
    PathKind,
    ScriptConfigs,
    crate_roots,
    module_key,
    resolves_above,
    resolves_to,
    spelled_length,
    unique_match,
)
from .patcher import PatcherError, _identifier_at, line_col_to_byte
from .sites import node_text as _text

_WORD = rb"(?<![\w])%s(?![\w])"
_CALL_OPEN = re.compile(rb"\s*" + re.escape(cs.CHAR_PAREN_OPEN.encode()))
_SCOPE = cs.SEPARATOR_DOUBLE_COLON.encode()
_MEMBER = tuple(token.encode() for token in cs.RENAME_MEMBER_ACCESS)
_ARROW = b"->"
# The languages with declaration files beside a module: `.pyi`, `.d.ts`.
_DECLARATION_LANGUAGES = frozenset({cs.SupportedLanguage.PYTHON, *cs.JS_TS_LANGUAGES})
_TYPE_ARGUMENTS = re.compile(rb"<[^<>]*>|\[[^\[\]]*\]")
# A name as written, qualified or not: `Cache`, `other.Cache`, `a::Parse`.
# The names a Node.js module uses (`require`, `module.exports`, `exports`):
# only where the syntax tree shows them used do they make one.
_COMMONJS_NAMES = re.compile(
    rb"\b(?:%s)\b"
    % b"|".join(
        name.encode()
        for name in (
            cs.JS_REQUIRE_KEYWORD,
            cs.JS_MODULE_KEYWORD,
            cs.JS_EXPORTS_KEYWORD,
        )
    )
)
# Where a statement may import every name of a module: `import *`, `::*`.
_WILDCARD_IMPORT = re.compile(rb"\bimport\s*(?:\(\s*)?\*|::\s*\*")
_SPELLING = re.compile(rb"\w+(?:\s*(?:::|\.|\\)\s*\w+)*")
_SEPARATORS = re.compile(
    "|".join(re.escape(separator) for separator in cs.RENAME_TYPE_SEPARATORS)
)
# How a method body reaches its own object: `self.name`, `this.name`,
# `Self::name`, `super().name`.
_SELF_RECEIVERS: dict[cs.SupportedLanguage, frozenset[str]] = {
    cs.SupportedLanguage.PYTHON: frozenset(
        {cs.PY_KEYWORD_SELF, cs.PY_KEYWORD_CLS, cs.KEYWORD_SUPER}
    ),
    **dict.fromkeys(cs.JS_TS_LANGUAGES, frozenset({cs.TS_THIS, cs.TS_SUPER})),
    cs.SupportedLanguage.RUST: frozenset({cs.TS_RS_SELF, cs.RS_SELF_TYPE}),
    cs.SupportedLanguage.JAVA: frozenset({cs.TS_THIS, cs.TS_SUPER}),
    cs.SupportedLanguage.SCALA: frozenset({cs.TS_THIS, cs.TS_SUPER}),
    cs.SupportedLanguage.DART: frozenset({cs.TS_THIS, cs.TS_SUPER}),
    cs.SupportedLanguage.CPP: frozenset({cs.TS_THIS}),
    cs.SupportedLanguage.CSHARP: frozenset({cs.TS_THIS, cs.TS_CSHARP_BASE}),
    cs.SupportedLanguage.PHP: cs.RENAME_PHP_RECEIVERS,
}
# Where `obj.name` without a call still names a method: a method is an
# attribute like any other. In Rust, Java or C++ a field and a method share
# a name routinely (`fn name(&self)` returning `self.name`), and the read
# is the field.
_METHOD_READ_LANGUAGES = frozenset({cs.SupportedLanguage.PYTHON, *cs.JS_TS_LANGUAGES})
# Where a type position is its own token kind and never names a value: a
# TypeScript `input<T>` annotation or `implements Opts` names a type, which
# may share its name with the function (issue #2520) and keeps it.
_TYPE_SPACE_LANGUAGES = frozenset({cs.SupportedLanguage.TS, cs.SupportedLanguage.TSX})
# Where a bare call reaches a method, through the implicit `this` of the
# class it is written in or a static import of it. Elsewhere a bare call is
# a function's.
_IMPLICIT_RECEIVER_LANGUAGES = frozenset(
    {
        cs.SupportedLanguage.JAVA,
        cs.SupportedLanguage.SCALA,
        cs.SupportedLanguage.CPP,
        cs.SupportedLanguage.CSHARP,
        cs.SupportedLanguage.DART,
    }
)
# The field of a construction that holds the class: `Parse(x)`,
# `new Parse()` (JS, Java), `Parse { .. }`.
_CONSTRUCTOR_FIELDS = (
    cs.FIELD_FUNCTION,
    cs.FIELD_CONSTRUCTOR,
    cs.FIELD_TYPE,
    cs.FIELD_NAME,
)


class Target(NamedTuple):
    """The definition whose name is looked for."""

    name: str
    language: cs.SupportedLanguage
    kind: cs.RenameTargetKind
    path: str  # the defining file, repo-relative
    owners: frozenset[str]  # the classes a method is declared in
    # The files that define those classes.
    owner_paths: frozenset[str] = frozenset()
    # (name, file) of each other project symbol named like one of the
    # classes: what a bare or qualified class name may mean instead.
    rivals: frozenset[tuple[str, str]] = frozenset()
    # (file, line, byte column) of each definition's name. A `.pyi` stub of
    # the file declares the same symbol under the same names around it.
    definitions: frozenset[tuple[str, int, int]] = frozenset()
    # Python package initializers that import the name; True means the
    # current source proves the direct re-export is unconditional.
    python_reexports: tuple[tuple[str, bool], ...] = ()


class Occurrence(NamedTuple):
    path: str  # repo-relative, as the graph spells it
    line: int  # 1-based
    col: int  # byte column, as tree-sitter and the patcher count it
    called: bool
    # Neither after a `.` nor after a `::`: what a file-wide import of a
    # same-named symbol rebinds.
    bare: bool
    # False for a method call through an object the source does not show to
    # be of the method's class (`d.get(x)` in a file that names `Cache`): it
    # may be the method, so it is held to the plan, but rewriting it would
    # be a guess even `allow_heuristic` does not take.
    certain: bool = True
    proven_decorator: bool = False


class _Access(Enum):
    BARE = auto()
    MEMBER = auto()
    SCOPED = auto()


def find_occurrences(
    repo_root: Path,
    target: Target,
    *,
    proof_sources: dict[str, bytes] | None = None,
) -> list[Occurrence]:
    """Every token in the project's sources, in the target's language
    family, that may name the target, in walk order.

    The walk is the indexer's own, under the repository's ignore files, so
    a vendored copy the index leaves out does not count. What counts by
    kind:

    - a function: every bare use, called or not (`callback = helper`,
      `map(helper, xs)`), and a qualified one only through its module
      (`util.helper`, `util::helper`, an alias of `util`);
    - a method: a use through the class (`Greeter.greet`,
      `Greeter::greet`), through its own object in its class's body
      (`self.name`, `this.name()`), or through a variable declared or built
      as the class, all certain; a call through any other object, or a bare
      call where the language has an implicit `this`, only in a file that
      names the class or imports from its module, and uncertain. The class
      is spelled by its name, bare or qualified, only where that spelling
      reaches the class's module: `other.Cache()` is another Cache;
    - a type: every occurrence, except, where the language reaches another
      file's class only through an import, one an import says is another
      module's (`from other.widget import Widget`, then `Widget()`).

    A declaration file of a defining file (a `.pyi` stub, a `.d.ts`) is
    read as that file: its module-level `class Widget:` is the symbol's own
    declaration, not another class hiding it, and that declaration counts
    too. The indexer skips such a stub (#2445), so the graph has no site
    there; a `.d.ts` it indexes as a module of its own.
    """
    family = language_family(target.language)
    modules = _modules(repo_root, target)
    ignore = load_ignore_patterns(repo_root)
    parsers, _queries = load_parsers()
    needle = target.name.encode(cs.ENCODING_UTF8)
    pattern = re.compile(_WORD % re.escape(needle))
    found: list[Occurrence] = []
    for directory, filename, rel_path in walk_eligible_files(
        repo_root, ignore.exclude or None, ignore.unignore or None
    ):
        language = get_language_for_extension(Path(filename).suffix)
        if language not in family or (parser := parsers.get(language)) is None:
            continue
        full_path = Path(directory) / filename
        try:
            raw = full_path.read_bytes()
            source = grammar_bytes(raw, language, full_path)
        except OSError:
            continue
        # A plain substring test first: most files never mention the name,
        # and they are not worth a parse.
        if needle not in source:
            continue
        root = parser.parse(source).root_node
        tokens = [
            node
            for match in pattern.finditer(source)
            if (node := _identifier_at(root, match.start(), match.end())) is not None
        ]
        file_found = list(
            _file_occurrences(
                _File(
                    root, source, rel_path, language, target, modules, tokens, repo_root
                )
            )
        )
        if proof_sources is not None and any(
            item.proven_decorator for item in file_found
        ):
            proof_sources[rel_path] = raw
        found.extend(file_found)
    return found


class _Modules(NamedTuple):
    """The modules a class name or qualifier is checked against, by path
    (see `import_paths`), each with how much of it an import must spell."""

    # The modules defining the method's classes, or the function.
    home: dict[tuple[str, ...], int]
    # Where `import a.Factory` reaches `a/Greeter.java`: the package of a
    # file named after its class.
    packages: dict[tuple[str, ...], int]
    # The modules of the other project symbols named like those classes.
    rivals: dict[tuple[str, ...], int]
    # Whether the function is a top-level one of a classic JS/TS script,
    # which any script reaches by its bare name with no import.
    script_global: bool = False
    # Each definition's file with the names that lead to it there:
    # `("pkg/widget.py", ("Widget", "spin"))`.
    declared: frozenset[tuple[str, tuple[str, ...]]] = frozenset()
    # The target's Rust library by its crate's name, with the directory of
    # its root module: what `use mini_redis::util` reaches outside it.
    crates: dict[str, tuple[str, ...]] = {}
    # The project's TypeScript and JavaScript configs (`paths`, `baseUrl`).
    scripts: ScriptConfigs | None = None
    # Whether the target is a module-level definition, which an import
    # names: not a method, nor a class or function nested in another.
    importable: bool = False
    reexport_candidates: tuple[tuple[tuple[str, ...], int, bool | None], ...] = ()


def _module_candidates(
    repo_root: Path, candidates: tuple[tuple[str, bool], ...]
) -> tuple[tuple[tuple[str, ...], int, bool | None], ...]:
    if not candidates:
        return ()
    known = dict(candidates)
    spellings = {module_key(path)[-1] for path in known if module_key(path)}
    ignore = load_ignore_patterns(repo_root)
    out = []
    for _directory, name, path in walk_eligible_files(
        repo_root, ignore.exclude or None, ignore.unignore or None
    ):
        if Path(name).suffix != cs.EXT_PY:
            continue
        key = module_key(path)
        if key and key[-1] in spellings:
            out.append((key, spelled_length(repo_root, path), known.get(path)))
    return tuple(out)


def _modules(repo_root: Path, target: Target) -> _Modules:
    owner_paths = target.owner_paths or {target.path}
    home = {module_key(path): spelled_length(repo_root, path) for path in owner_paths}
    packages = {
        key[:-1]: 1
        for path in owner_paths
        if module_stem(Path(path).name) in target.owners
        and len(key := module_key(path)) > 1
    }
    rivals = {
        module_key(path): spelled_length(repo_root, path)
        for _name, path in target.rivals
    }
    declared = _declared(repo_root, target)
    return _Modules(
        home,
        packages,
        rivals,
        script_global=_script_global(repo_root, target),
        declared=declared,
        crates=crate_roots(repo_root, owner_paths)
        if target.language is cs.SupportedLanguage.RUST
        else {},
        scripts=ScriptConfigs(repo_root)
        if target.language in cs.JS_TS_LANGUAGES
        else None,
        importable=target.kind is not cs.RenameTargetKind.METHOD
        and all(len(names) == 1 for _path, names in declared),
        reexport_candidates=_module_candidates(repo_root, target.python_reexports),
    )


def declared_files(target: Target, path: str) -> frozenset[str]:
    """The target's definition files that `path` is the declaration file
    of: `pkg/widget.py` for `pkg/widget.pyi`, `src/util.ts` for
    `src/util.d.ts`. Empty for any other file."""
    return frozenset(
        implementation.as_posix()
        for implementation in declaration_implementations(PurePosixPath(path))
    ) & (target.owner_paths or frozenset({target.path}))


def declares_target(
    repo_root: Path, target: Target, path: str, line: int, col: int
) -> bool:
    """Whether the definition whose name starts at `path`:`line`:`col` is
    a declaration file's declaration of the target: in a `.pyi` or `.d.ts`
    of a definition's file, under the same names around it. The graph
    indexes a `.d.ts` beside its `.ts` as a module of its own, so its
    `helper` is a symbol of its own there, and this says it is the target's."""
    implementations = declared_files(target, path)
    language = get_language_for_extension(Path(path).suffix)
    parsers, _queries = load_parsers()
    if not implementations or language is None or language not in parsers:
        return False
    full_path = repo_root / path
    try:
        source = grammar_bytes(full_path.read_bytes(), language, full_path)
        start = line_col_to_byte(source, line, col)
    except (OSError, PatcherError):
        return False
    width = len(target.name.encode(cs.ENCODING_UTF8))
    token = _identifier_at(
        parsers[language].parse(source).root_node, start, start + width
    )
    names = None if token is None else _nesting(token)
    declared = _declared(repo_root, target)
    return names is not None and any(
        (implementation, names) in declared for implementation in implementations
    )


def _declared(
    repo_root: Path, target: Target
) -> frozenset[tuple[str, tuple[str, ...]]]:
    """Where each definition sits in its file, by the names around it:
    what a declaration file of the file declares it as (`class Widget:` with
    `def spin` in it). Python (`.pyi`) and TypeScript (`.d.ts`) have such
    files."""
    parsers, _queries = load_parsers()
    parser = parsers.get(target.language)
    if target.language not in _DECLARATION_LANGUAGES or parser is None:
        return frozenset()
    width = len(target.name.encode(cs.ENCODING_UTF8))
    found: set[tuple[str, tuple[str, ...]]] = set()
    for path, line, col in target.definitions:
        full_path = repo_root / path
        try:
            source = grammar_bytes(full_path.read_bytes(), target.language, full_path)
            start = line_col_to_byte(source, line, col)
        except (OSError, PatcherError):
            continue
        token = _identifier_at(parser.parse(source).root_node, start, start + width)
        if token is not None and (names := _nesting(token)) is not None:
            found.add((path, names))
    return frozenset(found)


def _script_global(repo_root: Path, target: Target) -> bool:
    """Whether the target is a top-level function of a classic script: a
    JS/TS file with no import or export statement and no CommonJS code,
    read from its syntax tree, whose top-level names every other script on
    the page shares (`helper()` with no import)."""
    if (
        target.kind is not cs.RenameTargetKind.FUNCTION
        or target.language not in cs.JS_TS_LANGUAGES
    ):
        return False
    parsers, _queries = load_parsers()
    parser = parsers.get(target.language)
    full_path = repo_root / target.path
    try:
        source = grammar_bytes(full_path.read_bytes(), target.language, full_path)
    except OSError:
        return False
    if parser is None:
        return False
    root = parser.parse(source).root_node
    if any(
        child.type in cs.RENAME_JS_MODULE_STATEMENTS for child in root.children
    ) or _is_commonjs(root, source):
        return False
    pattern = re.compile(_WORD % re.escape(target.name.encode(cs.ENCODING_UTF8)))
    return any(
        (token := _identifier_at(root, match.start(), match.end())) is not None
        and _binds(token)
        and _scope_around(token) is None
        for match in pattern.finditer(source)
    )


def _is_commonjs(root: Node, source: bytes) -> bool:
    """Whether a JS/TS file is a Node module by its code: a call of
    `require`, or `module.exports` or `exports` read or assigned, with the
    name free (Node's own, not a function's parameter or local that shares
    it). A comment, a string or a template literal that says so is prose,
    and has no identifier to find."""
    tokens = [
        token
        for match in _COMMONJS_NAMES.finditer(source)
        if (token := _identifier_at(root, match.start(), match.end())) is not None
    ]
    declared = [
        (_text(token), span)
        for token in tokens
        if _declares_name(token)
        and (span := _js_declaration_span(token, len(source))) is not None
    ]
    return any(
        _commonjs_use(token)
        and not any(
            name == _text(token) and start <= token.start_byte < end
            for name, (start, end) in declared
        )
        for token in tokens
    )


def _js_declaration_span(token: Node, size: int) -> tuple[int, int] | None:
    """The byte span a JS declaration binds its name in: a `var` or a
    parameter in its function, a `const`, `let`, class or function name, or
    a catch binding in the block around it (`if (x) { const require = 1 }`
    reaches no call outside its braces). None for a class member, which a
    bare name in a method never sees."""
    child, node = token, token.parent
    while node is not None:
        if node.type == "class_body":
            return None
        if node.type in cs.RENAME_JS_BLOCKS:
            return node.start_byte, node.end_byte
        if (
            node.type == "variable_declaration"
            or cs.RENAME_PARAMETER_MARKER in node.type
            or _field(node, child) == cs.FIELD_PARAMETER
        ):
            return _binding_span(token, size)
        child, node = node, node.parent
    return 0, size


def _declares_name(token: Node) -> bool:
    # A declaration, parameter, catch binding or function name binds a name
    # in JS; assigning to one that is not declared (`exports = {}`) does not.
    parent = token.parent
    return _binds(token) and parent is not None and "assignment" not in parent.type


def _commonjs_use(token: Node) -> bool:
    parent = token.parent
    if parent is None:
        return False
    field = _field(parent, token)
    match _text(token):
        case cs.JS_REQUIRE_KEYWORD:
            return parent.type == cs.TS_CALL_EXPRESSION and field == cs.FIELD_FUNCTION
        case cs.JS_MODULE_KEYWORD:
            exported = parent.child_by_field_name(cs.FIELD_PROPERTY)
            return (
                parent.type == cs.TS_MEMBER_EXPRESSION
                and field == cs.FIELD_OBJECT
                and exported is not None
                and _text(exported) == cs.JS_EXPORTS_KEYWORD
            )
        case _:
            # `exports.f = ...`, `exports = ...`; not the `.exports` of
            # `module.exports`, which is a property, not this identifier.
            return (
                parent.type == cs.TS_MEMBER_EXPRESSION and field == cs.FIELD_OBJECT
            ) or (
                parent.type == cs.TS_JS_ASSIGNMENT_EXPRESSION and field == cs.FIELD_LEFT
            )


class _Unbound:
    """No binding of a name reaches a position: no import, no local."""


_UNBOUND = _Unbound()
# What binds a name at a position: an import (the module paths it comes
# from), a local binding (None), or nothing.
_Bound = tuple[ModulePath, ...] | None | _Unbound


class _File:
    """One source file as the cross-check reads it. What a token's verdict
    needs beyond the token itself is worked out on first use, once."""

    def __init__(
        self,
        root: Node,
        source: bytes,
        path: str,
        language: cs.SupportedLanguage,
        target: Target,
        modules: _Modules,
        tokens: list[Node],
        repo_root: Path,
    ) -> None:
        self.root = root
        self.source = source
        self.path = path
        self.language = language
        self.target = target
        self.modules = modules
        self.tokens = tokens
        self.imports = ImportReader(
            repo_root, path, language, modules.crates, modules.scripts
        )
        # The target's files this one is the declaration file of (a `.pyi`
        # stub, a `.d.ts`): it declares their module's interface, so it names
        # their symbols as they do (#2445).
        self.stub_of = declared_files(target, path)
        # Whether the file is the target's own module: its definition's file
        # or a declaration file of it, where a module-level binding is the
        # symbol itself.
        self.own_module = path == target.path or target.path in self.stub_of
        self._typed: dict[tuple[int, int, bytes], bool | None] = {}
        self._reads: dict[tuple[int, int], ImportRead] = {}
        self._bound: dict[
            str, list[tuple[int, int, tuple[ModulePath, ...] | None]]
        ] = {}

    def declares(self, token: Node) -> bool:
        """Whether the token is a stub's declaration of the target: a
        definition's name with the same names around it as the target has in
        the file the stub declares (`def spin` in `class Widget:`)."""
        if not self.stub_of:
            return False
        names = _nesting(token)
        return names is not None and any(
            (path, names) in self.modules.declared for path in self.stub_of
        )

    def imports_target(self, binding: Node) -> bool:
        """Whether a binding is an import of the target under its own name,
        from the target's module: `from .widget import Widget as Widget`,
        the re-export idiom of a package's `__init__` and its stub. It binds
        the target, so it hides none of the file's uses, and it is renamed
        with it. Only a module-level definition is imported by name."""
        parent = binding.parent
        statement = _import_statement(binding)
        if (
            parent is None
            or statement is None
            or _field(parent, binding) != cs.FIELD_ALIAS
            or not self.modules.importable
        ):
            return False
        imported = next(
            (child for child in parent.named_children if child != binding), None
        )
        if imported is None or _last_name(imported) != self.target.name:
            return False
        paths = self._read(statement).bindings.get(self.target.name)
        return paths is not None and self._is_home(self.target.name, paths)

    def _names(self, names: frozenset[str]) -> Iterator[Node]:
        """The identifier tokens in code spelling one of `names`."""
        if not names:
            return
        words = b"|".join(re.escape(name.encode()) for name in sorted(names))
        pattern = re.compile(_WORD % (b"(?:" + words + b")"))
        for match in pattern.finditer(self.source):
            node = _identifier_at(self.root, match.start(), match.end())
            if node is not None:
                yield node

    def _read(self, statement: Node) -> ImportRead:
        span = (statement.start_byte, statement.end_byte)
        if span not in self._reads:
            self._reads[span] = self.imports.read(_text(statement))
        return self._reads[span]

    @cached_property
    def may_hold_owner(self) -> bool:
        """Whether an object of the method's class may reach the file: it
        names the class in code (defines, imports or declares one), or it
        imports from the module defining it, where a factory may build one
        (`from pkg.cache import make_cache`). A module that only shares the
        name (`vendor.cache`) is not it."""
        # The class as code spells it, without the marker its qualified name
        # may carry: ``PB`1`` is written `PB<T>`, `Box@8` `Box` (#2579).
        # `is_owner` keeps the marker, so the twin spelled the same (`PB`)
        # holds the file to the method but never vouches for a call.
        written = frozenset(
            strip_arity_marker(strip_dup_marker(owner)) for owner in self.target.owners
        )
        if next(self._names(written), None) is not None:
            return True
        modules = {**self.modules.home, **self.modules.packages}
        words = {key[-1] for key in modules if key}
        if not words:
            return False
        alternatives = b"|".join(re.escape(word.encode()) for word in sorted(words))
        pattern = re.compile(_WORD % (b"(?:" + alternatives + b")"))
        # The module may be spelled in a string (`from './cache.js'`), so
        # this looks at any node, not only identifier tokens.
        for match in pattern.finditer(self.source):
            node = self.root.descendant_for_byte_range(match.start(), match.end())
            statement = None if node is None else _import_statement(node)
            if statement is not None and _reaches(self._read(statement).paths, modules):
                return True
        return False

    def _bindings(
        self, name: str
    ) -> list[tuple[int, int, tuple[ModulePath, ...] | None]]:
        """Each binding of `name` in the file, with the byte span it holds
        in: an import's (the module paths it brings the name from) or a
        local's, such as a parameter or an assignment (None)."""
        if name in self._bound:
            return self._bound[name]
        found: dict[
            tuple[int, int], tuple[int, int, tuple[ModulePath, ...] | None]
        ] = {}
        size = len(self.source)
        for token in self._names(frozenset({name})):
            statement = _import_statement(token)
            if statement is not None:
                bound = self._read(statement).bindings.get(name)
                owner: Node = statement
            elif token.parent is not None and (token.parent.type == "mod_item"):
                bound = (self.imports.child(name),)
                owner = token
            elif _binds(token):
                bound = None
                owner = token
            else:
                continue
            if statement is not None and bound is None:
                continue
            span = _binding_span(owner, size)
            if span is not None:
                found[(owner.start_byte, owner.end_byte)] = (*span, bound)
        self._bound[name] = list(found.values())
        return self._bound[name]

    def _bound_at(self, name: str, at: int) -> _Bound:
        """What `name` means at byte `at`: the innermost binding around it,
        a local one where an import and a local share a scope."""
        around = [
            binding for binding in self._bindings(name) if binding[0] <= at < binding[1]
        ]
        if not around:
            return _UNBOUND
        return min(
            around,
            key=lambda binding: (binding[1] - binding[0], binding[2] is not None),
        )[2]

    def _local_at(self, name: str, at: int) -> tuple[int, int] | None:
        """The span of a local binding of `name` inside a function around
        byte `at`, if one hides the name there."""
        size = len(self.source)
        spans = [
            (start, end)
            for start, end, paths in self._bindings(name)
            if paths is None and start <= at < end and (start, end) != (0, size)
        ]
        if not spans:
            return None
        return min(spans, key=_span_size)

    def _spelled(self, segments: tuple[str, ...], at: int) -> tuple[ModulePath, ...]:
        """The module paths a qualified name in code names: through what its
        head is bound to (`pc.Cache` after `import pkg.cache as pc`), or,
        with nothing binding the head, as written (`a.Greeter`,
        `crate::parse::Parse`). Nothing when the head is a local."""
        bound = self._bound_at(segments[0], at)
        if bound is None:
            return ()
        if isinstance(bound, _Unbound):
            return self.imports.spelled(segments)
        return tuple(
            ModulePath((*path.segments, *segments[1:]), path.kind) for path in bound
        )

    def _contested(self, name: str) -> bool:
        return any(rival == name for rival, _path in self.target.rivals)

    @cached_property
    def _candidates(self) -> tuple[tuple[tuple[str, ...], int, bool], ...]:
        # The modules a path may name, each with whether it is the target's.
        return (
            *((key, length, True) for key, length in self.modules.home.items()),
            *((key, length, False) for key, length in self.modules.rivals.items()),
        )

    def _is_home(self, name: str, paths: tuple[ModulePath, ...]) -> bool:
        """Whether `paths` lead to the class `name` of the target rather than
        to another of the name: to its module and to no other's (`pkg.cache`
        under both the repository and `src/` may be either), or, when no
        other symbol of the project shares the name, to a package above it
        that may re-export it (`use crate::Parse`, `from pkg import Cache`)."""
        verdict = unique_match(paths, self._candidates)
        if verdict is not None:
            return verdict
        return not self._contested(name) and any(
            resolves_above(path, key, length)
            for path in paths
            for key, length in self.modules.home.items()
        )

    def is_owner(self, spelling: str, at: int) -> bool:
        """Whether a class name as written at byte `at` (`Cache`,
        `cache.Cache`, `crate::parse::Parse`) is the method's class, not
        another class of the name: a qualified one through the class's
        module, a bare one as the scope around it binds it."""
        segments = tuple(
            part.strip()
            for part in _SEPARATORS.split(spelling.strip(cs.RENAME_TYPE_DECORATION))
        )
        name = segments[-1] if segments else ""
        if name not in self.target.owners:
            return False
        if len(segments) > 1:
            return self._is_home(name, self._spelled(segments, at))
        bound = self._bound_at(name, at)
        if self.path in self.target.owner_paths or self.stub_of:
            # The class's own definition, or its stub's declaration, binds
            # the name at module level; only a local in a function (a
            # parameter) hides it.
            return bound is not None or self._local_at(name, at) is None
        if bound is None:
            return False
        if isinstance(bound, _Unbound):
            # No import: the class of the file's own package, where the
            # language needs none (Java, Go), unless another one shares
            # the name outside it.
            owner_dirs = {Path(path).parent for path in self.target.owner_paths}
            return not self._contested(name) or Path(self.path).parent in owner_dirs
        return self._is_home(name, bound)

    def bare_function_use(self, token: Node) -> bool | None:
        """Whether a bare token names the target function. Where a name
        reaches another file's function only through an import (Python,
        JS/TS, Rust), it does so outside the function's own file only through
        an import of it: `sorted(xs)` that imports no project `sorted` is the
        builtin. A star import may bring it in, so one from elsewhere keeps
        the use as refusal-only evidence (False), and so does a classic
        script's global function, which any script calls with no import."""
        if self.own_module or self.language not in cs.RENAME_IMPORT_REQUIRED_LANGUAGES:
            return True
        name = self.target.name
        statement = _import_statement(token)
        if statement is not None:
            return self._verdict(name, self._read(statement).paths)
        bound = self._bound_at(name, token.start_byte)
        if bound is None:
            return None
        if not isinstance(bound, _Unbound):
            return self._verdict(name, bound)
        if not self.wildcards:
            # A builtin (`sorted`), unless the function is a classic script's
            # global, which any script may call by its bare name.
            return False if self.modules.script_global else None
        return all(self._is_home(name, paths) for paths in self.wildcards)

    def bare_type_use(self, token: Node) -> bool | None:
        """Whether a bare token, or one in an import statement (`use
        other::Widget;`), names the target class: in its own module or a
        declaration file of it, as the import says or binds it, and with
        no import binding it, as before (a class of the file's own package,
        or one a star import may bring in, which is held uncertain unless
        every star import is from the class's module)."""
        name = self.target.name
        if self.own_module:
            return True
        statement = _import_statement(token)
        if statement is not None:
            return self._verdict(name, self._read(statement).paths)
        bound = self._bound_at(name, token.start_byte)
        if bound is None:
            return None
        if not isinstance(bound, _Unbound):
            return self._verdict(name, bound)
        return all(self._is_home(name, paths) for paths in self.wildcards)

    def qualified_type_use(self, spelling: str, at: int) -> bool | None:
        """Whether the class name after a qualifier written at byte `at`
        (`widget.`, `pkg.widget.`, `crate::other::`) is the target: decided
        where the qualifier resolves to a module (an import binds its head,
        or a Rust path from the crate's root), counted as before where it
        does not (`self.Widget`, an object's attribute)."""
        segments = tuple(part.strip() for part in _SEPARATORS.split(spelling))
        paths = self._spelled((*segments, self.target.name), at)
        resolved = not isinstance(self._bound_at(segments[0], at), _Unbound) or any(
            path.kind is PathKind.EXACT for path in paths
        )
        if not paths or not resolved:
            return True
        return self._verdict(self.target.name, paths)

    @cached_property
    def wildcards(self) -> tuple[tuple[ModulePath, ...], ...]:
        """The modules the file imports every name of, each as the paths it
        may be: `from pkg.util import *`, `use crate::util::*`."""
        found: dict[tuple[int, int], tuple[tuple[ModulePath, ...], ...]] = {}
        for match in _WILDCARD_IMPORT.finditer(self.source):
            node = self.root.descendant_for_byte_range(match.start(), match.end())
            statement = None if node is None else _import_statement(node)
            if statement is not None:
                span = (statement.start_byte, statement.end_byte)
                found[span] = self._read(statement).wildcards
        return tuple(paths for wildcards in found.values() for paths in wildcards)

    def _verdict(self, name: str, paths: tuple[ModulePath, ...]) -> bool | None:
        """Whether an import's `paths` bring in the target: True where they
        lead to it, False where an alias of the project's config may and its
        file is not known (refusal-only evidence), None otherwise."""
        if self._is_home(name, paths):
            return True
        return False if _possibly_project(paths) else None

    def is_home_module(self, spelling: str, at: int) -> bool | None:
        """Whether a qualifier written at byte `at` (`util`, `u`, `pkg.util`)
        is the module defining the target function: None where it is not,
        False where it comes through an alias of the project's config whose
        file is not known."""
        segments = tuple(part.strip() for part in _SEPARATORS.split(spelling))
        paths = self._spelled(segments, at)
        if _reaches(paths, self.modules.home):
            return True
        return False if _possibly_project(paths) else None

    def _decorator_tokens(self, name: str) -> list[Node]:
        if self.source.isascii():
            return list(self._names(frozenset({name})))
        target = unicodedata.normalize("NFKC", name)
        out: list[Node] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            if (
                node.type == cs.TS_IDENTIFIER
                and unicodedata.normalize("NFKC", _text(node)) == target
            ):
                out.append(node)
            else:
                stack.extend(reversed(node.children))
        return out

    def _decorator_token_binding(
        self, token: Node
    ) -> tuple[Node, tuple[ModulePath, ...] | None] | None:
        statement = _import_statement(token)
        if statement is not None:
            bound = self._read(statement).bindings.get(_text(token))
            return None if bound is None else (statement, bound)
        if _py_decorator_binds(token) or _py_deletes_name(token):
            return token, None
        return None

    def _decorator_outer_bindings(
        self,
        tokens: list[Node],
        target_nfkc: str,
        local_scopes: set[Node],
        at: int,
    ) -> list[tuple[ModulePath, ...] | None]:
        size = len(self.source)
        found: dict[
            tuple[int, int], tuple[int, int, tuple[ModulePath, ...] | None]
        ] = {}
        for token in tokens:
            entry = self._decorator_token_binding(token)
            if entry is None:
                continue
            owner, bound = entry
            effective = _py_effective_scope(owner, target_nfkc, local_scopes)
            if effective is not None and cs.RENAME_CLASS_MARKER in effective.type:
                continue
            span = (
                (0, size)
                if effective is None
                else (effective.start_byte, effective.end_byte)
            )
            if span[0] <= at < span[1]:
                found[(owner.start_byte, owner.end_byte)] = (*span, bound)
        around = list(found.values())
        if not around:
            return []
        width = min(end - start for start, end, _ in around)
        return [paths for start, end, paths in around if end - start == width]

    def _collect_class_bindings(
        self,
        tokens: list[Node],
        target_nfkc: str,
        local_scopes: set[Node],
        scope: Node,
        cutoff: int | None,
    ) -> tuple[list[tuple[Node, tuple[ModulePath, ...] | None]], bool]:
        found: dict[tuple[int, int], tuple[Node, tuple[ModulePath, ...] | None]] = {}
        has_del = False
        for token in tokens:
            if _py_deletes_name(token):
                if _py_effective_scope(
                    token, target_nfkc, local_scopes
                ) == scope and _before_cutoff(token, cutoff):
                    has_del = True
                continue
            entry = self._decorator_token_binding(token)
            if entry is None:
                continue
            owner, bound = entry
            if _py_effective_scope(
                owner, target_nfkc, local_scopes
            ) == scope and _before_cutoff(owner, cutoff):
                found[(owner.start_byte, owner.end_byte)] = (owner, bound)
        return sorted(found.values(), key=lambda item: item[0].start_byte), has_del

    def _class_decorator_bindings(
        self,
        tokens: list[Node],
        target_nfkc: str,
        local_scopes: set[Node],
        receiver: Node,
        scope: Node,
        outer: list[tuple[ModulePath, ...] | None],
    ) -> list[tuple[ModulePath, ...] | None]:
        in_loop = _in_class_loop(receiver, scope)
        cutoff = None if in_loop else receiver.start_byte
        reachable, has_del = self._collect_class_bindings(
            tokens, target_nfkc, local_scopes, scope, cutoff
        )
        if not reachable:
            return outer
        if has_del or in_loop:
            return [*outer, *(bound for _, bound in reachable)]
        unconditional = [
            index
            for index, (owner, _) in enumerate(reachable)
            if _is_unconditional_in_class(owner, scope)
        ]
        if not unconditional:
            return [*outer, *(bound for _, bound in reachable)]
        return [bound for _, bound in reachable[unconditional[-1] :]]

    def _decorator_bindings(
        self, receiver: Node
    ) -> list[tuple[ModulePath, ...] | None]:
        name = _text(receiver)
        target_nfkc = unicodedata.normalize("NFKC", name)
        tokens = self._decorator_tokens(name)
        local_scopes = {
            scope
            for token in tokens
            if (entry := self._decorator_token_binding(token)) is not None
            and (scope := _py_binding_scope(entry[0])) is not None
        }
        outer = self._decorator_outer_bindings(
            tokens, target_nfkc, local_scopes, receiver.start_byte
        )
        scope = _scope_around(receiver)
        if scope is None or cs.RENAME_CLASS_MARKER not in scope.type:
            return outer
        return self._class_decorator_bindings(
            tokens, target_nfkc, local_scopes, receiver, scope, outer
        )

    def reexported_decorator(self, token: Node) -> bool | None:
        """Whether a bare Python decorator uses a proven package binding.

        A shadowed qualifier is not that package; tied or unproven bindings
        make the site refusal-only rather than an automatic rewrite.
        """
        if not self.target.python_reexports or not self.modules.importable:
            return None
        attribute = token.parent
        if (
            attribute is None
            or attribute.type != cs.TS_ATTRIBUTE
            or attribute.parent is None
            or attribute.parent.type != cs.TS_PY_DECORATOR
            or (receiver := _receiver_node(token)) is None
            or receiver.type != cs.TS_IDENTIFIER
        ):
            return None
        bindings = self._decorator_bindings(receiver)
        if not bindings:
            return None
        candidates = self.modules.reexport_candidates
        matches = [
            verdict
            for paths in bindings
            if paths is not None
            for path in paths
            if (verdict := self._reexport_path(path, candidates)) is not None
        ]
        if not matches:
            return None
        return all(matches) and len(bindings) == 1 and len(bindings[0] or ()) == 1

    @staticmethod
    def _reexport_path(
        path: ModulePath,
        candidates: tuple[tuple[tuple[str, ...], int, bool | None], ...],
    ) -> bool | None:
        matched = [
            proven
            for key, width, proven in candidates
            if (
                path.kind is PathKind.EXACT
                and path.segments == key
                or path.kind is PathKind.SUFFIX
                and max(width, 1) <= len(path.segments) <= len(key)
                and key[-len(path.segments) :] == path.segments
            )
        ]
        if not any(verdict is not None for verdict in matched):
            return None
        return len(matched) == 1 and matched[0] is True

    @cached_property
    def imports_method(self) -> bool:
        """Whether an import names the method through its class
        (`import static a.Greeter.greet;`), so a bare call reaches it."""
        return any(
            _access(self.source, token.start_byte, self.language) is not _Access.BARE
            and (receiver := _receiver_node(token)) is not None
            and self.is_owner(_text(receiver), receiver.start_byte)
            and _within(token, cs.RENAME_IMPORT_MARKER)
            for token in self.tokens
        )

    def in_owner_class(self, token: Node) -> bool:
        """Whether the token is in the body of a class whose header names
        the method's class: the class itself, or one that extends it."""
        node = token.parent
        while node is not None:
            body = node.child_by_field_name(cs.FIELD_BODY)
            if (
                body is not None
                and body.start_byte <= token.start_byte
                and any(marker in node.type for marker in cs.RENAME_TYPE_SCOPE_MARKERS)
            ):
                header = self.source[node.start_byte : body.start_byte]
                # A type argument is not what the class is or extends:
                # `impl From<Parse> for Other`, `class A(Generic[Parse])`.
                while (bare := _TYPE_ARGUMENTS.sub(b"", header)) != header:
                    header = bare
                return any(
                    self.is_owner(
                        spelling.decode(cs.ENCODING_UTF8, errors="replace"),
                        node.start_byte,
                    )
                    for spelling in _SPELLING.findall(header)
                )
            node = node.parent
        return False

    def typed_as_owner(self, receiver: Node) -> bool:
        """Whether every binding of a receiver variable, in the nearest
        scope that binds it, declares or builds it as the method's class:
        `parse: &mut Parse`, `Greeter g`, `let parse = Parse::new(frame)?`."""
        name = receiver.text
        if receiver.type != cs.TS_IDENTIFIER or not name:
            return False
        scope = receiver.parent
        while scope is not None:
            if scope.parent is None or _is_scope(scope):
                key = (scope.start_byte, scope.end_byte, name)
                if key not in self._typed:
                    self._typed[key] = self._bindings_declare_owner(scope, name)
                verdict = self._typed[key]
                if verdict is not None:
                    return verdict
            scope = scope.parent
        return False

    def _bindings_declare_owner(self, scope: Node, name: bytes) -> bool | None:
        pattern = re.compile(_WORD % re.escape(name))
        bindings = [
            node
            for match in pattern.finditer(self.source, scope.start_byte, scope.end_byte)
            if (node := _identifier_at(self.root, match.start(), match.end()))
            is not None
            and _binds(node)
        ]
        if not bindings:
            return None
        return all(
            _declares(binding, partial(self.is_owner, at=binding.start_byte))
            for binding in bindings
        )


def _file_occurrences(file: _File) -> Iterator[Occurrence]:
    bindings = [token for token in file.tokens if _binds(token)]
    bound = {_token_span(token) for token in bindings}
    # Bindings of the target itself: a declaration file's declaration of it
    # (`class Widget:` in `widget.pyi`), and an import of it under its own
    # name (`from .widget import Widget as Widget`). Each is renamed with
    # it, and hides nothing.
    own = {
        _token_span(token)
        for token in file.tokens
        if file.declares(token)
        or (_token_span(token) in bound and file.imports_target(token))
    }
    shadows = [
        span
        for binding in bindings
        if _token_span(binding) not in own
        and (span := _shadow(binding, file.own_module, len(file.source))) is not None
    ]
    for token in file.tokens:
        if _token_span(token) in own:
            yield _occurrence(file.path, token, called=False, bare=True)
        elif _token_span(token) not in bound and not _labels(token):
            found = _use(file, token, shadows)
            if found is not None:
                yield found


def _token_span(token: Node) -> tuple[int, int]:
    return token.start_byte, token.end_byte


def _use(file: _File, token: Node, shadows: list[tuple[int, int]]) -> Occurrence | None:
    """The occurrence a token that binds nothing makes, if it may name the
    target."""
    access = _access(file.source, token.start_byte, file.language)
    if access is _Access.BARE and any(
        start <= token.start_byte < end for start, end in shadows
    ):
        return None
    if (proven := file.reexported_decorator(token)) is not None:
        return _occurrence(
            file.path, token, called=True, bare=False, certain=proven
        )._replace(proven_decorator=proven)
    called = _CALL_OPEN.match(file.source, token.end_byte) is not None
    match file.target.kind:
        case cs.RenameTargetKind.TYPE:
            certain: bool | None = _type_use(file, token, access)
        case cs.RenameTargetKind.FUNCTION:
            certain = _function_use(file, token, access)
        case _:
            certain = _method_use(file, token, access, called)
    if certain is None:
        return None
    return _occurrence(file.path, token, called, access is _Access.BARE, certain)


def _occurrence(
    path: str, token: Node, called: bool, bare: bool, certain: bool = True
) -> Occurrence:
    return Occurrence(
        path, token.start_point[0] + 1, token.start_point[1], called, bare, certain
    )


def _type_use(file: _File, token: Node, access: _Access) -> bool | None:
    """A class or type by any spelling, except where the language reaches
    another file's class only through an import (Python, JS/TS, Rust) and
    the import says it is another module's: `from other.widget import
    Widget`, then `Widget()`, `x: Widget`, `isinstance(x, Widget)` or
    `class Sub(Widget)`, or `other.widget.Widget` after `import
    other.widget`. Rewriting those would rename another class."""
    if file.language not in cs.RENAME_IMPORT_REQUIRED_LANGUAGES:
        return True
    if access is _Access.BARE or _import_statement(token) is not None:
        return file.bare_type_use(token)
    receiver = _receiver_node(token)
    if receiver is None:
        return True
    return file.qualified_type_use(_text(receiver), receiver.start_byte)


_LUA_STDLIB_TABLES = frozenset(
    {
        "string",
        "table",
        "math",
        "io",
        "os",
        "coroutine",
        "debug",
        "utf8",
        "package",
        "bit32",
    }
)
_LUA_GLOBAL_ENV = "_G"


def _lua_enclosing_block_end(node: Node, size: int) -> int:
    """Byte offset where a Lua local declared at `node` leaves scope."""
    ancestor = node.parent
    while ancestor is not None and ancestor.type not in (
        cs.TS_LUA_BLOCK,
        cs.TS_LUA_CHUNK,
    ):
        ancestor = ancestor.parent
    if ancestor is None:
        return size
    if (
        ancestor.type == cs.TS_LUA_BLOCK
        and ancestor.parent is not None
        and ancestor.parent.type == cs.TS_LUA_REPEAT_STATEMENT
    ):
        return ancestor.parent.end_byte
    return ancestor.end_byte


def _lua_variable_list_span(
    var_list: Node, size: int, *, global_only: bool = False
) -> tuple[int, int] | None:
    holder = var_list.parent
    if holder is None:
        return None
    if holder.type == cs.TS_LUA_ASSIGNMENT_STATEMENT:
        decl = holder.parent
        if decl is not None and decl.type == cs.TS_LUA_VARIABLE_DECLARATION:
            return (
                None
                if global_only
                else (decl.end_byte, _lua_enclosing_block_end(decl, size))
            )
        return 0, size
    if global_only:
        return None
    if holder.type == cs.TS_LUA_VARIABLE_DECLARATION:
        return holder.end_byte, _lua_enclosing_block_end(holder, size)
    if holder.type == cs.TS_LUA_FOR_GENERIC_CLAUSE and holder.parent is not None:
        return holder.end_byte, holder.parent.end_byte
    return None


def _lua_global_table_write(token: Node) -> bool:
    """Whether `token` is the field written on `_G.<name>`."""
    parent = token.parent
    if (
        parent is None
        or parent.type != cs.TS_DOT_INDEX_EXPRESSION
        or _field(parent, token) != cs.FIELD_FIELD
    ):
        return False
    table = parent.child_by_field_name(cs.TS_LUA_FIELD_TABLE)
    if table is None or _text(table) != _LUA_GLOBAL_ENV:
        return False
    holder = parent.parent
    if holder is None:
        return False
    if holder.type == cs.TS_LUA_VARIABLE_LIST:
        return (
            holder.parent is not None
            and holder.parent.type == cs.TS_LUA_ASSIGNMENT_STATEMENT
        )
    return (
        holder.type == cs.TS_LUA_FUNCTION_DECLARATION
        and _field(holder, parent) == cs.FIELD_NAME
    )


def _lua_binding_span(
    token: Node, size: int, *, global_only: bool = False
) -> tuple[int, int] | None:
    parent = token.parent
    if parent is None:
        return None
    if parent.type == cs.TS_LUA_VARIABLE_LIST:
        return _lua_variable_list_span(parent, size, global_only=global_only)
    if (
        parent.type == cs.TS_LUA_FUNCTION_DECLARATION
        and _field(parent, token) == cs.FIELD_NAME
    ):
        if any(child.type == cs.TS_LUA_LOCAL_KEYWORD for child in parent.children):
            return (
                None
                if global_only
                else (parent.start_byte, _lua_enclosing_block_end(parent, size))
            )
        return 0, size
    if global_only:
        return None
    if (
        parent.type == cs.TS_LUA_FOR_NUMERIC_CLAUSE
        and _field(parent, token) == cs.FIELD_NAME
        and parent.parent is not None
    ):
        return parent.end_byte, parent.parent.end_byte
    if parent.type == cs.TS_LUA_PARAMETERS and parent.parent is not None:
        return parent.end_byte, parent.parent.end_byte
    return None


def _lua_local_assigned_fresh_table(token: Node) -> bool:
    """Whether `token` is `local <name> = { ... }` with a literal table value."""
    var_list = token.parent
    if var_list is None or var_list.type != cs.TS_LUA_VARIABLE_LIST:
        return False
    assign = var_list.parent
    if (
        assign is None
        or assign.type != cs.TS_LUA_ASSIGNMENT_STATEMENT
        or assign.parent is None
        or assign.parent.type != cs.TS_LUA_VARIABLE_DECLARATION
    ):
        return False
    names = list(var_list.named_children)
    try:
        idx = names.index(token)
    except ValueError:
        return False
    expr_list = next(
        (c for c in assign.named_children if c.type == cs.TS_LUA_EXPRESSION_LIST),
        None,
    )
    if expr_list is None or idx >= len(expr_list.named_children):
        return False
    return expr_list.named_children[idx].type == cs.TS_LUA_TABLE_CONSTRUCTOR


def _lua_is_plain_assignment_target(tok: Node) -> bool:
    parent = tok.parent
    return (
        parent is not None
        and parent.type == cs.TS_LUA_VARIABLE_LIST
        and parent.parent is not None
        and parent.parent.type == cs.TS_LUA_ASSIGNMENT_STATEMENT
        and (
            parent.parent.parent is None
            or parent.parent.parent.type != cs.TS_LUA_VARIABLE_DECLARATION
        )
    )


def _lua_innermost_binding(
    bindings: list[tuple[tuple[int, int], Node]], pos: int
) -> tuple[tuple[int, int], Node] | None:
    best: tuple[tuple[int, int], Node] | None = None
    for span, tok in bindings:
        if span[0] <= pos < span[1] and (
            best is None or (span[1] - span[0]) < (best[0][1] - best[0][0])
        ):
            best = (span, tok)
    return best


def _lua_global_env_shadowed_by_fresh_local(file: _File, at: int) -> bool:
    """Whether `_G` at `at` is strictly bound to a fresh local table or parameter
    rather than the real global table (or an alias like `local _G = _G`)."""
    size = len(file.source)
    bindings: list[tuple[tuple[int, int], Node]] = []
    reassigned_positions: list[int] = []
    for tok in file._names(frozenset({_LUA_GLOBAL_ENV})):
        if _lua_is_plain_assignment_target(tok):
            reassigned_positions.append(tok.start_byte)
            continue
        span = _lua_binding_span(tok, size, global_only=False)
        if span is not None:
            bindings.append((span, tok))
    innermost = _lua_innermost_binding(bindings, at)
    if innermost is None:
        return False
    _span, binding_tok = innermost
    for pos in reassigned_positions:
        target_binding = _lua_innermost_binding(bindings, pos)
        if (
            target_binding is not None
            and target_binding[1].start_byte == binding_tok.start_byte
        ):
            return False
    parent = binding_tok.parent
    if parent is not None and parent.type == cs.TS_LUA_PARAMETERS:
        return True
    return _lua_local_assigned_fresh_table(binding_tok)


def _lua_has_binding(
    file: _File, name: str, at: int, *, global_only: bool = False
) -> bool:
    size = len(file.source)
    for token in file._names(frozenset({name})):
        if (
            name != _LUA_GLOBAL_ENV
            and _lua_global_table_write(token)
            and not _lua_global_env_shadowed_by_fresh_local(file, token.start_byte)
        ):
            return True
        span = _lua_binding_span(token, size, global_only=global_only)
        if span is not None and span[0] <= at < span[1]:
            return True
    return False


def _lua_unrelated_receiver(file: _File, receiver: Node) -> bool:
    parts = [part.strip() for part in _text(receiver).split(cs.SEPARATOR_DOT)]
    head = parts[0]
    from_global_env = (
        head == _LUA_GLOBAL_ENV
        and len(parts) > 1
        and not _lua_has_binding(file, head, receiver.start_byte)
    )
    if from_global_env:
        head = parts[1]
    if head not in _LUA_STDLIB_TABLES:
        return False
    return head not in file.target.owners and not _lua_has_binding(
        file, head, receiver.start_byte, global_only=from_global_env
    )


def _function_use(file: _File, token: Node, access: _Access) -> bool | None:
    """A function by its bare name, or through its module (`util.helper`,
    `util::helper`, a name the file imports the module as). Through anything
    else it is another object's method: `d.get(x)`, `subprocess.run(...)`.
    A TypeScript type position names a type, never the function."""
    if file.language in _TYPE_SPACE_LANGUAGES and token.type == cs.TS_TYPE_IDENTIFIER:
        return None
    if access is _Access.BARE:
        return file.bare_function_use(token)
    receiver = _receiver_node(token)
    if receiver is None:
        return None
    if (
        verdict := file.is_home_module(_text(receiver), receiver.start_byte)
    ) is not None:
        return verdict
    # Lua table functions and colon methods (`function Account:fmt()`) are
    # indexed as Functions rather than Methods, so a dot-index value read
    # (`local f = Account.fmt`) is not recorded by a call edge and would
    # silently become `nil` unless held as refusal-only evidence (#3065).
    if (
        file.language == cs.SupportedLanguage.LUA
        and file.target.owners
        and (file.own_module or file.may_hold_owner)
        and not _lua_unrelated_receiver(file, receiver)
    ):
        return False
    return None


def _method_use(file: _File, token: Node, access: _Access, called: bool) -> bool | None:
    """True where the source shows the token names the method, False where
    it only may (a call through an object of unknown type, in a file that
    may hold one of the class), None where it does not."""
    if access is _Access.BARE:
        return _bare_method_use(file, token, called)
    # String and class literals have final JDK receiver types. Their
    # methods cannot belong to a project class with the same name.
    if (
        file.language == cs.SupportedLanguage.JAVA
        and (call := token.parent) is not None
        and call.type == cs.TS_JAVA_METHOD_INVOCATION
        and call.child_by_field_name(cs.FIELD_NAME) == token
        and (obj := unwrap_java_receiver(call.child_by_field_name(cs.TS_FIELD_OBJECT)))
        is not None
        and obj.type in ("class_literal", cs.TS_STRING_LITERAL)
    ):
        return None
    invoked = called or access is _Access.SCOPED
    if _receiver_is_owner(file, token, invoked):
        return True
    if not invoked:
        return None
    return False if file.may_hold_owner else None


def _bare_method_use(file: _File, token: Node, called: bool) -> bool | None:
    # A bare call reaches a method through an implicit `this`, inside a class
    # that is or extends its own, or after a static import of it.
    if not called or file.language not in _IMPLICIT_RECEIVER_LANGUAGES:
        return None
    if file.in_owner_class(token) or file.imports_method:
        return True
    return False if file.may_hold_owner else None


def _receiver_is_owner(file: _File, token: Node, invoked: bool) -> bool:
    """Whether the object a member token is read from is of the method's
    class: the class itself (`Cache().get()` builds one and calls it), its
    own object in the class's body (`self.get`), or a variable declared or
    built as the class."""
    receiver = _receiver_node(token)
    if receiver is None:
        return False
    if file.is_owner(
        _text(receiver).removesuffix(cs.EMPTY_PARENS), receiver.start_byte
    ):
        return True
    if not invoked and file.language not in _METHOD_READ_LANGUAGES:
        return False
    if _last_name(receiver) in _SELF_RECEIVERS.get(file.language, frozenset()):
        return file.in_owner_class(token)
    return file.typed_as_owner(receiver)


def _field(parent: Node, child: Node) -> str | None:
    for index, candidate in enumerate(parent.children):
        if candidate == child:
            return parent.field_name_for_child(index)
    return None


def _binds(token: Node) -> bool:
    """Whether the token introduces the name rather than uses it."""
    child, parent = token, token.parent
    # `a, helper = ...` and `(helper, b)` in a parameter list: the name sits
    # in a group, and the group is what the binding holds.
    while (
        parent is not None
        and parent.type.endswith(cs.RENAME_WRAPPER_SUFFIXES)
        and _field(parent, child) not in cs.RENAME_VALUE_FIELDS
    ):
        child, parent = parent, parent.parent
    if parent is None:
        return False
    field = _field(parent, child)
    kind = parent.type
    if field in cs.RENAME_VALUE_FIELDS:
        return False
    if (
        field in (cs.FIELD_ALIAS, cs.FIELD_PARAMETER)
        or kind == "as_pattern_target"
        or cs.RENAME_PARAMETER_MARKER in kind
        or _js_import_binding(parent, child, field)
    ):
        return True
    if field in cs.RENAME_DEFINITION_FIELDS and kind.endswith(
        cs.RENAME_DEFINITION_SUFFIXES
    ):
        return True
    return field in cs.RENAME_REBINDING_FIELDS and any(
        marker in kind for marker in cs.RENAME_REBINDING_MARKERS
    )


def _js_import_binding(parent: Node, child: Node, field: str | None) -> bool:
    """Whether `child` is the local name a JS/TS import gives what it brings
    in by the importer's own choice: `mul` in `import mul from './mul'`,
    `import * as mul from` or `import mul = require('./mul')`. It binds the
    module's default export or the module itself, never the symbol of the
    name, so a rename of that symbol leaves it and its uses as they are
    (issue #2464). The value of `import y = a.b` is a use, not a binding."""
    return (
        field is None
        and parent.type in cs.RENAME_JS_IMPORT_BINDINGS
        and bool(parent.named_children)
        and parent.named_children[0] == child
    )


def _labels(token: Node) -> bool:
    """Whether the token names an argument, key or field, not a value:
    `f(helper=1)`, `{helper: 1}` in JS, `Point { helper: 1 }`. A key that
    parses as a plain identifier is evaluated (`{MyError: on_error}` in
    Python), and so is JS shorthand (`{helper}`)."""
    parent = token.parent
    if parent is None:
        return False
    field = _field(parent, token)
    kind = parent.type
    return (
        kind in cs.RENAME_LABEL_TYPES
        or (field == cs.FIELD_NAME and "keyword_argument" in kind)
        or (field == cs.FIELD_KEY and kind == "pair" and token.type != cs.TS_IDENTIFIER)
        or (field == cs.FIELD_FIELD and "initializer" in kind)
    )


def _is_scope(node: Node) -> bool:
    kind = node.type
    if any(marker in kind for marker in cs.RENAME_NOT_SCOPE_MARKERS):
        return False
    return cs.RENAME_CLASS_MARKER in kind or any(
        marker in kind for marker in cs.RENAME_SCOPE_MARKERS
    )


def _scope_around(binding: Node) -> Node | None:
    """The scope a binding binds its name in; None at module level."""
    scope = binding.parent
    # A definition's own name binds in the scope around it, not inside it.
    if (
        scope is not None
        and _is_scope(scope)
        and _field(scope, binding) == cs.FIELD_NAME
    ):
        scope = scope.parent
    while scope is not None and not _is_scope(scope):
        scope = scope.parent
    if scope is not None and scope.type in cs.RENAME_C_FUNCTION_DECLARATORS:
        return _declared_scope(scope, binding)
    return scope


def _declared_scope(declarator: Node, binding: Node) -> Node:
    """The scope a C/C++ parameter binds in: the function or lambda whose
    declarator holds its list (through any pointer or reference wrapper),
    so `int count(int count) { return count; }` uses the parameter in its
    body. A prototype's parameter, or the declarator's own name, keeps the
    declarator: nothing past it sees that binding."""
    parameters = declarator.child_by_field_name(cs.FIELD_PARAMETERS)
    if parameters is None or not (
        parameters.start_byte <= binding.start_byte < parameters.end_byte
    ):
        return declarator
    node = declarator
    while (owner := node.parent) is not None and (
        _field(owner, node) == cs.FIELD_DECLARATOR
    ):
        if _is_scope(owner):
            return owner
        node = owner
    return declarator


def _nesting(token: Node) -> tuple[str, ...] | None:
    """The names of the definition a token names and of everything named
    around it, outermost first: `("Widget", "spin")` for `def spin` in
    `class Widget:` or `spin(): number` in `declare class Widget`, and
    `("NS", "helper")` in `declare namespace NS`. None where the token names
    no definition, or one in a scope with no name (a lambda)."""
    definition = token.parent
    if (
        definition is None
        or _field(definition, token) != cs.FIELD_NAME
        or not (
            _is_scope(definition)
            or definition.type.endswith(cs.RENAME_DEFINITION_SUFFIXES)
        )
    ):
        return None
    names = [_text(token)]
    scope = definition.parent
    while scope is not None and scope.parent is not None:
        name = scope.child_by_field_name(cs.FIELD_NAME)
        if name is not None:
            names.append(_text(name))
        elif _is_scope(scope) and _field(scope.parent, scope) != cs.FIELD_BODY:
            return None
        scope = scope.parent
    return tuple(reversed(names))


def _binding_span(binding: Node, size: int) -> tuple[int, int] | None:
    """The byte span in which a binding (a local, or an import statement)
    gives a bare use its name: the function around it, or the whole file at
    module level. None in a class body: a class attribute or method is not
    what a bare name in the class's methods resolves to in Python, and
    refusing is the safe miss."""
    scope = _scope_around(binding)
    if scope is None:
        return 0, size
    if cs.RENAME_CLASS_MARKER in scope.type:
        return None
    return scope.start_byte, scope.end_byte


_PY_CONTROL_FLOW_NODES = frozenset(
    {
        "if_statement",
        "try_statement",
        "for_statement",
        "while_statement",
        "with_statement",
        "match_statement",
        "conditional_expression",
        "boolean_operator",
        "delete_statement",
    }
)
_PY_LOOP_NODES = frozenset({"for_statement", "while_statement"})


def _py_extra_decorator_binds(token: Node) -> bool:
    parent = token.parent
    if parent is None:
        return False
    if parent.type == "named_expression":
        return _field(parent, token) == cs.FIELD_NAME
    if parent.type == "as_pattern":
        return bool(parent.named_children) and parent.named_children[-1] == token
    if parent.type == "splat_pattern":
        return True
    return (
        parent.type == "dotted_name"
        and len(parent.named_children) == 1
        and parent.parent is not None
        and parent.parent.type in ("case_pattern", "keyword_pattern")
    )


def _py_decorator_binds(token: Node) -> bool:
    parent = token.parent
    if (
        parent is not None
        and parent.type == "assignment"
        and _field(parent, token) == cs.FIELD_LEFT
        and parent.child_by_field_name(cs.FIELD_RIGHT) is None
    ):
        return False
    return _binds(token) or _py_extra_decorator_binds(token)


def _py_deletes_name(token: Node) -> bool:
    node = token.parent
    while node is not None and node.type in (
        "expression_list",
        "parenthesized_expression",
    ):
        node = node.parent
    return node is not None and node.type == "delete_statement"


def _before_cutoff(node: Node, cutoff: int | None) -> bool:
    return cutoff is None or node.end_byte <= cutoff


def _is_unconditional_in_class(owner: Node, class_scope: Node) -> bool:
    body = class_scope.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return False
    node: Node | None = owner
    while node is not None and node.parent != body:
        if node.type in _PY_CONTROL_FLOW_NODES:
            return False
        node = node.parent
    return node is not None and node.type not in _PY_CONTROL_FLOW_NODES


def _in_class_loop(node: Node, class_scope: Node) -> bool:
    cur = node.parent
    while cur is not None and cur != class_scope:
        if cur.type in _PY_LOOP_NODES:
            return True
        cur = cur.parent
    return False


def _py_binding_scope(owner: Node) -> Node | None:
    parent = owner.parent
    if (
        parent is not None
        and parent.type == "named_expression"
        and _field(parent, owner) == cs.FIELD_NAME
    ):
        scope = parent.parent
        while scope is not None and (
            not _is_scope(scope) or scope.type in cs.PY_COMPREHENSION_TYPES
        ):
            scope = scope.parent
        return scope
    return _scope_around(owner)


def _py_decl_mentions(node: Node, target_nfkc: str) -> bool:
    return any(
        child.type == cs.TS_IDENTIFIER
        and unicodedata.normalize("NFKC", _text(child)) == target_nfkc
        for child in node.named_children
    )


def _py_scope_declaration(scope: Node, target_nfkc: str) -> str | None:
    body = scope.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return None
    stack = list(body.named_children)
    while stack:
        node = stack.pop()
        if _is_scope(node):
            continue
        if node.type == cs.TS_PY_GLOBAL_STATEMENT and _py_decl_mentions(
            node, target_nfkc
        ):
            return "global"
        if node.type == cs.TS_PY_NONLOCAL_STATEMENT and _py_decl_mentions(
            node, target_nfkc
        ):
            return "nonlocal"
        stack.extend(node.named_children)
    return None


def _py_enclosing_nonlocal_scope(
    scope: Node, target_nfkc: str, local_scopes: set[Node]
) -> Node | None:
    outermost: Node | None = None
    cur = scope.parent
    while cur is not None:
        if (
            _is_scope(cur)
            and cs.RENAME_CLASS_MARKER not in cur.type
            and cur.type not in cs.PY_COMPREHENSION_TYPES
        ):
            outermost = cur
            if cur in local_scopes and _py_scope_declaration(cur, target_nfkc) is None:
                return cur
        cur = cur.parent
    return outermost


def _py_effective_scope(
    owner: Node, target_nfkc: str, local_scopes: set[Node]
) -> Node | None:
    scope = _py_binding_scope(owner)
    if scope is None:
        return None
    decl = _py_scope_declaration(scope, target_nfkc)
    if decl == "global":
        return None
    if decl == "nonlocal":
        return _py_enclosing_nonlocal_scope(scope, target_nfkc, local_scopes)
    return scope


def _shadow(binding: Node, own_module: bool, size: int) -> tuple[int, int] | None:
    """The byte span in which a binding hides the target's bare name. At
    module level in the defining file, or in a `.pyi` stub of it, it is the
    symbol itself, or a rebinding of it; anywhere else it is another symbol
    for the file."""
    if own_module and _scope_around(binding) is None:
        return None
    return _binding_span(binding, size)


def _access(source: bytes, start: int, language: cs.SupportedLanguage) -> _Access:
    # Walked back by hand: slicing the whole prefix per token would make a
    # file that names the symbol often quadratic.
    end = start
    while end > 0 and source[end - 1 : end].isspace():
        end -= 1
    before = source[max(0, end - len(_SCOPE)) : end]
    if before == _SCOPE:
        return _Access.SCOPED
    if before.endswith(_ARROW) and language not in cs.RENAME_ARROW_MEMBER_LANGUAGES:
        return _Access.BARE
    return _Access.MEMBER if before.endswith(_MEMBER) else _Access.BARE


def _receiver_node(token: Node) -> Node | None:
    """The object a member or scoped token is read from."""
    parent = token.parent
    if parent is None or not parent.named_children:
        return None
    owner = parent.named_children[0]
    return None if owner == token else owner


def _span_size(span: tuple[int, int]) -> int:
    return span[1] - span[0]


def _possibly_project(paths: tuple[ModulePath, ...]) -> bool:
    return any(path.kind is PathKind.UNKNOWN for path in paths)


def _reaches(
    paths: tuple[ModulePath, ...], modules: dict[tuple[str, ...], int]
) -> bool:
    return any(
        resolves_to(path, key, length)
        for path in paths
        for key, length in modules.items()
    )


def _last_name(node: Node) -> str:
    """The last name of an object: `util` in `pkg.util`, `Greeter` in
    `a::Greeter`, `super` in `super()`."""
    text = _text(node).removesuffix(cs.EMPTY_PARENS)
    for separator in (*cs.RENAME_MEMBER_ACCESS, cs.SEPARATOR_DOUBLE_COLON):
        text = text.rpartition(separator)[2]
    return text.strip()


def _within(node: Node, marker: str) -> bool:
    ancestor = node.parent
    while ancestor is not None:
        if marker in ancestor.type:
            return True
        ancestor = ancestor.parent
    return False


def _declares(binding: Node, is_owner: Callable[[str], bool]) -> bool:
    """Whether a binding's declaration gives it a class `is_owner` accepts
    as its type, or builds one as its value. A destructured name is a part
    of the value, not the value, so it never qualifies."""
    declared: Node | None = None
    value: Node | None = None
    node = binding
    for _ in range(cs.RENAME_DECLARATION_DEPTH):
        parent = node.parent
        if parent is None or _is_scope(parent):
            break
        if parent.type.endswith(cs.RENAME_WRAPPER_SUFFIXES):
            return False
        declared = declared or _other_field(parent, node, cs.FIELD_TYPE)
        value = (
            value
            or _other_field(parent, node, cs.FIELD_VALUE)
            or _other_field(parent, node, cs.FIELD_RIGHT)
        )
        node = parent
    if declared is not None and is_owner(_type_spelling(declared)):
        return True
    return (
        value is not None
        and (built := _constructed(value)) is not None
        and (is_owner(built))
    )


def _other_field(parent: Node, child: Node, field: str) -> Node | None:
    found = parent.child_by_field_name(field)
    return None if found is None or found == child else found


def _type_spelling(node: Node) -> str:
    # A reference or pointer nests the class under its own `type`; a
    # generic's is the container (`Box<Parse>` is a Box).
    while (inner := node.child_by_field_name(cs.FIELD_TYPE)) is not None:
        node = inner
    return _text(node).strip(cs.RENAME_TYPE_DECORATION)


def _constructed(node: Node) -> str | None:
    """The class an expression builds an object of, as written: `Parse`
    for `Parse(x)`, `new Parse()`, `Parse { .. }` or `Parse::new(x)?`,
    `other.Cache` for `other.Cache()`."""
    while node.type in cs.RENAME_TRANSPARENT_EXPRESSIONS and node.named_children:
        node = node.named_children[0]
    if not any(marker in node.type for marker in cs.RENAME_CONSTRUCTION_MARKERS):
        return None
    for field in _CONSTRUCTOR_FIELDS:
        callee = node.child_by_field_name(field)
        if callee is not None:
            text = _text(callee)
            for suffix in cs.RENAME_CONSTRUCTOR_SUFFIXES:
                text = text.removesuffix(suffix)
            return text.strip()
    return None


def _import_statement(node: Node) -> Node | None:
    """The outermost import statement around a node: the whole of
    `import { Cache } from './cache.js'`, not its specifier."""
    found: Node | None = None
    ancestor: Node | None = node
    while ancestor is not None:
        if any(marker in ancestor.type for marker in cs.RENAME_IMPORT_STATEMENTS):
            found = ancestor
        ancestor = ancestor.parent
    return found


def binding_scope(
    repo_root: Path, path: str, line: int, col: int
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """The (line, col) start and exclusive end of where a statement at
    `line`:`col` (1-based line, byte column) binds its names for a bare use:
    the function around it, or the whole file at module level. None where
    that is a class body, whose names a method's bare uses never see."""
    language = get_language_for_extension(Path(path).suffix)
    parsers, _queries = load_parsers()
    if language is None or (parser := parsers.get(language)) is None:
        return None
    full_path = repo_root / path
    try:
        source = grammar_bytes(full_path.read_bytes(), language, full_path)
    except OSError:
        return None
    root = parser.parse(source).root_node
    point = (line - 1, col)
    scope: Node | None = root.descendant_for_point_range(point, point)
    while scope is not None and not _is_scope(scope):
        scope = scope.parent
    if scope is None:
        return (1, 0), (root.end_point[0] + 2, 0)
    if cs.RENAME_CLASS_MARKER in scope.type:
        return None
    return (
        (scope.start_point[0] + 1, scope.start_point[1]),
        (scope.end_point[0] + 1, scope.end_point[1]),
    )
