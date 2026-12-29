"""Edit algebra op 1: `rename(qn, new_name)` end to end (issue #1532).

A repo-wide rename by text replacement is what agents get wrong: partial
renames, same-named symbols of another language, dynamic sites nobody saw.
The graph knows every site, so a rename is a graph operation:

1. collect the definition's name token, every call, reference and
   construction site (with its `resolution`, issue #1526), every import
   statement binding the symbol (issue #1522) and, for a method on a
   hierarchy, the same for each overriding and overridden method;
2. refuse when a site is ambiguous (`heuristic`, `overload`, `dynamic`)
   unless the caller accepts a single name match (`allow_unique_heuristic`)
   or all guesses (`allow_heuristic`). A graph-known
   site with no rewrite location refuses regardless, it cannot be rewritten
   at all and applying would leave it under the old name. The index misses
   sites too, so the plan is cross-checked against the source: an
   occurrence of the name in code that no site covers refuses the same way
   (issue #2564);
3. rewrite the identifier at every site through the span patcher (issue
   #1529) and the import statements through the import rewriter (issue
   #1530), stage the results in a transaction (issue #1528), verify that
   every patched file still parses (plus any verifier the caller adds, the
   postcondition contract of issue #1531 once it lands) and commit, or
   roll back and report why.

Documentation mentions (`Section` nodes, docstrings) are reported, not
rewritten: prose is not a graph edge.
"""

from __future__ import annotations

import ast
import json
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from .. import cypher_queries as cq
from .. import graph_query
from ..config import load_ignore_patterns
from ..edge_resolution import unique_name
from ..function_registry import TYPE_SPACE_KINDS
from ..go_sources import built_apart, package_clause
from ..language_spec import (
    LANGUAGE_SPECS,
    csharp_namespaced_from_graph,
    csharp_partial_key_from_graph,
    get_language_for_extension,
)
from ..parser_loader import load_parsers
from ..parsers.csharp import utils as csharp_utils
from ..parsers.java import utils as java_utils
from ..parsers.js_ts.overloads import overload_signatures
from ..parsers.py.overloads import overload_stub_names
from ..parsers.utils import go_instantiated_callee
from ..types_defs import PropertyParams, ResultRow
from ..utils import qn_markers
from ..utils.path_utils import (
    base_module_qn,
    declaration_implementations,
    is_eligible_rel_file,
    is_regular_file,
    python_stub_implementations,
    walk_eligible_files,
)
from ..utils.source_encoding import grammar_bytes, python_source_view
from .contract import (
    PostconditionContext,
    PostconditionHooks,
    PostconditionMessages,
    PostconditionOutcome,
    PreparedMeasurement,
    Reingest,
    RewrittenSite,
    Verdict,
    enforce_postcondition,
    has_signature_qn,
    measure,
    rename_expectation,
    rewrite_signature_qn,
    rewrite_signature_qn_from_params,
    verify,
)
from .import_paths import module_key
from .imports import (
    _JS_DECLARATIONS,
    ANY_MODULE,
    ImportRewriter,
    ImportSite,
    SymbolMove,
    _imported,
    _js_destructured_keys,
    _node_text,
)
from .occurrences import (
    Occurrence,
    Target,
    binding_scope,
    declares_target,
    find_occurrences,
)
from .patcher import (
    Patcher,
    PatcherError,
    byte_to_line_col,
    line_col_to_byte,
)
from .pyi_stubs import StubSite, stub_declaration_sites, stub_reexport_sites
from .sites import AMBIGUOUS, Hierarchy, call_node_at, calls_starting_at, hierarchy
from .transaction import (
    EditTransaction,
    StagedTree,
    TransactionConflict,
    VerificationResult,
    load_history,
    undo_transaction,
)

QueryFn = Callable[[str, PropertyParams | None], list[ResultRow]]

_IDENTIFIER_RE = r"(?<![\w])%s(?![\w])"
_ANY_IDENTIFIER_RE = r"[^\W\d]\w*"

# Reserved words a new name may not take, by the definition's language
# (issue #3225); a language not listed is held to the identifier rule only.
_RESERVED_WORDS: dict[cs.SupportedLanguage, frozenset[str]] = {
    cs.SupportedLanguage.PYTHON: cs.PY_RESERVED_WORDS,
    cs.SupportedLanguage.JS: cs.JS_RESERVED_WORDS,
    cs.SupportedLanguage.TS: cs.JS_RESERVED_WORDS,
    cs.SupportedLanguage.TSX: cs.JS_RESERVED_WORDS,
    cs.SupportedLanguage.JAVA: cs.JAVA_RESERVED_WORDS,
    cs.SupportedLanguage.GO: cs.GO_RESERVED_WORDS,
    cs.SupportedLanguage.RUST: cs.RUST_RESERVED_WORDS,
    cs.SupportedLanguage.C: cs.C_RESERVED_WORDS,
    cs.SupportedLanguage.CPP: cs.CPP_RESERVED_WORDS,
    cs.SupportedLanguage.CSHARP: cs.CSHARP_RESERVED_KEYWORDS,
    cs.SupportedLanguage.LUA: cs.LUA_RESERVED_WORDS,
}
# Languages where a method's name is an IdentifierName, which a reserved
# word may be: `class Store { delete() {} }` and `this.delete()` are valid.
_RESERVED_METHOD_NAME_LANGUAGES = frozenset(
    {cs.SupportedLanguage.JS, cs.SupportedLanguage.TS, cs.SupportedLanguage.TSX}
)
# An ES module by its extension alone; any other JS/TS file is one when it
# has a top-level `import` or `export`.
_JS_MODULE_SUFFIXES = frozenset({cs.EXT_MJS, cs.EXT_MTS})
_JS_MODULE_STATEMENTS = frozenset({cs.TS_IMPORT_STATEMENT, cs.TS_EXPORT_STATEMENT})
_JS_GENERATOR_TYPES = frozenset(
    {cs.TS_GENERATOR_FUNCTION_DECLARATION, cs.TS_GENERATOR_FUNCTION}
)
# A token that reads the symbol's value: a plain name, or a shorthand
# property (`{ fetch }`), whose value the rename rewrites.
_JS_VALUE_REFERENCE_TYPES = frozenset(
    {cs.TS_IDENTIFIER, cs.TS_SHORTHAND_PROPERTY_IDENTIFIER}
)
# A script by its extension, whatever its package.json says.
_JS_SCRIPT_SUFFIXES = frozenset({cs.EXT_CJS, cs.EXT_CTS})
# The statements an import site is: `import`, `export ... from` and a
# `require` destructure (`const { fetch } = require("./api")`).
_JS_IMPORTING_STATEMENTS = _JS_MODULE_STATEMENTS | _JS_DECLARATIONS
# The patterns between a destructured binding and its declarator.
_JS_BINDING_PATTERNS = frozenset(
    {
        cs.TS_OBJECT_PATTERN,
        cs.TS_ARRAY_PATTERN,
        cs.TS_PAIR_PATTERN,
        cs.TS_ASSIGNMENT_PATTERN,
        cs.TS_OBJECT_ASSIGNMENT_PATTERN,
    }
)
# The words reserved only in some code, which a use site is checked for.
_JS_CONTEXT_RESERVED_WORDS = cs.JS_STRICT_RESERVED_WORDS | {cs.JS_AWAIT}
# Languages whose identifiers may contain `$` (`$emit`, jQuery's `$`).
_DOLLAR_IDENTIFIER_LANGUAGES = frozenset(
    {
        cs.SupportedLanguage.JS,
        cs.SupportedLanguage.TS,
        cs.SupportedLanguage.TSX,
        cs.SupportedLanguage.JAVA,
        cs.SupportedLanguage.SCALA,
        cs.SupportedLanguage.DART,
    }
)
# Languages whose identifiers are ASCII alone: Lua's lexer reads letters and
# digits as the C locale does, so `数据`, `Größe` and `x٣` do not load.
_ASCII_IDENTIFIER_LANGUAGES = frozenset({cs.SupportedLanguage.LUA})


class _JsFile(NamedTuple):
    root: Node
    source: bytes
    module: bool
    strict: bool

    def token_at(self, line: int, col: int) -> Node | None:
        point = (line - 1, col)
        return self.root.descendant_for_point_range(point, point)

    def statement_at(self, site: ImportSite) -> Node | None:
        """The import, re-export or declaration an import site spans."""
        node = self.root.descendant_for_point_range(
            (site.line - 1, site.col), (site.end_line - 1, site.end_col)
        )
        while node is not None and node.type not in _JS_IMPORTING_STATEMENTS:
            node = node.parent
        return node


def _js_is_member_name(node: Node) -> bool:
    """Whether an identifier is an IdentifierName a reserved word may be:
    a property after `.`, or a key."""
    parent = node.parent
    if parent is None:
        return False
    field = parent.child_by_field_name(cs.FIELD_PROPERTY)
    return field is not None and field == node


def _js_words_at(
    file: _JsFile, token: Node | None, *, binding: bool, is_class: bool
) -> frozenset[str]:
    """The context-dependent words reserved where `token` sits.

    Strict code reserves `let`, `static`, `yield` and the rest wherever the
    file, a class or an enclosing "use strict" body makes it so; a module
    reserves `await`; the nearest enclosing function reserves `await` when
    async and `yield` when a generator. A binding's own function is not its
    enclosing one: `async function await() {}` binds outside its body.
    """
    holder = token.parent if token is not None else None
    words = _js_function_words(holder, binding=binding)
    if _js_binds_lexically(holder, binding=binding):
        words.add("let")
    if _js_is_strict_at(file, holder, is_class=is_class):
        words |= cs.JS_STRICT_RESERVED_WORDS
        if binding:
            # Strict code may read `eval` and `arguments` but bind neither.
            words |= cs.JS_STRICT_RESTRICTED_BINDINGS
    if file.module:
        words.add(cs.JS_AWAIT)
    return frozenset(words)


def _js_is_strict_at(file: _JsFile, holder: Node | None, *, is_class: bool) -> bool:
    """Whether the file, a class or an enclosing "use strict" body makes
    the code at `holder` strict."""
    strict = file.strict or is_class
    current = holder
    while current is not None:
        if current.type == cs.TS_CLASS_BODY:
            strict = True
        elif current.type in cs.JS_TS_FUNCTION_NODES:
            body = current.child_by_field_name(cs.FIELD_BODY)
            if body is not None and _js_opens_with_use_strict(body, file.source):
                strict = True
        current = current.parent
    return strict


def _js_function_words(holder: Node | None, *, binding: bool) -> set[str]:
    """The words the nearest enclosing function reserves at `holder`:
    `await` when async, `yield` when a generator."""
    words: set[str] = set()
    # A binding's own function is not its enclosing one: `async function
    # await() {}` binds outside its body, so the search starts above it.
    enclosing = holder.parent if binding and holder is not None else holder
    while enclosing is not None and enclosing.type not in cs.JS_TS_FUNCTION_NODES:
        enclosing = enclosing.parent
    if enclosing is not None:
        keywords = {child.type for child in enclosing.children}
        if cs.TS_JS_ASYNC_KEYWORD in keywords:
            words.add(cs.JS_AWAIT)
        if enclosing.type in _JS_GENERATOR_TYPES or "*" in keywords:
            words.add("yield")
    return words


def _js_binds_lexically(holder: Node | None, *, binding: bool) -> bool:
    """Whether a binding at `holder` is declared by `let` or `const`, which
    may not bind `let`."""
    declarator = holder if binding else None
    # `const { fetch } = ...` binds in a pattern inside the declarator.
    while declarator is not None and declarator.type in _JS_BINDING_PATTERNS:
        declarator = declarator.parent
    return (
        declarator is not None
        and declarator.parent is not None
        and declarator.parent.type == cs.TS_LEXICAL_DECLARATION
    )


def _js_has_module_syntax(root: Node) -> bool:
    """Whether the file holds syntax only a module parses, by which Node
    loads an untyped `.js` file as one: an `await` outside any function, or
    `import.meta` anywhere, a function body included."""
    stack = [(child, False) for child in root.children]
    while stack:
        node, nested = stack.pop()
        if (
            node.type == cs.TS_META_PROPERTY
            and node.child_count
            and node.children[0].type == cs.TS_JS_IMPORT_META_KEYWORD
        ):
            return True
        if node.type == cs.TS_JS_AWAIT_EXPRESSION and not nested:
            return True
        nested = (
            nested
            or node.type in cs.JS_TS_FUNCTION_NODES
            or node.type == cs.TS_CLASS_BODY
        )
        stack.extend((child, nested) for child in node.children)
    return False


def _js_destructured_local(statement: Node, name: str) -> Node | None:
    """The local a destructure (`const { fetch } = require("./api")`) binds
    the export `name` to under that same name, or None."""
    if statement.type not in _JS_DECLARATIONS:
        return None
    for declarator in statement.named_children:
        pattern = declarator.child_by_field_name(cs.FIELD_NAME)
        if pattern is None or pattern.type != cs.TS_OBJECT_PATTERN:
            continue
        for key, local, _shorthand in _js_destructured_keys(pattern):
            if _node_text(key) == name == _node_text(local):
                return local
    return None


def _js_import_reserves(
    file: _JsFile, site: ImportSite, old_name: str, new_name: str
) -> bool:
    """Whether `new_name` is reserved where an unaliased import site binds
    the symbol under `old_name`."""
    statement = file.statement_at(site)
    if (
        statement is not None
        and statement.type == cs.TS_EXPORT_STATEMENT
        and statement.child_by_field_name(cs.FIELD_SOURCE) is not None
    ):
        # `export { await } from "./api"` is valid: an export name
        # may be any IdentifierName when it forwards one.
        return False
    # A destructure's words depend on its declaration (`let` in a
    # `const` one) and the function it sits in.
    token = (
        _js_destructured_local(statement, old_name) if statement is not None else None
    )
    return new_name in _js_words_at(file, token, binding=True, is_class=False)


def _js_opens_with_use_strict(scope: Node, source: bytes) -> bool:
    """Whether a program or function body's directive prologue, the string
    statements that open it, holds `'use strict'`."""
    for statement in scope.named_children:
        # A `#!` line opens a script before its prologue, like a comment.
        if statement.type in (cs.TS_COMMENT, "hash_bang_line"):
            continue
        values = [c for c in statement.named_children if c.type != cs.TS_COMMENT]
        if (
            statement.type != cs.TS_EXPRESSION_STATEMENT
            or len(values) != 1
            or values[0].type != cs.TS_STRING
        ):
            return False
        text = source[values[0].start_byte : values[0].end_byte]
        if text.decode(cs.ENCODING_UTF8, errors="replace") in (
            cs.JS_USE_STRICT_DIRECTIVES
        ):
            return True
    return False


def _is_go_identifier(name: str) -> bool:
    # Go's letters are `_` and Unicode category L, its digits category Nd
    # alone; `isidentifier` also admits `a·b`, a letter number (`Ⅻ`) and a
    # combining mark.
    return bool(name) and all(
        char == cs.CHAR_UNDERSCORE
        or unicodedata.category(char).startswith("L")
        or (index and unicodedata.category(char) == "Nd")
        for index, char in enumerate(name)
    )


def _is_spelled_for(language: cs.SupportedLanguage | None, name: str) -> bool:
    """Whether `name` is an identifier of the definition's language.

    Python's rule (`isidentifier`) is the base: JS/TS also take `$`, a
    ZWNJ/ZWJ after the first character and the few ID_Start characters
    XID leaves out (`aͺ`), Scala, Dart and Java `$`. Go is
    held to its letters and digits as well, Lua to ASCII. A name another
    language's own rule takes beyond these (`aͺ` in Go, `€total` in Java)
    is one its tree-sitter grammar refuses too, so the rewrite could not be
    checked.
    """
    spelled = (
        name.replace("$", "_") if language in _DOLLAR_IDENTIFIER_LANGUAGES else name
    )
    if language in _RESERVED_METHOD_NAME_LANGUAGES and spelled:
        # Each ID-only character is an ID_Start, so `_` stands in for it.
        spelled = "".join(
            cs.CHAR_UNDERSCORE if c in cs.JS_ID_ONLY_CHARACTERS else c for c in spelled
        )
        spelled = spelled[0] + "".join(
            c for c in spelled[1:] if c not in cs.JS_IDENTIFIER_JOINERS
        )
    return (
        spelled.isidentifier()
        and (language not in _ASCII_IDENTIFIER_LANGUAGES or name.isascii())
        and (language != cs.SupportedLanguage.GO or _is_go_identifier(name))
    )


_STRUCTURAL = "structural"
_SITELESS = "siteless"
# A pytest fixture's consumer, which requests it by a name of its own: the
# parameter it is passed in, or a string in a mark.
_FIXTURE_REQUEST = "fixture request"
# A call site whose recorded position no longer holds a call: the source
# changed after indexing, so the site must be refused, not guessed at.
_STALE_CALL = (-1, -1)
# A same-named link of a fluent chain the index has no row for.
_CHAIN = "chain"
# An occurrence of the name in code that no graph site accounts for (#2564).
_UNPLANNED = "unplanned"
# One that may not even be the symbol: a method call through an object the
# source does not show to be of its class. `allow_heuristic` never rewrites it.
_RECEIVER_UNKNOWN = "receiver_unknown"
# A file and the (line, col) start and exclusive end of a statement in it.
_Span = tuple[str, tuple[int, int], tuple[int, int]]
_MEMBER_NAME_TYPES = frozenset(
    {cs.TS_IDENTIFIER, cs.TS_PROPERTY_IDENTIFIER, "field_identifier"}
)
# A Python `__name__` method is called by the interpreter (`str()`, `with`,
# `len()`), never by a site the graph records.
_PY_PROTOCOL_NAME = re.compile(r"__\w+__")
# The module-level functions the interpreter calls by name (PEP 562); any
# other module-level `__name__` function or class is an ordinary name.
_PY_MODULE_HOOKS = frozenset({"__getattr__", "__dir__"})
# `@Override` / `@java.lang.Override` (Java, Kotlin, Scala, Dart `@override`)
# and the `override` modifier (Kotlin, C#, TypeScript, Swift).
_OVERRIDE_MARKER = "override"


# The same shapes `ImportRewriter.rename_in_all` rewrites. Kept identical so
# the restoration check and the rewrite cannot disagree about what an
# `__all__` entry is (Greptile, PR #1547).
_ALL_BLOCK = cs.PY_DUNDER_ALL_BLOCK_PATTERN
_ALL_ENTRY = cs.PY_DUNDER_ALL_ENTRY_PATTERN

# How far a parenthesised import is followed looking for its closing bracket.
# Bounded so a file with an unbalanced paren cannot make this walk the rest of
# the file; a real import list is far shorter than this.
#
# No test pins the bound, and removing it reddens nothing: on well-formed
# input the loop stops at the closing bracket either way, so the cap only
# changes behaviour on a file that does not parse as Python at all. It is
# defensive, not load-bearing -- do not read the suite's greenness as evidence
# that it works.
_MAX_IMPORT_LINES = 200

# The labels of TypeScript's type-only declarations, which may share their
# qualified name with a value (issue #2520).
_TYPE_SPACE_LABELS = frozenset(str(kind) for kind in TYPE_SPACE_KINDS)
_TS_LANGUAGES = frozenset({cs.SupportedLanguage.TS, cs.SupportedLanguage.TSX})


class RenameSite(NamedTuple):
    """One place the old name is written and must become the new one."""

    kind: str  # definition | decorator | call | reference | import
    path: str
    line: int
    col: int
    owner: str  # the qualified name the site belongs to
    resolution: str | None
    candidates: int | None = None
    heuristic_kind: str | None = None

    @property
    def is_unique_name(self) -> bool:
        return unique_name(self.resolution, self.candidates, self.heuristic_kind)


class RenameRefused(ValueError):
    """The rename would rewrite through a guess; nothing was changed."""

    def __init__(
        self,
        message: str,
        ambiguous: list[RenameSite],
        unlocatable: list[str],
        unplanned: list[RenameSite] | None = None,
    ) -> None:
        super().__init__(message)
        self.ambiguous = ambiguous
        self.unlocatable = unlocatable
        self.unplanned = unplanned or []


class RenameReport(NamedTuple):
    qualified_name: str
    old_name: str
    new_name: str
    applied: bool
    transaction_id: str
    files: tuple[str, ...]
    sites: tuple[RenameSite, ...]
    ambiguous: tuple[RenameSite, ...]
    unlocatable: tuple[str, ...]
    doc_mentions: tuple[str, ...]
    hierarchy: tuple[str, ...]
    diff: str
    message: str
    verdict: Verdict | None = None
    # True when a rollback re-ingest failed after the files were restored:
    # the graph may hold a partial picture and must be rebuilt.
    graph_incomplete: bool = False
    undone: bool | None = None
    # Occurrences of the old name the graph has no site for, rewritten as
    # guessed sites under `allow_heuristic` (issue #2564).
    unplanned: tuple[RenameSite, ...] = ()
    # The graph's own symbols for the target's declaration in a `.d.ts`
    # beside its module (`proj.src.util.d.ts.helper`), renamed with it
    # through `unplanned`.
    companions: tuple[str, ...] = ()


# --- site collection -----------------------------------------------------------


def renamed_qualified_name(member: str, new_name: str) -> str:
    # Java and C# method names end in their parameter types, `greet(String)`,
    # and a type may be dotted itself (`put(Map.Entry)`). Only the name before
    # the signature changes; dropping the signature made the contract expect a
    # name the graph never has, so every such rename was undone.
    # A property's setter is registered as `balance@10`, after its getter.
    # The rename moves no line, so the marker stays: dropping it made the
    # contract expect the getter's name for the setter (issue #2667).
    natural = qn_markers.strip_dup_marker(member)
    marker = member[len(natural) :]
    start = _signature_start(natural)
    head, signature = (
        (natural[:start], natural[start:]) if start >= 0 else (natural, "")
    )
    dot = head.rfind(cs.SEPARATOR_DOT)
    colon = head.rfind(cs.LUA_METHOD_SEPARATOR)
    cut = max(dot, colon)
    if cut < 0:
        return f"{new_name}{signature}{marker}"
    sep = cs.LUA_METHOD_SEPARATOR if colon > dot else cs.SEPARATOR_DOT
    return f"{head[:cut]}{sep}{new_name}{signature}{marker}"


def _marker_order(qn: str) -> tuple[int, int]:
    # Registration order of same-named definitions: the unmarked one came
    # first, the others by the line their `@line` marker names.
    marker = qn[len(qn_markers.strip_dup_marker(qn)) :]
    line = marker[len(cs.DUP_QN_MARKER) :].split(cs.DUP_QN_COLUMN_MARKER, 1)[0]
    return (1, int(line)) if line.isdigit() else (0, 0)


def reindexed_names(
    members: Iterable[str], new_name: str | None = None
) -> list[tuple[str, str]]:
    """Each member with the name a re-index gives it once its group of
    same-named definitions of one owner is all that holds the name: the
    first takes the plain name, the others keep their markers.

    A plain `def` before a property's accessors held the plain name, so the
    renamed getter loses its marker; one that keeps the old name after the
    accessors are renamed away takes the plain name back (bot review on PR
    #2725). `new_name` None keeps each member's own name.
    """
    groups: dict[str, list[str]] = {}
    for member in members:
        groups.setdefault(qn_markers.natural_qn(member), []).append(member)

    def renamed(member: str) -> str:
        return member if new_name is None else renamed_qualified_name(member, new_name)

    out: list[tuple[str, str]] = []
    for natural, group in groups.items():
        ordered = sorted(group, key=_marker_order)
        out.append((ordered[0], renamed(natural)))
        out += [(member, renamed(member)) for member in ordered[1:]]
    return out


def _text_or_none(node: Node | None) -> str | None:
    if node is None or node.text is None:
        return None
    return node.text.decode(cs.ENCODING_UTF8, errors="replace")


def _lang_root(language: cs.SupportedLanguage, source: bytes) -> Node | None:
    parser = load_parsers()[0].get(language)
    return None if parser is None else parser.parse(source).root_node


def _python_root(source: bytes) -> Node | None:
    return _lang_root(cs.SupportedLanguage.PYTHON, source)


def _marker_col(qn: str) -> int | None:
    marker = qn[len(qn_markers.strip_dup_marker(qn)) :]
    if cs.DUP_QN_COLUMN_MARKER not in marker:
        return None
    col = marker.split(cs.DUP_QN_COLUMN_MARKER, 1)[1]
    return int(col) if col.isdigit() else None


def _js_ts_method_first_pos(node: Node) -> tuple[int, int]:
    first = (node.start_point[0] + 1, node.start_point[1])
    sibling = node.prev_named_sibling
    while sibling is not None and sibling.type == cs.TS_DECORATOR:
        first = (sibling.start_point[0] + 1, sibling.start_point[1])
        sibling = sibling.prev_named_sibling
    return first


def _js_ts_method_first_line(node: Node) -> int:
    return _js_ts_method_first_pos(node)[0]


def _js_ts_method_matches_col(node: Node, col: int) -> bool:
    if node.start_point[1] == col or _js_ts_method_first_pos(node)[1] == col:
        return True
    name_node = node.child_by_field_name(cs.FIELD_NAME)
    return name_node is not None and name_node.start_point[1] == col


def _js_ts_method_kind_and_static(node: Node) -> tuple[str | None, bool]:
    kind: str | None = None
    is_static = False
    for child in node.children:
        if child.is_named:
            continue
        if child.type in (cs.TS_GET_ACCESSOR_KEYWORD, cs.TS_SET_ACCESSOR_KEYWORD):
            kind = child.type
        elif child.type == cs.TS_STATIC:
            is_static = True
    return kind, is_static


def _js_ts_accessor_info(
    root: Node | None,
    start_line: int,
    name: str,
    col: int | None = None,
) -> tuple[str | None, bool]:
    """`(kind, is_static)` of the JS/TS `method_definition` named `name` at `start_line`."""
    matches: list[Node] = []
    stack: list[Node] = [root] if root is not None else []
    while stack:
        node = stack.pop()
        if (
            node.type == cs.TS_METHOD_DEFINITION
            and _text_or_none(node.child_by_field_name(cs.FIELD_NAME)) == name
            and _js_ts_method_first_line(node) <= start_line <= node.start_point[0] + 1
        ):
            matches.append(node)
        if node.start_point[0] < start_line <= node.end_point[0] + 1 or (
            node.type in (cs.TS_CLASS_BODY, cs.TS_PROGRAM)
            and node.start_point[0] <= start_line <= node.end_point[0] + 1
        ):
            stack.extend(reversed(node.children))
    if not matches:
        return None, False
    chosen = matches[0]
    if col is not None and len(matches) > 1:
        chosen = next(
            (m for m in matches if _js_ts_method_matches_col(m, col)),
            matches[0],
        )
    return _js_ts_method_kind_and_static(chosen)


def _def_line(definition: graph_query.DefinitionRow) -> int:
    """The line of a definition's own `def`.

    `start_line` opens at the first decorator, as `inspect.getsource` does,
    wherever the graph records one; `_decorators` finds the `def` by its
    own line, so a decorated getter read from `start_line` found none and
    its setter was left out of the rename.
    """
    return definition["name_line"] or definition["start_line"] or 1


def _decorators(root: Node | None, start_line: int, name: str) -> list[Node]:
    """The decorator expressions of the Python `def name` on `start_line`."""
    stack: list[Node] = [root] if root is not None else []
    while stack:
        node = stack.pop()
        if not node.start_point[0] < start_line <= node.end_point[0] + 1:
            continue
        if (
            node.type == cs.TS_PY_FUNCTION_DEFINITION
            and node.start_point[0] + 1 == start_line
            and _text_or_none(node.child_by_field_name(cs.FIELD_NAME)) == name
        ):
            decorated = node.parent
            if decorated is None or decorated.type != cs.TS_PY_DECORATED_DEFINITION:
                return []
            return [
                decorator.named_children[0]
                for decorator in decorated.children
                if decorator.type == cs.TS_PY_DECORATOR and decorator.named_children
            ]
        stack.extend(node.children)
    return []


def _accessor_tokens(decorators: list[Node], name: str) -> list[tuple[int, int]]:
    """(line, col) of `name` in each `@name.setter`, `@name.getter` or
    `@name.deleter` among `decorators`.

    The decorator names the property the `def` adds an accessor to, so it is
    as much a site of the name as the `def` itself.
    """
    tokens: list[tuple[int, int]] = []
    for expression in decorators:
        if expression.type != cs.TS_PY_ATTRIBUTE:
            continue
        owner = expression.child_by_field_name(cs.FIELD_OBJECT)
        accessor = expression.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)
        if (
            owner is not None
            and owner.type == cs.TS_PY_IDENTIFIER
            and _text_or_none(owner) == name
            and _text_or_none(accessor) in cs.PY_PROPERTY_ACCESSOR_ATTRS
        ):
            tokens.append((owner.start_point[0] + 1, owner.start_point[1]))
    return tokens


def _names_fixture(decorators: list[Node]) -> bool:
    """Whether a fixture's decorator names it (`fixture(name="store")`), so
    that no consumer requests it by the function's own name.

    Another decorator can take a `name` as well. A lone one is the fixture's
    whatever it was imported as; among several only pytest's own names count,
    so an alias there refuses the rename instead of missing the consumers.
    """
    return any(
        _text_or_none(argument.child_by_field_name(cs.FIELD_NAME)) == cs.FIELD_NAME
        for expression in decorators
        if (arguments := expression.child_by_field_name(cs.FIELD_ARGUMENTS)) is not None
        and (len(decorators) == 1 or _is_fixture_call(expression))
        for argument in arguments.named_children
        if argument.type == cs.TS_PY_KEYWORD_ARGUMENT
    )


def _is_fixture_call(expression: Node) -> bool:
    callee = expression.child_by_field_name(cs.TS_FIELD_FUNCTION)
    return _text_or_none(callee) in cs.PYTEST_FIXTURE_DECORATORS


def _signature_start(member: str) -> int:
    """Where `member`'s trailing parameter signature opens, or -1 if it has none.

    The signature is the group closing the name, and it is glued to that
    name. A Next.js route-group directory, `p.app.(auth).page.helper`, also
    puts parentheses in the path, but as a dotted segment of its own, so the
    first `(` is not where a signature starts."""
    if not member.endswith(cs.CHAR_PAREN_CLOSE):
        return -1
    depth = 0
    for index in range(len(member) - 1, -1, -1):
        char = member[index]
        if char == cs.CHAR_PAREN_CLOSE:
            depth += 1
        elif char == cs.CHAR_PAREN_OPEN:
            depth -= 1
            if depth == 0:
                glued = index > 0 and member[index - 1] != cs.SEPARATOR_DOT
                return index if glued else -1
    return -1


def _hierarchy(
    fetch_all: QueryFn,
    project: str,
    qn: str,
    repo_root: Path | None = None,
    linked: Callable[[str], list[str]] | None = None,
) -> Hierarchy:
    """`qn`, every other part of the C# partial type `qn` is a part of, and
    every method `qn` overrides or is overridden by, transitively, with the
    members only a guessed OVERRIDES edge reaches. `linked` names the members
    each one certainly joins besides (a Python property's other accessors)."""
    parts = _csharp_partial_parts(fetch_all, project, qn)
    found = hierarchy(
        fetch_all,
        project,
        qn,
        lambda member: (
            (
                _go_build_variants(fetch_all, project, member, repo_root)
                if repo_root is not None
                else []
            )
            + (linked(member) if linked is not None else [])
        ),
    )
    members = list(dict.fromkeys([qn, *parts, *found.members]))
    return Hierarchy(members, found.guessed - set(parts))


def _go_build_variants(
    fetch_all: QueryFn, project: str, qn: str, repo_root: Path
) -> list[str]:
    """The other builds' declarations of Go method or function `qn`.

    A package declares a name once per build (`func (T) M()` in `t_linux.go`
    and in `t_windows.go`, `M()` in `i_linux.go`'s and `i_windows.go`'s
    `I`), and a caller every build compiles calls each build's. Renaming
    one left the others, and the builds holding them no longer compiled
    (#3360 review). A variant is a Go declaration of the same kind and name
    (a method of the same-named receiver, or a function) in the same
    package: its directory and `package` clause (`p_test` beside `p` is
    another), seen from the same files (a `_test.go` file's from test files
    alone), in a file no build compiles with `qn`'s. A Python `helper`
    beside a Go one, another package's, or a twin a build could compile
    together with it (which would not compile) is none."""
    definition = graph_query.definition(fetch_all, project, qn, None)
    path, name, label = definition["path"], definition["name"], definition["label"]
    if (
        not path
        or not name
        or label not in (cs.NodeLabel.METHOD, cs.NodeLabel.FUNCTION)
        or not _is_go_path(path)
    ):
        return []
    place = _go_declaration_place(repo_root, path, qn, label)
    if place is None:
        return []
    return sorted(
        other
        for symbol in graph_query.resolve(fetch_all, project, name)
        if (other := symbol["qualified_name"]) != qn
        and symbol["label"] == label
        and (other_path := symbol["path"])
        and other_path != path
        and _is_go_path(other_path)
        and _go_declaration_place(repo_root, other_path, other, label) == place
        and built_apart(repo_root, path, other_path)
    )


def _go_implementers_unknown(
    fetch_all: QueryFn, project: str, members: list[str]
) -> tuple[str, str, str] | None:
    """A Go interface whose implementers cgr cannot tell that declares the
    name the Go methods among `members` share, where they could satisfy it,
    as (interface, why, name); None when there is none.

    Such an interface gets no IMPLEMENTS or OVERRIDES edge by name (#3360),
    so the hierarchy cannot show what renaming the name must take along:
    renaming one of its implementations leaves it and any other behind, and
    renaming its own method leaves every implementation. Any type, in any
    package, may satisfy it through an exported name; an unexported one only
    in the interface's own package, which shares its directory."""
    definitions = [
        graph_query.definition(fetch_all, project, member, None) for member in members
    ]
    methods = [
        found
        for found in definitions
        if found["label"] == cs.NodeLabel.METHOD
        and found["path"]
        and _is_go_path(found["path"])
    ]
    name = methods[0]["name"] if methods else None
    if not name:
        return None
    directories = {PurePosixPath(str(found["path"])).parent for found in methods}
    owns = graph_query._owner_check(fetch_all, project)
    rows = fetch_all(
        cq.CYPHER_GRAPH_GO_IMPLEMENTERS_UNKNOWN,
        {cs.KEY_PROJECT_PREFIX: f"{project}{cs.SEPARATOR_DOT}", cs.KEY_NAME: name},
    )
    for row in sorted(rows, key=lambda row: str(row.get(cs.KEY_QUALIFIED_NAME))):
        interface = str(row.get(cs.KEY_QUALIFIED_NAME) or "")
        directory = PurePosixPath(str(row.get(cs.KEY_PATH) or "")).parent
        if owns(interface) and (name[:1].isupper() or directory in directories):
            return interface, str(row.get(cs.KEY_IMPLEMENTERS_UNKNOWN) or ""), name
    return None


def _is_go_path(path: str) -> bool:
    return get_language_for_extension(Path(path).suffix) == cs.SupportedLanguage.GO


def _go_declaration_place(
    repo_root: Path, path: str, qn: str, label: str
) -> tuple[str, str] | None:
    # The files that see it (its package, `dir:clause`, or that package's
    # test files) and the name of its receiver type (a method's) or "" (a
    # function's). None when its `package` clause cannot be read.
    clause = package_clause(repo_root / path)
    if clause is None:
        return None
    owner = (
        qn_markers.natural_qn(qn)
        .rpartition(cs.SEPARATOR_DOT)[0]
        .rpartition(cs.SEPARATOR_DOT)[2]
        if label == cs.NodeLabel.METHOD
        else ""
    )
    package = _go_package_key(path, clause)
    # `go build` compiles no `_test.go` file, so what one declares is seen
    # from the package's test files alone.
    in_test = PurePosixPath(path).stem.endswith(cs.GO_TEST_FILE_SUFFIX)
    return f"{package}{cs.GO_TEST_SCOPE_SUFFIX}" if in_test else package, owner


def _go_package_key(path: str, clause: str | None) -> str:
    """`dir:clause` for the Go file at `path`: a package is its directory and
    `package` clause together, so `p` and its external test package `p_test`
    in one directory stay apart."""
    directory = PurePosixPath(path).parent.as_posix()
    return f"{directory}{cs.CHAR_COLON}{clause or ''}"


def _csharp_partial_parts(fetch_all: QueryFn, project: str, qn: str) -> list[str]:
    """The other parts of the C# `partial` type `qn`; [] for anything else.

    Each file declaring a partial type holds its own node, joined into one
    type only while parsing, so renaming the part asked for alone left
    `partial class Order` in the other files as a second type holding the
    rest of the members, and the build broke (issue #2469). The parts are
    the ones parsing groups: declared `partial`, of one kind and name, in one
    directory under one namespace-qualified name.
    """
    definition = graph_query.definition(fetch_all, project, qn, None)
    path, name, label = definition["path"], definition["name"], definition["label"]
    if (
        not path
        or not name
        or label not in cs.CSHARP_PARTIAL_TYPE_LABELS
        or get_language_for_extension(Path(path).suffix) != cs.SupportedLanguage.CSHARP
    ):
        return []
    owns = graph_query._owner_check(fetch_all, project)
    rows = fetch_all(
        cs.CYPHER_SAME_NAMED_CSHARP_TYPES,
        {cs.KEY_PROJECT_PREFIX: f"{project}{cs.SEPARATOR_DOT}", cs.KEY_NAME: name},
    )
    # `Box` and `Box<T>` are two types (issue #2579): the key spells the
    # arity, so a partial twin of another arity is not one of the parts.
    arity = next(
        (_generic_arity(row) for row in rows if row.get(cs.KEY_QUALIFIED_NAME) == qn),
        0,
    )
    key = csharp_partial_key_from_graph(qn, path, project, arity)
    parts = {
        part
        for row in rows
        if isinstance(part := row.get(cs.KEY_QUALIFIED_NAME), str)
        and isinstance(part_path := row.get(cs.KEY_PATH), str)
        and isinstance(modifiers := row.get(cs.KEY_MODIFIERS), list)
        and cs.TS_CSHARP_MODIFIER_PARTIAL in modifiers
        and row.get(cs.KEY_LABEL) == label
        and owns(part)
        and csharp_partial_key_from_graph(part, part_path, project, _generic_arity(row))
        == key
    }
    # `qn` is among them only when it is declared `partial` itself; a type
    # that is not has no other parts, whatever shares its name.
    if key is None or qn not in parts:
        return []
    return sorted(parts - {qn})


def _generic_arity(row: ResultRow) -> int:
    """A C# type row's stored generic arity; 0 for a non-generic type."""
    arity = row.get(cs.KEY_GENERIC_ARITY)
    return arity if isinstance(arity, int) else 0


def _nodes_in_span(root: Node, start_line: int, end_line: int) -> Iterator[Node]:
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.end_point[0] + 1 < start_line or node.start_point[0] + 1 > end_line:
            continue
        yield node
        stack.extend(node.children)


def _spelling(node: Node | None, name: str, start_line: int) -> Node | None:
    """`node` when it spells `name` and starts inside the span, else None."""
    if (
        node is not None
        and node.text is not None
        and node.text.decode(cs.ENCODING_UTF8, errors="replace") == name
        and node.start_point[0] + 1 >= start_line
    ):
        return node
    return None


def _declared_name(node: Node) -> Node | None:
    """The name token of a definition that has no `name` field (issue #2768).

    C and C++ name a function as the `declarator` of its `function_declarator`
    (under any pointer or reference wrapper), a Lua `function M.f` names it as
    the last `field` of an index expression whose whole text is `M.f`, and a
    JS/TS object literal names a function value with the pair's `key`.
    """
    match node.type:
        case cs.TS_CPP_FUNCTION_DECLARATOR:
            return node.child_by_field_name(cs.FIELD_DECLARATOR)
        case cs.TS_PAIR:
            value = node.child_by_field_name(cs.FIELD_VALUE)
            if value is not None and value.type in cs.JS_PAIR_FUNCTION_VALUE_TYPES:
                return node.child_by_field_name(cs.FIELD_KEY)
            return None
    named = node.child_by_field_name(cs.FIELD_NAME)
    if named is not None:
        if named.type == cs.TS_DOT_INDEX_EXPRESSION:
            return named.child_by_field_name(cs.FIELD_FIELD)
        if named.type == cs.TS_LUA_METHOD_INDEX_EXPRESSION:
            return named.child_by_field_name(cs.TS_LUA_FIELD_METHOD)
    return None


def _pair_key_of(
    nodes: list[Node], start_line: int, end_line: int, name: str
) -> Node | None:
    """The key of the object pair whose function value is the definition
    spanning exactly `start_line`..`end_line`, when it spells `name`."""
    for node in nodes:
        parent = node.parent
        if (
            node.type in cs.JS_PAIR_FUNCTION_VALUE_TYPES
            and node.start_point[0] + 1 == start_line
            and node.end_point[0] + 1 == end_line
            and parent is not None
            and parent.type == cs.TS_PAIR
            and parent.child_by_field_name(cs.FIELD_VALUE) == node
        ):
            key = parent.child_by_field_name(cs.FIELD_KEY)
            if (
                key is not None
                and key.text is not None
                and key.text.decode(cs.ENCODING_UTF8, errors="replace") == name
            ):
                return key
    return None


def _definition_name_node(
    nodes: list[Node], start_line: int, end_line: int, name: str
) -> Node | None:
    """The name token among `nodes` that a definition spells: an object
    pair's key, else a `name` field (unwrapping compound names like Lua
    `Account:fmt` or `M.f` before searching nested body declarations)."""
    if (key := _pair_key_of(nodes, start_line, end_line, name)) is not None:
        return key
    for node in nodes:
        if (
            named := _spelling(
                node.child_by_field_name(cs.FIELD_NAME), name, start_line
            )
            or _spelling(_declared_name(node), name, start_line)
        ) is not None:
            return named
    return None


def _anchored_declarator_name(
    anchored: list[Node], name: str, start_line: int
) -> Node | None:
    """The name token in the declarator of a definition starting exactly
    where the graph says it does, through any pointer or reference wrapper:
    a `name` field (`Widget::size`) or a function declarator's own name."""
    for definition in anchored:
        declarator = definition.child_by_field_name(cs.FIELD_DECLARATOR)
        if declarator is None:
            continue
        header = list(
            _nodes_in_span(declarator, start_line, declarator.end_point[0] + 1)
        )
        tokens = [
            token
            for node in header
            if (
                token := _spelling(
                    node.child_by_field_name(cs.FIELD_NAME), name, start_line
                )
                or _spelling(_declared_name(node), name, start_line)
            )
            is not None
        ]
        if tokens:
            return min(tokens, key=lambda token: token.start_byte)
    return None


def _tree_name_token(
    root: Node,
    start_line: int,
    end_line: int,
    name: str,
    start_col: int | None,
) -> Node | None:
    """The definition's own name token in the parsed tree, inside its span."""
    in_span = list(_nodes_in_span(root, start_line, end_line))
    anchored = [
        node
        for node in in_span
        if start_col is not None and node.start_point == (start_line - 1, start_col)
    ]
    if anchored and (
        token := _definition_name_node(anchored, start_line, end_line, name)
    ):
        return token
    # A C/C++ definition names itself in its declarator: read the anchored
    # one's before the rest of the line, where a prototype or another
    # namespace's definition can spell the name first (bot reviews on PR
    # #2895).
    if (token := _anchored_declarator_name(anchored, name, start_line)) is not None:
        return token
    # A function that is a JS/TS object pair's value is the property its
    # key names: the key comes first, though the value may start on the
    # next line (outside the span) or spell the name itself, or declare
    # a same-named function inside (bot review on PR #2895).
    if (key := _pair_key_of(in_span, start_line, end_line, name)) is not None:
        return key
    for node in in_span:
        named = _spelling(node.child_by_field_name(cs.FIELD_NAME), name, start_line)
        if named is not None:
            return named
    # Only when no `name` field spells it, so every shape located before
    # is located exactly as before. Earliest in the source, because the
    # header comes before anything in the body that could spell it too.
    declared = [
        token
        for node in in_span
        if (token := _spelling(_declared_name(node), name, start_line)) is not None
    ]
    if declared:
        return min(declared, key=lambda token: token.start_byte)
    return None


def _name_token(
    source: bytes,
    language: cs.SupportedLanguage | None,
    start_line: int,
    end_line: int,
    name: str,
    start_col: int | None = None,
) -> tuple[int, int] | None:
    """(line, col) of the definition's own name identifier inside its span.

    `start_col` is where the definition starts on `start_line`: two can share
    a line span (`function foo() {}` and `{ foo: () => 1 }` on one line), so
    the nodes starting exactly there are asked first (bot review on PR
    #2895)."""
    parser = None
    if language is not None:
        parsers, _queries = load_parsers()
        parser = parsers.get(language)
    if parser is not None:
        token = _tree_name_token(
            parser.parse(source).root_node, start_line, end_line, name, start_col
        )
        if token is None:
            return None
        return token.start_point[0] + 1, token.start_point[1]
    # No grammar: the first whole-word occurrence inside the span.
    text = source.decode(cs.ENCODING_UTF8, errors="replace")
    lines = text.split("\n")
    for number in range(start_line, min(end_line, len(lines)) + 1):
        match = re.search(_IDENTIFIER_RE % re.escape(name), lines[number - 1])
        if match:
            return number, len(
                lines[number - 1][: match.start()].encode(cs.ENCODING_UTF8)
            )
    return None


def _callee_span(
    source: bytes,
    language: cs.SupportedLanguage | None,
    line: int,
    col: int,
    end_line: int | None = None,
    end_col: int | None = None,
) -> tuple[int, int] | None:
    """Byte span of the callee expression of the site's call at (line, col).

    `helper(helper(1))` and `helper(2).upper()` both start at the same point
    as an inner call, and so do both links of `obj.helper(1).helper(2)`: the
    site's call is the one ending where the graph recorded the site's end,
    or, without a recorded end, the outermost one.
    """
    if language is None:
        return None
    parsers, _queries = load_parsers()
    parser = parsers.get(language)
    if parser is None:
        return None
    root = parser.parse(source).root_node
    recorded_end = (
        (end_line - 1, end_col)
        if end_line is not None and end_col is not None
        else None
    )
    best = call_node_at(root, line, col, recorded_end)
    if best is None:
        return None
    if language == cs.SupportedLanguage.GO and (base := go_instantiated_callee(best)):
        return base.start_byte, base.end_byte
    func = best.child_by_field_name(cs.FIELD_FUNCTION)
    if func is not None:
        return func.start_byte, func.end_byte
    if best.type == cs.TS_JAVA_METHOD_INVOCATION:
        name_node = best.child_by_field_name(cs.FIELD_NAME)
        if name_node is not None:
            return best.start_byte, name_node.end_byte
    return None


def _calls_start_at(
    source: bytes, language: cs.SupportedLanguage | None, line: int, col: int
) -> bool:
    if language is None:
        return False
    parsers, _queries = load_parsers()
    parser = parsers.get(language)
    if parser is None:
        return False
    return bool(calls_starting_at(parser.parse(source).root_node, line - 1, col))


def _chain_links(
    source: bytes,
    language: cs.SupportedLanguage | None,
    line: int,
    col: int,
    name: str,
) -> list[tuple[int, int]]:
    """(line, col) of `name` as the member called by EVERY call starting at
    (line, col): the links of a fluent chain `obj.name(1).name(2)`.

    The index keeps one call row per start position, so the chain's later
    links have no row of their own; the caller decides what to do with them.
    """
    if language is None:
        return []
    parsers, _queries = load_parsers()
    parser = parsers.get(language)
    if parser is None:
        return []
    root = parser.parse(source).root_node
    # Each link's own site starts at its name (issue #3166); the links of
    # its chain are the calls that start where the site's call starts.
    starts = {call.start_point for call in calls_starting_at(root, line - 1, col)}
    starts = starts or {(line - 1, col)}
    found: list[tuple[int, int]] = []
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if (
            node.start_point in starts
            and (member := _called_member(node, name)) is not None
        ):
            found.append((member.start_point[0] + 1, member.start_point[1]))
        if any(node.start_point[0] <= row <= node.end_point[0] for row, _ in starts):
            stack.extend(node.children)
    return sorted(found)


def _is_inside_python_string(source: bytes, line: int, col: int, old_name: str) -> bool:
    tree = _python_tree(source)
    if tree is None:
        return False
    start = line_col_to_byte(source, line, col)
    end = start + len(old_name.encode(cs.ENCODING_UTF8))
    node = tree.descendant_for_byte_range(start, end)
    while node is not None:
        if node.type == cs.TS_PY_STRING:
            return True
        node = node.parent
    return False


def _replace_in_string(
    patcher: Patcher, site: RenameSite, old_name: str, new_name: str
) -> None:
    # Inside a string the name is no identifier node, so the identifier
    # check cannot vouch for it; the bytes must still spell the old name.
    source = patcher.source(site.path)
    start = line_col_to_byte(source, site.line, site.col)
    end = start + len(old_name.encode(cs.ENCODING_UTF8))
    if source[start:end] != old_name.encode(cs.ENCODING_UTF8):
        raise PatcherError(
            cs.PATCH_IDENTIFIER_MISMATCH.format(
                path=site.path,
                line=site.line,
                col=site.col,
                expected=old_name,
                found=source[start:end].decode(cs.ENCODING_UTF8, errors="replace"),
            )
        )
    patcher.replace_span(site.path, (start, end), new_name)


def _called_member(call: Node, name: str) -> Node | None:
    # The member name a call invokes (`name` in `obj.name(...)`), if it is
    # `name`; None for a bare call or another member.
    func = call.child_by_field_name(cs.FIELD_FUNCTION)
    member = func.children[-1] if func is not None and func.children else None
    if (
        member is not None
        and member.type in _MEMBER_NAME_TYPES
        and member.text is not None
        and member.text.decode(cs.ENCODING_UTF8, errors="replace") == name
    ):
        return member
    return None


def _jsx_closing_token(
    source: bytes,
    language: cs.SupportedLanguage | None,
    token: tuple[int, int],
) -> tuple[int, int] | None:
    """(line, col) of the same name in the closing tag of the JSX element
    whose opening tag holds `token`, or None.

    The graph records one use per element, at its opening tag, so renaming
    `Frame` left `<Box>{children}</Frame>`, which no compiler accepts
    (issue #2811). The closing tag repeats the opening tag's name verbatim
    (`</Ns.Card>` for `<Ns.Card>`), so the token sits at the same offset in
    it. A self-closing element has no closing tag.
    """
    if language not in cs.JS_TS_LANGUAGES:
        return None
    parsers, _queries = load_parsers()
    parser = parsers.get(language)
    if parser is None:
        return None
    point = (token[0] - 1, token[1])
    node = parser.parse(source).root_node.descendant_for_point_range(point, point)
    while node is not None and node.type != cs.TS_JSX_OPENING_ELEMENT:
        node = node.parent
    if node is None or node.parent is None or node.parent.type != "jsx_element":
        return None
    opening = node.child_by_field_name(cs.FIELD_NAME)
    closing_tag = node.parent.child_by_field_name("close_tag")
    closing = (
        closing_tag.child_by_field_name(cs.FIELD_NAME)
        if closing_tag is not None
        else None
    )
    offset = line_col_to_byte(source, *token)
    if (
        opening is None
        or closing is None
        or closing.text != opening.text
        or not opening.start_byte <= offset < opening.end_byte
    ):
        return None
    return byte_to_line_col(source, closing.start_byte + offset - opening.start_byte)


def _add_jsx_closing_site(
    sites: list[RenameSite],
    site: RenameSite,
    source: bytes,
) -> None:
    """Append the closing-tag twin of a JSX opening-tag site, once (#2811).

    Kept out of `Renamer._add_site` so that method stays under the
    cognitive complexity limit (S3776).
    """
    closing = _jsx_closing_token(
        source,
        get_language_for_extension(Path(site.path).suffix),
        (site.line, site.col),
    )
    if closing is None:
        return
    if any((s.path, s.line, s.col) == (site.path, *closing) for s in sites):
        return
    sites.append(site._replace(line=closing[0], col=closing[1]))


def _chain_link_sites(
    kind: str,
    path: str,
    source: bytes,
    line: int,
    col: int,
    old_name: str,
    owner: str,
    token: tuple[int, int],
) -> list[RenameSite]:
    # `obj.helper(1).helper(2)`: a link of the chain the index has no row
    # for (the receiver's type was not inferred) binds to nobody the graph
    # knows. It is renamed only as a guess the caller opts into with
    # allow_heuristic; `plan` drops it where a row covers it.
    language = get_language_for_extension(Path(path).suffix)
    return [
        RenameSite(kind, path, link[0], link[1], owner, _CHAIN)
        for link in _chain_links(source, language, line, col, old_name)
        if link != token
    ]


def _names_something(
    source: bytes,
    line: int,
    col: int,
    end_line: int | None,
    end_col: int | None,
) -> bool:
    """Whether a site's callee text holds any identifier at all."""
    if end_line is None or end_col is None:
        return True
    start = line_col_to_byte(source, line, col)
    end = line_col_to_byte(source, end_line, end_col)
    text = source[start:end].decode(cs.ENCODING_UTF8, errors="replace")
    paren = text.find("(")
    callee = text[:paren] if paren >= 0 else text
    return re.search(_ANY_IDENTIFIER_RE, callee) is not None


def _is_inline_pair_value(
    source: bytes,
    language: cs.SupportedLanguage | None,
    span: tuple[int, int, int | None, int | None],
) -> bool:
    """Whether a site's span is exactly a JS/TS object pair's function value.

    The scope holding `{ onSuccess: () => {} }` references that value where
    it is written, so the site spells no name: the pair's key does, and the
    key is the definition's own site when the value is the one renamed. The
    site is neither an alias nor a mislocated use, and nothing in it is
    rewritten (issue #2768).
    """
    line, col, end_line, end_col = span
    if language not in cs.JS_TS_LANGUAGES or end_line is None or end_col is None:
        return False
    parser = load_parsers()[0].get(language)
    if parser is None:
        return False
    try:
        start = line_col_to_byte(source, line, col)
        end = line_col_to_byte(source, end_line, end_col)
    except PatcherError:
        return False
    node = parser.parse(source).root_node.descendant_for_byte_range(start, end)
    parent = node.parent if node is not None else None
    return (
        node is not None
        and parent is not None
        and node.type in cs.JS_PAIR_FUNCTION_VALUE_TYPES
        and (node.start_byte, node.end_byte) == (start, end)
        and parent.type == cs.TS_PAIR
        and parent.child_by_field_name(cs.FIELD_VALUE) == node
    )


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) else None


def _outer_call_paren(text: str) -> int:
    """Index of the `(` opening the argument list `text` ends with, else of
    its last `(`; -1 when it has none."""
    body = text.rstrip()
    if body.endswith(cs.CHAR_PAREN_CLOSE):
        depth = 0
        for index in range(len(body) - 1, -1, -1):
            if body[index] == cs.CHAR_PAREN_CLOSE:
                depth += 1
            elif body[index] == cs.CHAR_PAREN_OPEN:
                depth -= 1
                if depth == 0:
                    return index
    return text.rfind(cs.CHAR_PAREN_OPEN)


def _syntactic_open_paren(
    source: bytes, language: cs.SupportedLanguage | None, close_end: int
) -> int | None:
    """Byte offset of the `(` that the `)` ending at `close_end` closes, read
    from the syntax tree; None without a grammar or such a `)`."""
    if language is None or close_end <= 0:
        return None
    parsers, _queries = load_parsers()
    parser = parsers.get(language)
    if parser is None:
        return None
    root = parser.parse(source).root_node
    close = root.descendant_for_byte_range(close_end - 1, close_end)
    if close is None or close.type != cs.CHAR_PAREN_CLOSE or close.parent is None:
        return None
    openers = [
        child.start_byte
        for child in close.parent.children
        if child.type == cs.CHAR_PAREN_OPEN and child.start_byte < close.start_byte
    ]
    return openers[-1] if openers else None


def _call_paren(
    source: bytes, language: cs.SupportedLanguage | None, start: int, end: int
) -> int:
    """Index in the span's text of the `(` opening the argument list the span
    ends with, else of its last `(`; -1 when it has none.

    A grammar finds it from the syntax, so a parenthesis inside a string
    argument (`f(other.f("("))`, bot review on PR #2782) is not counted; a
    language without one balances the span's parentheses.
    """
    span = source[start:end]
    opener = _syntactic_open_paren(source, language, start + len(span.rstrip()))
    if opener is not None and opener >= start:
        return len(source[start:opener].decode(cs.ENCODING_UTF8, errors="replace"))
    return _outer_call_paren(span.decode(cs.ENCODING_UTF8, errors="replace"))


def _last_identifier(
    source: bytes,
    line: int,
    col: int,
    end_line: int | None,
    end_col: int | None,
    name: str,
    language: cs.SupportedLanguage | None = None,
    is_call: bool = False,
) -> tuple[int, int] | None:
    """(line, col) of the token to rename inside a site span.

    For a call site the token is the rightmost `name` inside the OUTERMOST
    call's callee expression (`pkg.helper`, `Circle().area`), never inside
    its arguments; for any other site it is the rightmost `name` in the span.
    """
    start = line_col_to_byte(source, line, col)
    # A site with no recorded end gets a span that covers the name, for the
    # text fallback only: handed to the call lookup it would read as a
    # recorded end that no call matches, and mark a live call stale.
    end = line_col_to_byte(
        source,
        end_line if end_line is not None else line,
        end_col if end_col is not None else col + len(name),
    )
    callee = _callee_span(source, language, line, col, end_line, end_col)
    if callee is None and is_call and _calls_start_at(source, language, line, col):
        # Calls DO start at the recorded position but none ends where the
        # site recorded its end: the index is stale here. The no-grammar
        # fallback below would cut at the last `(` and pick the INNER callee
        # of `helper(helper(1))` (bot review). A position no call starts at
        # (a grammar whose call node has no `function` field, such as Java's
        # method_invocation) keeps the fallback.
        return _STALE_CALL
    if callee is not None and callee[0] <= start < callee[1]:
        # The callee ends the token search, whether the site starts with it
        # or at its member name (issue #3166): never inside the arguments.
        end = callee[1]
    text = source[start:end].decode(cs.ENCODING_UTF8, errors="replace")
    if callee is None and (is_call or text.rstrip().endswith(cs.CHAR_PAREN_CLOSE)):
        # No call node to read (no grammar, or Dart's, whose call is only a
        # selector): cut where the argument list the span ends with opens,
        # so the arguments are excluded (`helper(helper=2)`), even a nested
        # call of the same name (`f(other.f(1))`, bot review on PR #2782).
        # Skip non-call spans that do not end with `)` (e.g. `makeBox().value`
        # or `(x as Box).value`), where an earlier `(` belongs to the receiver.
        paren = _call_paren(source, language, start, end)
        if paren >= 0:
            text = text[:paren]
    matches = list(re.finditer(_IDENTIFIER_RE % re.escape(name), text))
    if not matches:
        return None
    offset = start + len(text[: matches[-1].start()].encode(cs.ENCODING_UTF8))
    from .patcher import byte_to_line_col

    return byte_to_line_col(source, offset)


def _js_default_export(root: Node | None, name: str) -> Node | None:
    """The local reference in a standalone `export default name`."""
    if root is None:
        return None
    for statement in root.named_children:
        if statement.type != cs.TS_EXPORT_STATEMENT:
            continue
        value = statement.child_by_field_name(cs.FIELD_VALUE)
        if (
            value is not None
            and value.type == cs.TS_IDENTIFIER
            and _node_text(value) == name
            and any(child.type == cs.TS_EXPORT_DEFAULT for child in statement.children)
        ):
            return value
    return None


def _overload_stub_sites(definition: RenameSite, patcher: Patcher) -> list[RenameSite]:
    """The name tokens of the overload declarations a definition owns.

    The graph folds Python's `@overload` stubs (issue #2590) and TypeScript's
    overload signatures (issue #2457) into their implementation, so no node
    names them; renaming only the implementation would strand them under the
    old name, which for TypeScript is a type error (TS2389).
    """
    language = get_language_for_extension(Path(definition.path).suffix)
    if language != cs.SupportedLanguage.PYTHON and language not in _TS_LANGUAGES:
        return []
    parsers, _queries = load_parsers()
    parser = parsers.get(language)
    if parser is None:
        return []
    root = parser.parse(patcher.source(definition.path)).root_node
    point = (definition.line - 1, definition.col)
    token = root.descendant_for_point_range(point, point)
    function = token.parent if token is not None else None
    if function is None:
        return []
    if language in _TS_LANGUAGES:
        names = [
            name
            for signature in overload_signatures(function)
            if (name := signature.child_by_field_name(cs.FIELD_NAME)) is not None
        ]
    elif function.type == cs.TS_PY_FUNCTION_DEFINITION:
        names = overload_stub_names(function, root)
    else:
        return []
    return [
        definition._replace(line=name.start_point[0] + 1, col=name.start_point[1])
        for name in names
    ]


def _is_quoted_type(
    row: ResultRow | graph_query.CallSiteRow,
    path: str,
    source: bytes,
    token: tuple[int, int],
    name: str,
) -> bool:
    """Whether a site is a Python annotation that is written as a string."""
    return (
        row.get(cs.KEY_REL_TYPE)
        in (cs.RelationshipType.ACCEPTS.value, cs.RelationshipType.RETURNS.value)
        and get_language_for_extension(Path(path).suffix) == cs.SupportedLanguage.PYTHON
        and _is_inside_python_string(source, token[0], token[1], name)
    )


class Renamer:
    """Plan and apply one rename against a project's graph."""

    def __init__(
        self,
        repo_root: Path,
        fetch_all: QueryFn,
        project_name: str,
        verify: Callable[[StagedTree], VerificationResult | bool | None] | None = None,
        after_apply: Callable[[list[str]], None] | None = None,
        reingest: Reingest | None = None,
        heuristic_opt_in: str = cs.MCPParamName.ALLOW_HEURISTIC,
        allow_external_override: bool = False,
        external_override_opt_in: str = cs.MCPParamName.ALLOW_EXTERNAL_OVERRIDE,
        allow_unique_heuristic: bool = False,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.fetch_all = fetch_all
        self.project = project_name
        self.verify = verify
        self.after_apply = after_apply
        # With a re-ingest the rename is held to its postcondition contract
        # (issue #1531): the delta of what it wrote is measured and the
        # transaction undone when the contract fails.
        self.reingest = reingest
        # Per renamed symbol: (owner, line, col) of each CALLS site that runs
        # it through a parameter, and that parameter (issue #2459).
        self._callback_sites: dict[str, dict[tuple[str, int, int], str]] = {}
        # How the caller spells the opt-in the heuristic refusal tells the
        # user to pass: a CLI flag is not an MCP parameter (issue #2886).
        self.allow_unique_heuristic = allow_unique_heuristic
        self.heuristic_opt_in = heuristic_opt_in
        self.allow_external_override = allow_external_override
        self.external_override_opt_in = external_override_opt_in
        # The members of the hierarchy being planned that only a guessed
        # OVERRIDES edge reaches: their declarations are guessed sites.
        self._guessed_members: frozenset[str] = frozenset()
        # Read once per rename: planning asks per property accessor and the
        # contract once more (Copilot review on PR #2725).
        self._longer_prefixes: tuple[str, ...] | None = None
        # One parse per (language, source), however many members it is asked about.
        self._parsed_roots: dict[tuple[cs.SupportedLanguage, bytes], Node | None] = {}

    def _project_prefixes(self) -> tuple[str, ...]:
        if self._longer_prefixes is None:
            self._longer_prefixes = graph_query._longer_project_prefixes(
                self.fetch_all, self.project
            )
        return self._longer_prefixes

    def _parsed(
        self,
        source: bytes,
        language: cs.SupportedLanguage = cs.SupportedLanguage.PYTHON,
    ) -> Node | None:
        key = (language, source)
        if key not in self._parsed_roots:
            self._parsed_roots[key] = _lang_root(language, source)
        return self._parsed_roots[key]

    def _module_of(self, qn: str) -> tuple[str, str | None]:
        # The defining module's qn and path, from the definition's own path:
        # a method's qn nests under its class, so stripping segments would
        # name the class, not the module.
        definition = graph_query.definition(self.fetch_all, self.project, qn, None)
        path = definition["path"]
        if not path:
            return qn.rsplit(cs.SEPARATOR_DOT, 1)[0], None
        return base_module_qn(Path(path), self.project), path

    def _rename_set(self, qn: str) -> Hierarchy:
        """`qn`, its override hierarchy, and the other accessors of any
        Python or JS/TS property among them, with their hierarchies in turn."""
        return _hierarchy(
            self.fetch_all, self.project, qn, self.repo_root, self._property_accessors
        )

    def _js_ts_method_col(self, qn: str, known_col: int | None = None) -> int | None:
        if known_col is not None:
            return known_col
        col = graph_query.definition(self.fetch_all, self.project, qn, None)[
            "start_col"
        ]
        return col if col is not None else _marker_col(qn)

    def _js_ts_property_accessors(
        self,
        qn: str,
        path: str,
        name: str,
        language: cs.SupportedLanguage,
        own_line: int,
        own_col: int | None = None,
    ) -> list[str]:
        """The paired `get`/`set` accessor(s) of a concrete JS/TS class property (#2457)."""
        try:
            source = Patcher(self.repo_root).source(path)
        except PatcherError:
            return []
        root = self._parsed(source, language)
        own_kind, own_static = _js_ts_accessor_info(
            root, own_line, name, col=self._js_ts_method_col(qn, own_col)
        )
        if own_kind is None:
            return []
        natural = qn_markers.natural_qn(qn)
        twins = self._same_named_methods(path, natural)
        if len(twins) < 2:
            return []
        same_space = {
            other: (kind, line)
            for other, line in twins.items()
            for kind, is_static in [
                _js_ts_accessor_info(
                    root,
                    line,
                    name,
                    col=self._js_ts_method_col(other, own_col if other == qn else None),
                )
            ]
            if is_static == own_static
        }
        if not any(
            kind is not None and kind != own_kind for kind, _line in same_space.values()
        ):
            return []
        accessors = sorted(
            other for other, (kind, _line) in same_space.items() if other != qn and kind
        )
        plain = sorted(
            (line, other)
            for other, (kind, line) in same_space.items()
            if other != qn and kind is None
        )
        if plain and natural in (qn, *accessors):
            raise RenameRefused(
                cs.RENAME_PROPERTY_REDEFINED.format(qn=natural, line=plain[0][0]),
                [],
                [],
            )
        return accessors

    def _property_accessors(self, qn: str) -> list[str]:
        """The other accessors of the Python or JS/TS property `qn` is one of.

        A property with a setter or deleter is several methods sharing one
        name (`balance`, `balance@10`) that no OVERRIDES edge links. Renaming
        one alone leaves `@balance.setter` naming a property that is gone, or
        splits a JS/TS `get`/`set` pair into two properties (issues #2667, #2457).
        """
        definition = graph_query.definition(self.fetch_all, self.project, qn, None)
        path, name = definition["path"], definition["name"]
        if not path or not name or definition["label"] != cs.NodeLabel.METHOD.value:
            return []
        language = get_language_for_extension(Path(path).suffix)
        if language in cs.JS_TS_LANGUAGES:
            return self._js_ts_property_accessors(
                qn,
                path,
                name,
                language,
                _def_line(definition),
                definition["start_col"],
            )
        if language != cs.SupportedLanguage.PYTHON:
            return []
        try:
            source = Patcher(self.repo_root).source(path)
        except PatcherError:
            return []
        root = self._parsed(source)
        own = _decorators(root, _def_line(definition), name)
        # Only a `def` that is part of a property can have accessor twins;
        # every other method skips the graph read below.
        if not _accessor_tokens(own, name) and not any(
            _text_or_none(expression) in cs.PY_PROPERTY_DECORATORS for expression in own
        ):
            return []
        natural = qn_markers.natural_qn(qn)
        twins = self._same_named_methods(path, natural)
        if len(twins) < 2:
            return []
        decorators = {
            other: _decorators(root, line, name) for other, line in twins.items()
        }
        # Same-named methods are one property only when one of them adds an
        # accessor to it; a getter redefined as a plain method is not, and a
        # plain `def` beside the accessors is no accessor either (bot review
        # on PR #2725).
        if not any(_accessor_tokens(found, name) for found in decorators.values()):
            return []
        accessors = sorted(
            other
            for other, found in decorators.items()
            if other != qn
            and (
                _accessor_tokens(found, name)
                or any(
                    _text_or_none(expression) in cs.PY_PROPERTY_DECORATORS
                    for expression in found
                )
            )
        )
        plain = sorted(
            (line, other)
            for other, line in twins.items()
            if other != qn and other not in accessors
        )
        if plain and natural in (qn, *accessors):
            raise RenameRefused(
                cs.RENAME_PROPERTY_REDEFINED.format(qn=natural, line=plain[0][0]),
                [],
                [],
            )
        return accessors

    def _same_named_methods(self, path: str, natural: str) -> dict[str, int]:
        """Each method in `path` whose natural qn is `natural`, by start line."""
        twins: dict[str, int] = {}
        for row in self.fetch_all(
            cq.CYPHER_DELTA_DEFINITIONS,
            {
                cs.KEY_PROJECT_PREFIX: f"{self.project}{cs.SEPARATOR_DOT}",
                cs.KEY_LONGER_PROJECT_PREFIXES: list(self._project_prefixes()),
                cs.CYPHER_PARAM_PATHS: [path],
            },
        ):
            other = row.get(cs.KEY_QUALIFIED_NAME)
            line = row.get(cs.KEY_START_LINE)
            if (
                row.get(cs.KEY_LABEL) == cs.NodeLabel.METHOD.value
                and isinstance(other, str)
                and isinstance(line, int)
                and qn_markers.natural_qn(other) == natural
            ):
                twins[other] = line
        return twins

    def _default_export_site(
        self, qn: str, path: str, old_name: str, patcher: Patcher
    ) -> list[RenameSite]:
        """The name in the `export default name` of a module's own function."""
        language = get_language_for_extension(Path(path).suffix)
        if language is None or language not in cs.JS_TS_LANGUAGES:
            return []
        module = base_module_qn(Path(path), self.project)
        if qn != f"{module}{cs.SEPARATOR_DOT}{old_name}":
            return []
        source = grammar_bytes(patcher.source(path), language, Path(path))
        value = _js_default_export(self._parsed(source, language), old_name)
        if value is None:
            return []
        row, col = value.start_point
        return [
            RenameSite("reference", path, row + 1, col, module, cs.EdgeResolution.EXACT)
        ]

    def _collect(self, qn: str) -> tuple[list[RenameSite], list[str], str, str | None]:
        definition = graph_query.definition(
            self.fetch_all, self.project, qn, self.repo_root
        )
        path = definition["path"]
        if not definition["found"] or not path:
            raise RenameRefused(cs.RENAME_UNKNOWN.format(qn=qn), [], [])
        old_name = definition["name"] or qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        unlocatable: list[str] = []
        patcher = Patcher(self.repo_root)
        sites: list[RenameSite] = [
            self._definition_site(qn, definition, path, old_name, patcher)
        ]
        sites.extend(_overload_stub_sites(sites[0], patcher))
        language = get_language_for_extension(Path(path).suffix)
        sites.extend(self._default_export_site(qn, path, old_name, patcher))
        decorators: list[Node] = []
        if language == cs.SupportedLanguage.PYTHON:
            decorators = _decorators(
                self._parsed(patcher.source(path)), _def_line(definition), old_name
            )
            sites.extend(
                RenameSite("decorator", path, line, col, qn, cs.EdgeResolution.EXACT)
                for line, col in _accessor_tokens(decorators, old_name)
            )
        requested_by_name = not _names_fixture(decorators)
        # Calls, references and constructions.
        for row in graph_query.callers(self.fetch_all, self.project, qn):
            if row.get(cs.KEY_VIA) != cs.PYTEST_INJECTION:
                self._add_site(sites, unlocatable, "call", row, old_name, patcher)
            elif requested_by_name and row.get(cs.KEY_REQUESTED_AS) == old_name:
                sites.append(
                    RenameSite(
                        "unlocatable",
                        row["path"] or "",
                        0,
                        0,
                        row["qualified_name"],
                        _FIXTURE_REQUEST,
                    )
                )
        params = {
            cs.KEY_PROJECT_PREFIX: f"{self.project}{cs.SEPARATOR_DOT}",
            cs.KEY_QN: qn,
            cs.KEY_LABEL: definition["label"],
        }
        # Both reads below are prefix-scoped, and `foo.` selects `foo.bar`'s
        # rows too: a site in a project whose name extends this one must not
        # join this project's plan (issue #1989; the rule of #1982).
        owns = graph_query._owner_check(self.fetch_all, self.project)
        for row in self.fetch_all(cq.CYPHER_GRAPH_REFERENCES, params):
            if not owns(str(row.get(cs.KEY_QUALIFIED_NAME) or "")):
                continue
            self._add_site(sites, unlocatable, "reference", row, old_name, patcher)
        self._add_type_edge_sites(
            sites,
            unlocatable,
            self.fetch_all(cq.CYPHER_GRAPH_TYPE_EDGES, params),
            owns,
            old_name,
            patcher,
        )
        sites = self._js_import_bound(qn, path, sites, old_name, patcher)
        return sites, unlocatable, old_name, definition["label"]

    def _js_import_bound(
        self,
        qn: str,
        path: str,
        sites: list[RenameSite],
        old_name: str,
        patcher: Patcher,
    ) -> list[RenameSite]:
        """The sites, as the JS/TS imports binding each one let it be renamed.

        The graph binds `mul(8, 9)` to `mul` through a default import, and
        `add(1, 2)` through a barrel's `export *`: the token equals the
        definition's name either way (issue #2464). A bare use in another
        file follows the rename only when its file imports the name by the
        definition's own name, so the import is rewritten with it. One whose
        file binds a name of its own is left as it is. One whose import goes
        through an `export *` refuses outright: the rename cannot rewrite that
        import, so rewriting the use would leave it naming what the barrel no
        longer exports, whatever leave the caller gives. Any other is a guess.
        """
        bindings: tuple[set[str], set[str], dict[str, str]] | None = None
        kept: list[RenameSite] = []
        starred: list[RenameSite] = []
        barrels: set[str] = set()
        for site in sites:
            if (
                site.kind not in ("call", "reference")
                or site.path == path
                or get_language_for_extension(Path(site.path).suffix)
                not in cs.JS_TS_LANGUAGES
                or self._is_member_token(patcher, site)
            ):
                kept.append(site)
                continue
            if bindings is None:
                bindings = self._js_name_bindings(qn, old_name)
            by_name, aliased, star_bound = bindings
            if site.path in by_name:
                kept.append(site)
            elif (barrel := star_bound.get(site.path)) is not None:
                starred.append(site._replace(resolution=cs.RENAME_SITE_STAR_REEXPORT))
                barrels.add(barrel)
            elif site.path not in aliased:
                kept.append(
                    site._replace(
                        resolution=cs.EdgeResolution.HEURISTIC.value,
                        candidates=None,
                        heuristic_kind=None,
                    )
                )
        if starred:
            raise RenameRefused(
                "Cannot rename {qn}: {count} site(s) import it through an `export *` in {barrels}, which the rename cannot follow; their imports would keep naming what the barrel no longer exports".format(
                    qn=qn, count=len(starred), barrels=", ".join(sorted(barrels))
                ),
                starred,
                [],
            )
        return kept

    @staticmethod
    def _is_member_token(patcher: Patcher, site: RenameSite) -> bool:
        # `ns.helper(1)` names the member by its own name whatever binds
        # `ns`; only a bare `helper(1)` is bound by an import of that name.
        try:
            source = patcher.source(site.path)
            offset = line_col_to_byte(source, site.line, site.col)
        except PatcherError:
            return False
        return source[:offset].rstrip().endswith(b".")

    def _js_name_bindings(
        self, qn: str, name: str
    ) -> tuple[set[str], set[str], dict[str, str]]:
        """(files importing `name` by the definition's own name, files whose
        `name` is a binding of their own for the definition, files importing
        it through an `export *` with that barrel's path)."""
        module_qn, _path = self._module_of(qn)
        by_name = {
            site.path
            for site, _module in self._import_sites(qn, name)
            if (site.alias or site.imported_name) == name
        }
        # `import mul from`, `const mul = require(...)` and a barrel's
        # `export { default as mul } from` name the binding as the importer
        # chose, and so does every module importing that `mul` from such a
        # barrel: the definition's rename changes none of them.
        aliased: set[str] = set()
        pending = [(module_qn, False)]
        seen = {module_qn}
        while pending:
            source, chosen = pending.pop()
            for row in graph_query.importers(self.fetch_all, self.project, source):
                # The definition's own name is rewritten with its import; a
                # barrel's chosen name only passes on under that same name.
                if (
                    not row["path"]
                    or row["alias"] != name
                    or (row["imported_name"] == name) != chosen
                ):
                    continue
                aliased.add(row["path"])
                if row["module"] not in seen:
                    seen.add(row["module"])
                    pending.append((row["module"], True))
        return by_name, aliased, self._js_star_bound(module_qn, name)

    def _js_star_bound(self, module_qn: str, name: str) -> dict[str, str]:
        """Files importing `name` through a chain of re-exports that passes
        an `export *`, each with the path of the first such barrel.

        The chain may name the definition before the star
        (`export { foo } from "../a"` in `b`, then `export * from "../b"` in
        `c`): the import walk rewrites `b`, but not the consumer importing
        `foo` from `c`.
        """
        bound: dict[str, str] = {}
        pending = [(module_qn, "")]
        seen = {(module_qn, False)}
        while pending:
            source, barrel = pending.pop()
            for row in graph_query.importers(self.fetch_all, self.project, source):
                following = self._js_star_following(row, name, barrel, bound)
                if following is None:
                    continue
                step = (row["module"], bool(following))
                if step not in seen:
                    seen.add(step)
                    pending.append((row["module"], following))
        return bound

    @staticmethod
    def _js_star_following(
        row: graph_query.ImporterRow, name: str, barrel: str, bound: dict[str, str]
    ) -> str | None:
        """The first `export *` barrel on the chain once it passes `row`, empty
        while there is none, or None when `row` does not pass `name` on. A
        file binding `name` past such a barrel is recorded in `bound`."""
        path = row["path"]
        if not path:
            return None
        # `export * from` records `*` and binds no alias.
        if row["imported_name"] == cs.IMPORTED_NAME_WILDCARD and row["alias"] is None:
            return barrel or path
        if row["alias"] != name or row["imported_name"] != name:
            return None
        # A consumer, or a barrel passing the name on by name.
        if barrel:
            bound.setdefault(path, barrel)
        return barrel

    def _definition_site(
        self,
        qn: str,
        definition: graph_query.DefinitionRow,
        path: str,
        old_name: str,
        patcher: Patcher,
    ) -> RenameSite:
        """The definition's own name token."""
        try:
            source = patcher.source(path)
        except PatcherError as error:
            # The graph names a file the tree no longer has, or cannot read.
            # Every other refusal on this path is a RenameRefused, and the
            # MCP handler turns that into a payload; letting a PatcherError
            # escape makes a stale index an unhandled error instead of the
            # documented refusal (the site-level read below already does
            # this).
            raise RenameRefused(
                f"Cannot rename {qn}: its file {path} cannot be read ({error}). The index names a file the tree no longer has; re-index and retry.",
                [],
                [],
            ) from error
        # From the `def`/`class` line, not the decorated start: a decorator
        # may spell the old name (`@register(fetch=1)`) and is not the
        # definition's name token (issue #2428).
        start = definition["name_line"] or definition["start_line"] or 1
        end = definition["end_line"] or start
        token = _name_token(
            source,
            get_language_for_extension(Path(path).suffix),
            start,
            end,
            old_name,
            definition.get("start_col"),
        )
        if token is None:
            raise RenameRefused(f"Could not locate the name of {qn} in {path}", [], [])
        resolution = (
            cs.EdgeResolution.HEURISTIC
            if qn in self._guessed_members
            else cs.EdgeResolution.EXACT
        )
        return RenameSite("definition", path, token[0], token[1], qn, resolution)

    def _add_type_edge_sites(
        self,
        sites: list[RenameSite],
        unlocatable: list[str],
        rows: list[ResultRow],
        owns: Callable[[str], bool],
        old_name: str,
        patcher: Patcher,
    ) -> None:
        # A base-class list or an annotation names the symbol without a
        # call; an edge without a site cannot be rewritten and must refuse,
        # or the applied rename would leave `class Circle(Base)` dangling.
        for row in rows:
            if not owns(str(row.get(cs.KEY_QUALIFIED_NAME) or "")):
                continue
            path = row.get("path")
            if not isinstance(path, str) or not isinstance(row.get("line"), int):
                # Go interface satisfaction is structural (implicit): the
                # implementing struct never spells the interface name in source,
                # so there is no token to rewrite there.
                if (
                    row.get(cs.KEY_REL_TYPE) == cs.RelationshipType.IMPLEMENTS.value
                    and isinstance(path, str)
                    and get_language_for_extension(Path(path).suffix)
                    == cs.SupportedLanguage.GO
                ):
                    continue
                sites.append(
                    RenameSite(
                        "unlocatable",
                        str(path or ""),
                        0,
                        0,
                        str(row.get("qualified_name") or ""),
                        _STRUCTURAL,
                    )
                )
                continue
            self._add_site(sites, unlocatable, "reference", row, old_name, patcher)

    @staticmethod
    def _record_unlocatable(
        sites: list[RenameSite],
        unlocatable: list[str],
        *,
        owner: str,
        path: str,
        line: int,
        col: int,
        resolution: str,
        site_resolution: str,
    ) -> None:
        """Record a graph-known occurrence that cannot be rewritten.

        Every refusal path of a site -- a row with no usable position, a
        file the patcher cannot read, a position that file does not have, a
        class run through a parameter -- appends the same pair. Sharing
        them keeps `_add_site` under the cognitive complexity limit (S3776)
        by removing a whole branch body rather than straight-line setup,
        which is the part that actually counts.
        """
        unlocatable.append(
            cs.RENAME_UNLOCATABLE_SITE.format(owner=owner, resolution=resolution)
        )
        sites.append(RenameSite("unlocatable", path, line, col, owner, site_resolution))

    def _add_unspelled_site(
        self,
        sites: list[RenameSite],
        unlocatable: list[str],
        source: bytes,
        *,
        owner: str,
        path: str,
        line: int,
        col: int,
        end_line: int | None,
        end_col: int | None,
        resolution_text: str | None,
    ) -> None:
        """A site whose span does not spell the old name: an alias, or a
        mislocated span."""
        if _names_something(source, line, col, end_line, end_col):
            # The site spells the symbol under an alias (`h(1, 2)` for
            # `import helper as h`); the alias keeps binding, so nothing
            # to rewrite here.
            return
        if _is_inline_pair_value(
            source,
            get_language_for_extension(Path(path).suffix),
            (line, col, end_line, end_col),
        ):
            return
        # A span with no name in it at all is a mislocated site, not an
        # alias: dropping it would leave the caller under the old name
        # and the plan silent about it (issue #2769).
        self._record_unlocatable(
            sites,
            unlocatable,
            owner=owner,
            path=path,
            line=line,
            col=col,
            resolution=resolution_text or "unknown",
            site_resolution=resolution_text or _SITELESS,
        )

    def _via_param(self, row: ResultRow | graph_query.CallSiteRow) -> str | None:
        """The parameter the row's owner runs the renamed symbol through.

        A reference row carries it. A callers row is matched against the
        callback sites of the symbol it reaches, `through`, read once per
        symbol (issue #2459).
        """
        if isinstance(via_param := row.get(cs.KEY_VIA_PARAM), str):
            return via_param
        through = row.get("through")
        if not isinstance(through, str):
            return None
        if through not in self._callback_sites:
            params = {
                cs.KEY_PROJECT_PREFIX: f"{self.project}{cs.SEPARATOR_DOT}",
                cs.KEY_QN: through,
            }
            self._callback_sites[through] = {
                (str(site[cs.KEY_QUALIFIED_NAME]), line, col): str(
                    site[cs.KEY_VIA_PARAM]
                )
                for site in self.fetch_all(cq.CYPHER_GRAPH_CALLBACK_SITES, params)
                if isinstance(line := site.get(cs.KEY_LINE), int)
                and isinstance(col := site.get(cs.KEY_COL), int)
            }
        key = (str(row.get("qualified_name") or ""), row.get("line"), row.get("col"))
        return self._callback_sites[through].get(key)

    @staticmethod
    def _span_in_file(
        source: bytes, line: int, col: int, end_line: int, end_col: int
    ) -> bool:
        """Whether both ends of a site span are positions `source` has."""
        try:
            line_col_to_byte(source, line, col)
            line_col_to_byte(source, end_line, end_col)
        except PatcherError:
            return False
        return True

    @classmethod
    def _add_callback_site(
        cls,
        sites: list[RenameSite],
        unlocatable: list[str],
        row: ResultRow | graph_query.CallSiteRow,
        via_param: str,
    ) -> None:
        """A site where the owner runs what it was handed (`f(y)` in `apply(f, x)`).

        The name written there is the parameter's, so nothing is rewritten
        (issue #2459). A function is named where it is passed, a REFERENCES
        edge of its own that joins the plan. A class passed as a value is
        recorded there only against its constructor, if at all, so its rename
        cannot see that site and refuses rather than leave it under the old
        name.
        """
        if row.get(cs.KEY_REL_TYPE) != cs.RelationshipType.INSTANTIATES:
            return
        line, col = row.get("line"), row.get("col")
        cls._record_unlocatable(
            sites,
            unlocatable,
            owner=str(row.get("qualified_name") or ""),
            path=str(row.get("path") or ""),
            line=line if isinstance(line, int) else 0,
            col=col if isinstance(col, int) else 0,
            resolution=cs.RENAME_RESOLUTION_CLASS_VIA_PARAM.format(param=via_param),
            site_resolution=_SITELESS,
        )

    @staticmethod
    def _site_end(
        row: ResultRow | graph_query.CallSiteRow, line: int, col: int, old_name: str
    ) -> tuple[int, int]:
        """Where a site ends: its recorded end, else `old_name` written at its start."""
        end_line, end_col = row.get("end_line"), row.get("end_col")
        return (
            end_line if isinstance(end_line, int) else line,
            end_col if isinstance(end_col, int) else col + len(old_name),
        )

    @classmethod
    def _site_source(
        cls,
        sites: list[RenameSite],
        unlocatable: list[str],
        patcher: Patcher,
        *,
        owner: str,
        path: str,
        span: tuple[int, int, int, int],
    ) -> bytes | None:
        """The file holding a site's `span`, else None once recorded unlocatable."""
        line, col = span[0], span[1]
        try:
            source = patcher.source(path)
        except PatcherError:
            # The graph knows this occurrence but its file cannot be read:
            # renaming around it would leave it under the old name.
            cls._record_unlocatable(
                sites,
                unlocatable,
                owner=owner,
                path=path,
                line=line,
                col=col,
                resolution="missing file",
                site_resolution=_SITELESS,
            )
            return None
        if not cls._span_in_file(source, *span):
            # A position the file does not have: an index older than the
            # file, or a site recorded against another file (issue #2459).
            # It cannot be rewritten, so it refuses instead of escaping as a
            # PatcherError.
            cls._record_unlocatable(
                sites,
                unlocatable,
                owner=owner,
                path=path,
                line=line,
                col=col,
                resolution=cs.RENAME_RESOLUTION_BAD_POSITION,
                site_resolution=_SITELESS,
            )
            return None
        return source

    def _add_site(
        self,
        sites: list[RenameSite],
        unlocatable: list[str],
        kind: str,
        row: ResultRow | graph_query.CallSiteRow,
        old_name: str,
        patcher: Patcher,
    ) -> None:
        if via_param := self._via_param(row):
            self._add_callback_site(sites, unlocatable, row, via_param)
            return
        owner = str(row.get("qualified_name") or "")
        path = row.get("path")
        line, col = row.get("line"), row.get("col")
        end_line = _int_or_none(row.get("end_line"))
        end_col = _int_or_none(row.get("end_col"))
        resolution_text = _str_or_none(row.get("resolution"))
        if (
            not isinstance(path, str)
            or not isinstance(line, int)
            or not isinstance(col, int)
        ):
            # A graph-known edge with no site cannot be rewritten, whatever
            # bound it: applying anyway would leave that caller under the
            # old name, so it blocks like a guess does.
            self._record_unlocatable(
                sites,
                unlocatable,
                owner=owner,
                path=path if isinstance(path, str) else "",
                line=0,
                col=0,
                resolution=resolution_text or "unknown",
                site_resolution=resolution_text or _SITELESS,
            )
            return
        span = (line, col, *self._site_end(row, line, col, old_name))
        source = self._site_source(
            sites, unlocatable, patcher, owner=owner, path=path, span=span
        )
        if source is None:
            return
        token = _last_identifier(
            source,
            line,
            col,
            end_line,
            end_col,
            old_name,
            get_language_for_extension(Path(path).suffix),
            is_call=kind == "call",
        )
        if token == _STALE_CALL:
            self._record_unlocatable(
                sites,
                unlocatable,
                owner=owner,
                path=path,
                line=line,
                col=col,
                resolution="stale site",
                site_resolution=_SITELESS,
            )
            return
        if token is None:
            self._add_unspelled_site(
                sites,
                unlocatable,
                source,
                owner=owner,
                path=path,
                line=line,
                col=col,
                end_line=end_line,
                end_col=end_col,
                resolution_text=resolution_text,
            )
            return
        site_kind = kind
        if kind == "reference" and _is_quoted_type(row, path, source, token, old_name):
            site_kind = cs.RENAME_SITE_KIND_STRING
        site = RenameSite(
            site_kind,
            path,
            token[0],
            token[1],
            owner,
            resolution_text,
            _int_or_none(row.get(cs.KEY_CANDIDATES)),
            _str_or_none(row.get(cs.KEY_HEURISTIC_KIND)),
        )
        sites.append(site)
        _add_jsx_closing_site(sites, site, source)
        if kind == "call":
            sites.extend(
                _chain_link_sites(kind, path, source, line, col, old_name, owner, token)
            )

    def _import_sites(self, qn: str, old_name: str) -> list[tuple[ImportSite, str]]:
        module_qn, _path = self._module_of(qn)
        out: list[tuple[ImportSite, str]] = []
        if qn != f"{module_qn}{cs.SEPARATOR_DOT}{old_name}":
            # Only a module-level member is imported by name; a method or a
            # nested definition shares its name with nothing an importer
            # can bind, so `from pkg.util import get` stays as it is.
            return out
        # A module that imports the name re-exports it (`pkg/__init__.py`
        # as a barrel): its own importers of the name bind through it and
        # are rewritten too, transitively.
        pending = [module_qn]
        seen = {module_qn}
        while pending:
            source_qn = pending.pop()
            for row in graph_query.importers(self.fetch_all, self.project, source_qn):
                if (
                    row["imported_name"] != old_name
                    or row["path"] is None
                    or row["line"] is None
                ):
                    continue
                out.append(
                    (
                        ImportSite(
                            row["path"],
                            row["line"],
                            row["col"] or 0,
                            row["end_line"] or row["line"],
                            row["end_col"] or 0,
                            row["alias"],
                            row["imported_name"],
                        ),
                        row["module"],
                    )
                )
                if row["module"] not in seen:
                    seen.add(row["module"])
                    pending.append(row["module"])
        return out

    def _refuse_twin_bound_imports(self, report: RenameReport) -> None:
        """Refuse when an import the rename rewrites also binds a type.

        A TS `type input` and `function input` share one name (issue #2520),
        and `import { input }` binds both. Rewriting it to the function's new
        name leaves the file's `input<number>` annotation unbound, while
        keeping the old name beside it would need an import the rewriter
        does not write; the rename refuses instead.
        """
        bound = [
            site
            for member in report.hierarchy
            for site in self._twin_bound_imports(member, report.old_name)
        ]
        if bound:
            raise RenameRefused(
                "Cannot rename {qn}: the import of `{name}` in {paths} also binds the same-named type, which that file uses; rewriting the import would leave the type unbound".format(
                    qn=report.qualified_name,
                    name=report.old_name,
                    paths=", ".join(sorted({site.path for site in bound})),
                ),
                bound,
                list(report.unlocatable),
            )

    def _twin_bound_imports(self, qn: str, old_name: str) -> list[RenameSite]:
        """The imports of `qn` in TS files that also use its type-space twin."""
        typed = [
            RenameSite(
                "import",
                site.path,
                site.line,
                site.col,
                module,
                cs.EdgeResolution.EXACT,
            )
            for site, module in self._import_sites(qn, old_name)
            if get_language_for_extension(Path(site.path).suffix) in _TS_LANGUAGES
        ]
        if not typed:
            return []
        label = graph_query.definition(self.fetch_all, self.project, qn, None)["label"]
        if label is None or label in _TYPE_SPACE_LABELS:
            return []
        owns = graph_query._owner_check(self.fetch_all, self.project)
        paths: set[str] = set()
        for twin_label in _TYPE_SPACE_LABELS:
            params = {
                cs.KEY_PROJECT_PREFIX: f"{self.project}{cs.SEPARATOR_DOT}",
                cs.KEY_QN: qn,
                cs.KEY_LABEL: twin_label,
            }
            for query in (cq.CYPHER_GRAPH_TYPE_EDGES, cq.CYPHER_GRAPH_REFERENCES):
                paths.update(
                    path
                    for row in self.fetch_all(query, params)
                    if owns(str(row.get(cs.KEY_QUALIFIED_NAME) or ""))
                    and isinstance(path := row.get(cs.KEY_PATH), str)
                )
        # `implements X` names only the type side, and that edge is not one of
        # the label-scoped reads above.
        paths.update(
            row["path"]
            for row in graph_query.implementors(self.fetch_all, self.project, qn)
            if row["relationship"] == cs.RelationshipType.IMPLEMENTS
            and row["path"] is not None
        )
        return [site for site in typed if site.path in paths]

    def _doc_mentions(self, old_name: str) -> list[str]:
        pattern = re.compile(_IDENTIFIER_RE % re.escape(old_name))
        found: list[str] = []
        doc_files = sorted(
            {*self.repo_root.rglob("*.md"), *self.repo_root.rglob("*.rst")}
        )
        for path in doc_files:
            # This scan lists the repository itself, and opening a named pipe
            # it finds blocks until something writes to it (issue #3737).
            if not is_regular_file(path) or any(
                part in cs.IGNORE_PATTERNS
                for part in path.relative_to(self.repo_root).parts
            ):
                continue
            try:
                lines = path.read_text(
                    encoding=cs.ENCODING_UTF8, errors="replace"
                ).splitlines()
            except OSError:
                continue
            for number, text in enumerate(lines, 1):
                if pattern.search(text):
                    found.append(
                        f"{path.relative_to(self.repo_root).as_posix()}:{number}"
                    )
        return found

    # --- the operation -------------------------------------------------------------

    def plan(
        self, qn: str, new_name: str, allow_heuristic: bool = False
    ) -> RenameReport:
        """Collect everything a rename touches; refuse on ambiguity."""
        if (refusal := self._identifier_refusal(qn, new_name)) is not None:
            raise RenameRefused(refusal, [], [])
        found = self._rename_set(qn)
        members = found.members
        self._guessed_members = found.guessed
        self._refuse_go_implementers_unknown(qn, members)
        if not self.allow_external_override:
            self._refuse_external_overrides(qn, members)
        sites, unlocatable, old_name, label = self._collect_members(members)
        assert old_name is not None
        covered = {(s.path, s.line, s.col) for s in sites if s.resolution != _CHAIN}
        sites = [
            s
            for s in sites
            if s.resolution != _CHAIN or (s.path, s.line, s.col) not in covered
        ]
        self._stub_preserved: set[tuple[str, int, int]] = set()
        self._stub_reexport_all_paths: set[str] = set()
        self._decorator_proofs: dict[str, bytes] = {}
        sites.extend(self._pyi_stub_sites(qn, members, old_name, new_name, sites))
        self._refuse_unrewritable_sites(qn, members, old_name, sites, unlocatable)
        ambiguous = [
            s
            for s in sites
            if (s.resolution in AMBIGUOUS or s.resolution == _CHAIN)
            and not (self.allow_unique_heuristic and s.is_unique_name)
        ]
        imports = [
            (site, module)
            for member in members
            for site, module in self._import_sites(member, old_name)
        ]
        unplanned, companions = self._unplanned(
            sites, [site for site, _module in imports], members, old_name, label
        )
        unknown = [s for s in unplanned if s.resolution == _RECEIVER_UNKNOWN]
        if unknown and allow_heuristic:
            raise RenameRefused(
                f"Refusing to rename {qn}: {len(unknown)} use(s) of {old_name} may name another symbol ({_locations(unknown)}), and the graph has no site for them: a call through an object the source does not show to be of its class, or a name an import may bring in from a module it does not resolve. {self.heuristic_opt_in} does not rewrite them: check them by hand",
                ambiguous,
                unlocatable,
                unplanned,
            )
        if (ambiguous or unplanned) and not allow_heuristic:
            raise RenameRefused(
                _refusal_message(
                    qn,
                    old_name,
                    ambiguous,
                    unplanned,
                    len(unknown),
                    self.heuristic_opt_in,
                ),
                ambiguous,
                unlocatable,
                unplanned,
            )
        sites.extend(unplanned)
        if reserving := self._js_sites_reserving(
            sites, new_name
        ) + self._js_imports_reserving(imports, old_name, new_name):
            raise RenameRefused(
                f"Not a valid identifier: {new_name} is a reserved word in {get_language_for_extension(Path(reserving[0].path).suffix)} where {len(reserving)} use(s) sit ({_locations(reserving)})",
                reserving,
                unlocatable,
            )
        sites.extend(self._dotted_path_sites(members, old_name))
        if crossing := self._go_sites_losing_visibility(qn, sites, old_name, new_name):
            raise RenameRefused(
                f"Refusing to rename {qn} to {new_name}: a Go name starting with a lower-case letter is private to its package, and {len(crossing)} site(s) are in another package, where {new_name} would be undefined; keep the first letter upper-case or move those uses into the package first",
                crossing,
                unlocatable,
            )
        sites.extend(
            RenameSite(
                "import",
                site.path,
                site.line,
                site.col,
                module,
                cs.EdgeResolution.EXACT,
            )
            for site, module in imports
        )
        doc_mentions = tuple(self._doc_mentions(old_name))
        return RenameReport(
            qualified_name=qn,
            old_name=old_name,
            new_name=new_name,
            applied=False,
            transaction_id="",
            # `preview` and `apply` both replace this with the files the
            # transaction actually staged, and a refusal raises rather than
            # returning, so computing it here would run `_all_paths` (one
            # graph query per hierarchy member) for a value nothing reads.
            files=(),
            sites=tuple(sites),
            ambiguous=tuple(ambiguous),
            unlocatable=tuple(unlocatable),
            doc_mentions=doc_mentions,
            hierarchy=tuple(members),
            diff="",
            message=f"{len(sites)} site(s) would be rewritten",
            unplanned=tuple(unplanned),
            companions=companions,
        )

    @staticmethod
    def _stub_site_kind(item: StubSite) -> str:
        if item.in_string:
            return cs.RENAME_SITE_KIND_STRING
        if item.keep_alias:
            return "stub_keep_alias"
        return "stub" if item.rebinds_local else "stub_alias"

    def _collect_stub_sites(
        self,
        items: Iterable[StubSite],
        seen: set[tuple[str, int, int]],
        planned: list[RenameSite],
    ) -> None:
        for item in items:
            key = (item.path, item.line, item.col)
            if item.preserve_only:
                self._stub_preserved.add(key)
                continue
            if key in seen:
                continue
            seen.add(key)
            planned.append(
                RenameSite(
                    self._stub_site_kind(item),
                    item.path,
                    item.line,
                    item.col,
                    item.owner,
                    cs.EdgeResolution.EXACT,
                )
            )

    def _pyi_stub_sites(
        self,
        qn: str,
        members: list[str],
        old_name: str,
        new_name: str,
        existing: list[RenameSite],
    ) -> list[RenameSite]:
        """Exact sites in skipped sibling `.pyi` stubs and cross-stub re-exports (#3333)."""
        py_parser = load_parsers()[0].get(cs.SupportedLanguage.PYTHON)
        if py_parser is None:
            return []
        seen = {(s.path, s.line, s.col) for s in existing}
        planned: list[RenameSite] = []
        issues: list[str] = []
        unmatched_stubs: set[str] = set()
        for member in members:
            module_qn, module_path = self._module_of(member)
            if (
                not module_qn
                or not module_path
                or Path(module_path).suffix != cs.EXT_PY
            ):
                continue
            stubs = _stubs_of(self.repo_root, module_path)
            decl_scan = stub_declaration_sites(
                self.repo_root,
                stubs,
                member,
                module_qn,
                py_parser,
                new_name=new_name,
            )
            unmatched_stubs.update(decl_scan.unmatched)
            issues.extend(decl_scan.issues)
            reexport_scan = stub_reexport_sites(
                self.repo_root,
                self.project,
                module_qn,
                module_path,
                member,
                old_name,
                py_parser,
                new_name=new_name,
            )
            self._stub_reexport_all_paths.update(reexport_scan.reexporting_paths)
            issues.extend(reexport_scan.issues)
            self._collect_stub_sites(
                (*decl_scan.sites, *reexport_scan.sites), seen, planned
            )
        if issues:
            raise RenameRefused(
                f"Refusing to rename {qn} to {new_name}: {'; '.join(issues)}",
                [],
                [],
            )
        if unmatched_stubs:
            stub_list = ", ".join(sorted(unmatched_stubs))
            raise RenameRefused(
                f"Refusing to rename {qn}: sibling stub(s) {stub_list} contain no "
                f"matching declaration for `{old_name}`; update the stub manually "
                "before renaming",
                [],
                [],
            )
        return planned

    def _refuse_go_implementers_unknown(self, qn: str, members: list[str]) -> None:
        """Refuse when a Go interface whose implementers cgr cannot tell
        declares the members' name: the hierarchy cannot show what the
        rename must take along, so any part it leaves behind stops
        compiling."""
        unknown = _go_implementers_unknown(self.fetch_all, self.project, members)
        if unknown is None:
            return
        interface, why, name = unknown
        raise RenameRefused(
            "Refusing to rename {qn}: Go interface {interface} declares {name}, and cgr cannot tell which types implement it ({why}). A type that satisfies it through {name}, or the interface itself, could be left under the old name and stop compiling. Rename it by hand and run `go build ./...` and `go vet ./...` for each build".format(
                qn=qn,
                interface=interface,
                name=name,
                why=cs.RENAME_GO_IMPLEMENTERS_UNKNOWN_WHY.get(
                    why, "its implementers are unknown"
                ),
            ),
            [],
            [],
        )

    def _collect_members(
        self, members: list[str]
    ) -> tuple[list[RenameSite], list[str], str | None, str | None]:
        """Every member's sites and unlocatable uses, with the first name and
        label a member reports."""
        sites: list[RenameSite] = []
        unlocatable: list[str] = []
        old_name: str | None = None
        label: str | None = None
        for member in members:
            member_sites, member_unlocatable, member_name, member_label = self._collect(
                member
            )
            old_name = old_name or member_name
            label = label or member_label
            sites.extend(member_sites)
            unlocatable.extend(member_unlocatable)
        return sites, unlocatable, old_name, label

    def _identifier_refusal(self, qn: str, new_name: str) -> str | None:
        """Why `new_name` cannot name the definition, or None.

        Held to the definition's language: Unicode identifiers (`Größe`,
        `数据`) are valid nearly everywhere and `$` is valid in JS/TS, Java,
        Scala and Dart, yet an ASCII-only first character refused both while
        `aünï` passed; and a reserved word passed this check only to fail
        the post-rewrite parse, if that parse failed at all (issue #3225).
        """
        found = graph_query.definition(self.fetch_all, self.project, qn, None)
        path = found["path"]
        language = get_language_for_extension(Path(path).suffix) if path else None
        if not _is_spelled_for(language, new_name):
            return cs.RENAME_BAD_NAME.format(name=new_name)
        if (
            language == cs.SupportedLanguage.PYTHON
            and (normal := unicodedata.normalize("NFKC", new_name)) != new_name
        ):
            # Python binds the normalised name, but `__all__`, a patch target
            # or a keyword argument keep the spelling: `K` (Kelvin) binds
            # `K`, and `__all__ = ["K"]` names nothing.
            return cs.RENAME_PY_NORMALISED_NAME.format(name=new_name, normal=normal)
        if language is None or (
            language in _RESERVED_METHOD_NAME_LANGUAGES
            and found["label"] == cs.NodeLabel.METHOD.value
        ):
            return None
        reserved = _RESERVED_WORDS.get(language, frozenset())
        if language in _RESERVED_METHOD_NAME_LANGUAGES and path is not None:
            reserved = reserved | self._js_reserved_here(found, language, path)
        if new_name in reserved:
            return cs.RENAME_RESERVED_WORD.format(name=new_name, language=language)
        return None

    def _js_reserved_here(
        self,
        found: graph_query.DefinitionRow,
        language: cs.SupportedLanguage,
        path: str,
    ) -> frozenset[str]:
        """The JS/TS words reserved only in some code that the definition's
        name sits in.

        Strict code (a module, a class, a "use strict" prologue, TypeScript)
        reserves `let`, `static`, `yield` and the rest; a module or an async
        body reserves `await`; a generator body `yield`; a `let`/`const`
        declaration `let`. A CommonJS script may name a function `await` or
        `let`, so those were refused there before they could fail.
        """
        file = self._js_file(path, language)
        if file is None:
            return frozenset()
        token = (
            _name_token(
                file.source,
                language,
                found["start_line"],
                found["end_line"] or found["start_line"],
                found["name"],
            )
            if found["name"] and found["start_line"]
            else None
        )
        node = file.token_at(token[0], token[1]) if token is not None else None
        return _js_words_at(
            file,
            node,
            binding=True,
            is_class=found["label"] == cs.NodeLabel.CLASS.value,
        )

    def _js_file(self, path: str, language: cs.SupportedLanguage) -> _JsFile | None:
        parser = load_parsers()[0].get(language)
        if parser is None:
            return None
        try:
            source = (self.repo_root / path).read_bytes()
        except OSError:
            source = b""
        root = parser.parse(grammar_bytes(source, language, Path(path))).root_node
        suffix = Path(path).suffix
        package_type = (
            self._package_type(path) if suffix not in _JS_SCRIPT_SUFFIXES else None
        )
        module = (
            suffix in _JS_MODULE_SUFFIXES
            or any(child.type in _JS_MODULE_STATEMENTS for child in root.named_children)
            or package_type == "module"
            # Node detects a module from module-only syntax in a file no
            # extension or package type calls CommonJS.
            or (
                suffix not in _JS_SCRIPT_SUFFIXES
                and package_type != "commonjs"
                and _js_has_module_syntax(root)
            )
        )
        strict = (
            module
            or language != cs.SupportedLanguage.JS
            or _js_opens_with_use_strict(root, source)
        )
        return _JsFile(root, source, module, strict)

    def _package_type(self, path: str) -> str | None:
        """The `type` of the package.json nearest the file, as Node reads it
        to tell a `.js` module (`"type": "module"`) from a script."""
        root = self.repo_root.resolve()
        directory = (self.repo_root / path).resolve().parent
        while directory.is_relative_to(root):
            manifest = directory / cs.DEP_FILE_PACKAGE_JSON
            if manifest.is_file():
                try:
                    data = json.loads(manifest.read_text(encoding=cs.ENCODING_UTF8))
                except (OSError, ValueError):
                    return None
                kind = data.get(cs.KEY_TYPE) if isinstance(data, dict) else None
                return kind if isinstance(kind, str) else None
            if directory == root:
                break
            directory = directory.parent
        return None

    def _js_imports_reserving(
        self,
        imports: list[tuple[ImportSite, str]],
        old_name: str,
        new_name: str,
    ) -> list[RenameSite]:
        """JS/TS imports that bind the symbol under its own name, where the
        new name may not be bound: `import { fetch }` would become
        `import { await }`, which no module accepts, and `const { fetch } =
        require(...)` `const { let }`, which no code does. One with an alias
        (`import { fetch as run }`, `{ fetch: run }`) keeps its local name
        and is not one, nor is a re-export, which binds none."""
        if (
            new_name
            not in _JS_CONTEXT_RESERVED_WORDS | cs.JS_STRICT_RESTRICTED_BINDINGS
        ):
            return []
        files: dict[str, _JsFile | None] = {}
        found: list[RenameSite] = []
        for site, module in imports:
            language = get_language_for_extension(Path(site.path).suffix)
            if language not in _RESERVED_METHOD_NAME_LANGUAGES or site.alias not in (
                None,
                old_name,
            ):
                continue
            if site.path not in files:
                files[site.path] = self._js_file(site.path, language)
            file = files[site.path]
            if file is None:
                continue
            if _js_import_reserves(file, site, old_name, new_name):
                found.append(
                    RenameSite("import", site.path, site.line, site.col, module, None)
                )
        return found

    def _js_sites_reserving(
        self, sites: list[RenameSite], new_name: str
    ) -> list[RenameSite]:
        """JS/TS uses of the symbol where `new_name` is reserved.

        A CommonJS script may define `function await() {}`, but its
        `fetch(1)` inside an async function becomes `await(1)`: still valid,
        and no longer a call. The same holds for `yield` in a generator and
        every strict-only word in a module that imports the function.
        """
        if new_name not in _JS_CONTEXT_RESERVED_WORDS:
            return []
        files: dict[str, _JsFile | None] = {}
        found: list[RenameSite] = []
        for site in sites:
            language = get_language_for_extension(Path(site.path).suffix)
            if (
                site.kind == "definition"
                or language not in _RESERVED_METHOD_NAME_LANGUAGES
            ):
                continue
            if site.path not in files:
                files[site.path] = self._js_file(site.path, language)
            file = files[site.path]
            node = file.token_at(site.line, site.col) if file is not None else None
            # `{ fetch }` reads `fetch` too: its key stays, its value is the
            # rewritten use (`{ fetch: yield }`).
            if (
                file is None
                or node is None
                or node.type not in _JS_VALUE_REFERENCE_TYPES
                or _js_is_member_name(node)
            ):
                continue
            if new_name in _js_words_at(file, node, binding=False, is_class=False):
                found.append(site)
        return found

    def _refuse_external_overrides(self, qn: str, members: list[str]) -> None:
        """Refuse a rename that would silently stop an override (issue #3226).

        The graph's override hierarchy holds project methods only, so
        renaming it whole keeps those consistent. A member that overrides a
        library base (`Thread.run`, `TestCase.setUp`), declares an override
        the project does not define (`@Override toString()`), or is a Python
        protocol method is called by code outside the project under its old
        name: after the rename nothing calls it, and no site shows why.
        """
        prefix = f"{self.project}{cs.SEPARATOR_DOT}"
        facts = {
            member: row
            for member in members
            for row in self.fetch_all(
                cq.CYPHER_RENAME_OVERRIDE_FACTS,
                {cs.KEY_PROJECT_PREFIX: prefix, cs.KEY_QN: member},
            )[:1]
        }
        # A class that defines a member of the hierarchy answers for the
        # supertypes above it through that member's own facts.
        owners = {
            owner
            for row in facts.values()
            if isinstance(owner := row.get(cs.RENAME_FACT_OWNER), str)
        }
        reasons = [
            reason
            for member, row in facts.items()
            if (reason := self._member_override_reason(member, row, owners, prefix))
            is not None
        ]
        if reasons:
            raise RenameRefused(
                "Refusing to rename {qn}: {reasons}. The renamed method would no longer override it, and nothing would call it in its place; pass {option} to rename it anyway".format(
                    qn=qn,
                    reasons="; ".join(reasons),
                    option=self.external_override_opt_in,
                ),
                [],
                [],
            )

    def _member_override_reason(
        self, member: str, row: ResultRow, owners: set[str], prefix: str
    ) -> str | None:
        """Why renaming `member` would stop it answering something outside
        the project, or None."""
        owner = row.get(cs.RENAME_FACT_OWNER)
        if not isinstance(owner, str):
            return _external_override_reason(member, row)
        row = dict(row)
        # A display, not the bare `sorted` list: the row's lists hold
        # `ResultScalar`, and a `list[str]` is not one (lists are invariant).
        row[cs.RENAME_FACT_OUTSIDE_SUPERTYPES] = [
            *sorted(self._outside_supertypes(owner, owners, prefix))
        ]
        if (reason := _external_override_reason(member, row)) is not None:
            return reason
        name = str(row.get(cs.KEY_NAME) or member.rsplit(cs.SEPARATOR_DOT, 1)[-1])
        return self._inherited_contract_reason(member, name, owner, owners, prefix)

    def _inherited_contract_reason(
        self, qn: str, name: str, owner: str, owners: set[str], prefix: str
    ) -> str | None:
        """Why a project class that inherits `qn` needs its name, or None.

        `Task extends Base implements Runnable` declares no `run()`: the one
        it inherits from `Base` implements `Runnable`, so renaming `Base.run()`
        leaves `Task` owing it, though `Base` itself implements nothing. A
        class that declares a member of the hierarchy answers for itself and
        the classes below it. Only a JDK contract method's name can be owed
        this way, so other names skip the walk.
        """
        if not any(name in names for names in cs.JAVA_STDLIB_CONTRACT_METHODS.values()):
            return None
        seen = {owner}
        frontier = [owner]
        while frontier:
            step: list[str] = []
            for row in self.fetch_all(
                cq.CYPHER_RENAME_SUBTYPES,
                {cs.KEY_PROJECT_PREFIX: prefix, cs.KEY_QNS: frontier},
            ):
                subclass = row.get(cs.KEY_QUALIFIED_NAME)
                if not isinstance(subclass, str) or subclass in seen | owners:
                    continue
                seen.add(subclass)
                declaring = _contract_declarers(
                    name, sorted(self._outside_supertypes(subclass, owners, prefix))
                )
                if declaring:
                    return f"{qn} is inherited by {subclass}, which implements {name} of {cs.SEPARATOR_COMMA_SPACE.join(declaring)}, outside the project, through it"
                step.append(subclass)
            frontier = step
        return None

    def _outside_supertypes(self, owner: str, stops: set[str], prefix: str) -> set[str]:
        """The supertypes outside the project that `owner` extends or
        implements, directly or through project classes up its chain.

        `Task extends Bridge` and `Bridge implements Runnable`: renaming
        `Task.run` with its project base `Base.run` leaves `Task` owing
        `Runnable.run`. The walk does not climb past a class in `stops`,
        which defines a member of the hierarchy itself.
        """
        outside: set[str] = set()
        seen = {owner}
        frontier = [owner]
        while frontier:
            step: list[str] = []
            for row in self.fetch_all(
                cq.CYPHER_RENAME_SUPERTYPES,
                {cs.KEY_PROJECT_PREFIX: prefix, cs.KEY_QNS: frontier},
            ):
                supertype = row.get(cs.RENAME_FACT_SUPERTYPE)
                if not isinstance(supertype, str) or supertype in seen:
                    continue
                seen.add(supertype)
                labels = row.get(cs.KEY_LABELS)
                if not supertype.startswith(prefix) or (
                    isinstance(labels, list)
                    and cs.NodeLabel.EXTERNAL_MODULE.value in labels
                ):
                    outside.add(supertype)
                elif supertype not in stops:
                    step.append(supertype)
            frontier = step
        return outside

    def _dotted_path_sites(self, members: list[str], old_name: str) -> list[RenameSite]:
        """Strings spelling a member's whole import path, at its name.

        `mock.patch("pkg.core.helper")`, `monkeypatch.setattr("pkg.mod.fn")`
        and a `[project.scripts]` entry point `"pkg.core:main"` name the
        definition by path, not by a code reference, so the rename rewrote
        every code site and left them: the patching test raised
        `AttributeError` and the console script pointed nowhere (issue
        #2810). Only a string that IS the path, a whole string literal or
        config value, is a site; a longer path, another module's, a bare name
        or prose around the path stays as written. So does a path another
        module of the repository spells too (`apps/b/pkg/core.py` beside
        `apps/a/pkg/core.py`), unless the file sits under this module's
        import root and not under the other's.
        """
        spelled = self._spelled_import_paths(members, old_name)
        if not spelled:
            return []
        longest_first = sorted(spelled, key=len, reverse=True)
        alternatives = "|".join(re.escape(path) for path in longest_first)
        entry_points = "|".join(
            re.escape(path)
            for path in longest_first
            if cs.RENAME_ENTRY_POINT_SEPARATOR in path
        )
        quoted = re.compile(rf"""(["'])(?P<path>{alternatives})\1""")
        bare = re.compile(rf"(?<![\w.:])(?P<path>{entry_points})(?![\w.:])")
        files = self._string_site_files()
        rivals = self._rival_roots(files, spelled)
        name_length = len(old_name.encode(cs.ENCODING_UTF8))
        found: dict[tuple[str, int, int], RenameSite] = {}
        for file in files:
            rel = PurePosixPath(file.relative_to(self.repo_root).as_posix())
            try:
                raw = file.read_bytes()
            except OSError:
                continue
            # The view the patcher edits: a Python file declaring Latin-1 is
            # its UTF-8 text, where `é` is two bytes, so a column counted in
            # the file's own bytes misses the name there.
            source, _codec = python_source_view(
                raw, get_language_for_extension(file.suffix), file
            )
            patterns = [(quoted, False)]
            if file.suffix in cs.RENAME_BARE_ENTRY_POINT_SUFFIXES:
                patterns.append((bare, True))
            for path, end in _whole_value_paths(source, file.suffix, patterns):
                spelling = spelled[path]
                if not _owns_spelling(rel, spelling, rivals.get(spelling.module, [])):
                    continue
                line, col = byte_to_line_col(source, end - name_length)
                found.setdefault(
                    (rel.as_posix(), line, col),
                    RenameSite(
                        cs.RENAME_SITE_KIND_STRING,
                        rel.as_posix(),
                        line,
                        col,
                        spelling.member,
                        cs.EdgeResolution.EXACT,
                    ),
                )
        return list(found.values())

    def _spelled_import_paths(
        self, members: list[str], old_name: str
    ) -> dict[str, _Spelling]:
        """Each dotted (`pkg.core.helper`) and entry point (`pkg.core:helper`)
        path spelling a Python member, mapped to that member."""
        spelled: dict[str, _Spelling] = {}
        for member in members:
            module_qn, module_path = self._module_of(member)
            inner = member.removeprefix(f"{module_qn}{cs.SEPARATOR_DOT}")
            if (
                module_path is None
                or inner == member
                or inner.rsplit(cs.SEPARATOR_DOT, 1)[-1] != old_name
                or get_language_for_extension(Path(module_path).suffix)
                != cs.SupportedLanguage.PYTHON
            ):
                continue
            for import_path, root in self._python_import_paths(module_path):
                spelling = _Spelling(member, module_path, import_path, root)
                spelled[f"{import_path}{cs.SEPARATOR_DOT}{inner}"] = spelling
                spelled[f"{import_path}{cs.RENAME_ENTRY_POINT_SEPARATOR}{inner}"] = (
                    spelling
                )
        return spelled

    def _rival_roots(
        self, files: list[Path], spelled: dict[str, _Spelling]
    ) -> dict[str, list[PurePosixPath]]:
        """The import roots from which another Python file of the repository
        is a spelled module path too, by that path."""
        modules = {spelling.module for spelling in spelled.values()}
        own = {spelling.path for spelling in spelled.values()}
        tails = {module.rsplit(cs.SEPARATOR_DOT, 1)[-1] for module in modules}
        rivals: dict[str, list[PurePosixPath]] = {}
        for file in files:
            rel = file.relative_to(self.repo_root).as_posix()
            stem = file.parent.name if file.stem == cs.PY_PACKAGE_INIT else file.stem
            if file.suffix != cs.EXT_PY or rel in own or stem not in tails:
                continue
            for import_path, root in self._python_import_paths(rel):
                if import_path in modules:
                    rivals.setdefault(import_path, []).append(root)
        return rivals

    def _string_site_files(self) -> list[Path]:
        # The indexer's own walk, under the repository's `.cgrignore` and
        # `.gitignore`: a file the project leaves out (a saved fixture) is not
        # the rename's to edit. It prunes `node_modules` and virtualenvs as it
        # goes, and skips a symlink, whose in-repository target is walked as
        # itself and patched once.
        ignore = load_ignore_patterns(self.repo_root)
        return [
            Path(directory) / name
            for directory, name, _rel in walk_eligible_files(
                self.repo_root, ignore.exclude or None, ignore.unignore or None
            )
            if Path(name).suffix in cs.RENAME_STRING_SUFFIXES
        ]

    def _python_import_paths(self, module_path: str) -> list[tuple[str, PurePosixPath]]:
        """The dotted names a Python file imports as, one per import root,
        with that root.

        A root is the repository or a directory that is not itself a package,
        so `src/pkg/core.py` imports as `pkg.core` (and `src.pkg.core`), and
        `pkg/core.py` as `pkg.core`.
        """
        parts = list(Path(module_path).with_suffix("").parts)
        if parts and parts[-1] == cs.PY_PACKAGE_INIT:
            parts.pop()
        paths: list[tuple[str, PurePosixPath]] = []
        for start in range(len(parts)):
            root = self.repo_root.joinpath(*parts[:start])
            if start and (root / f"{cs.PY_PACKAGE_INIT}.py").is_file():
                continue
            paths.append(
                (cs.SEPARATOR_DOT.join(parts[start:]), PurePosixPath(*parts[:start]))
            )
        return paths

    def _go_sites_losing_visibility(
        self, qn: str, sites: list[RenameSite], old_name: str, new_name: str
    ) -> list[RenameSite]:
        """Go sites outside the definition's package when the rename unexports.

        Go reads an identifier's first letter as its visibility: `Slug` is
        exported, `slug` is private to its package. Renaming one to the other
        rewrote `strs.Slug(...)` in package `main` to `strs.slug(...)`, which
        no build accepts, and every postcondition passed (issue #2813). A
        package is a directory, except that an external test package
        (`package strs_test`) beside it sees only exported names.
        """
        if not old_name[:1].isupper() or new_name[:1].isupper():
            return []
        home = next(
            (
                self._go_package(s.path)
                for s in sites
                if s.kind == "definition" and s.owner == qn and _is_go_path(s.path)
            ),
            None,
        )
        if home is None:
            return []
        return [
            s for s in sites if _is_go_path(s.path) and self._go_package(s.path) != home
        ]

    def _go_package(self, rel_path: str) -> str:
        return _go_package_key(rel_path, package_clause(self.repo_root / rel_path))

    def _python_decorator_reexports(
        self, imports: list[ImportSite], definition: str, old_name: str
    ) -> tuple[tuple[tuple[str, bool], ...], dict[str, bytes]]:
        packages: dict[str, bool] = {}
        sources: dict[str, bytes] = {}
        patcher = Patcher(self.repo_root)
        for site in imports:
            if Path(site.path).name != cs.PY_PACKAGE_INIT_FILES[
                0
            ] or site.alias not in (None, old_name):
                continue
            try:
                parsed = ast.parse(patcher.source(site.path).decode(cs.ENCODING_UTF8))
            except (SyntaxError, ValueError):
                packages[site.path] = False
                sources.pop(site.path, None)
                continue
            proven = _proves_python_reexport(
                parsed, site, module_key(definition), old_name
            ) and packages.get(site.path, True)
            packages[site.path] = proven
            if proven:
                sources[site.path] = patcher.raw_source(site.path)
            else:
                sources.pop(site.path, None)
        return tuple(sorted(packages.items())), sources

    def _record_decorator_proofs(
        self,
        sites: list[RenameSite],
        decorator_sources: dict[str, bytes],
        reexport_sources: dict[str, bytes],
    ) -> None:
        promoted = {s.path for s in sites if s.kind == "decorator"}
        if not promoted:
            return
        proofs = {
            path: decorator_sources[path]
            for path in promoted
            if path in decorator_sources
        }
        proofs.update(reexport_sources)
        self._decorator_proofs = proofs

    def _partition_leftover(
        self,
        sites: list[RenameSite],
        leftover: list[Occurrence],
        foreign: set[str],
        chosen: set[str],
        namesakes: _Namesakes,
    ) -> list[RenameSite]:
        unplanned: list[RenameSite] = []
        for occurrence in leftover:
            if not _is_eligible_occurrence(occurrence, foreign, chosen, namesakes):
                continue
            site = RenameSite(
                "call" if occurrence.called else "reference",
                occurrence.path,
                occurrence.line,
                occurrence.col,
                base_module_qn(Path(occurrence.path), self.project),
                _UNPLANNED if occurrence.certain else _RECEIVER_UNKNOWN,
            )
            if occurrence.proven_decorator:
                sites.append(
                    site._replace(kind="decorator", resolution=cs.EdgeResolution.EXACT)
                )
            else:
                unplanned.append(site)
        return unplanned

    def _unplanned(
        self,
        sites: list[RenameSite],
        imports: list[ImportSite],
        hierarchy: list[str],
        old_name: str,
        label: str | None,
    ) -> tuple[list[RenameSite], tuple[str, ...]]:
        """Occurrences of `old_name` in code that the plan does not cover,
        and the graph's symbols for the target's declarations among them
        (see `RenameReport.companions`).

        The graph's sites are the plan, so an occurrence none of them covers
        is one the index never saw: renaming around it leaves it under the
        old name, and the build breaks while the rename reports success
        (issue #2564). An occurrence the graph gives to ANOTHER symbol of the
        same name is not one: that symbol keeps its name.
        """
        definitions = [s for s in sites if s.kind == "definition"]
        definition = definitions[0].path
        language = get_language_for_extension(Path(definition).suffix)
        if language is None:
            return [], ()
        kind = _target_kind(label)
        target, reexport_sources = self._occurrence_target(
            definitions, definition, language, kind, imports, hierarchy, old_name
        )
        planned = {(s.path, s.line, s.col) for s in sites} | getattr(
            self, "_stub_preserved", set()
        )
        statements = [_statement(site) for site in imports]
        decorator_sources: dict[str, bytes] = {}
        leftover = [
            occurrence
            for occurrence in find_occurrences(
                self.repo_root, target, proof_sources=decorator_sources
            )
            if (occurrence.path, occurrence.line, occurrence.col) not in planned
            and not _inside(occurrence, statements)
        ]
        if not leftover:
            return [], ()
        foreign = self._foreign_paths(hierarchy, label)
        chosen = (
            self._chosen_paths(hierarchy, old_name)
            if language in cs.JS_TS_LANGUAGES and kind is not cs.RenameTargetKind.METHOD
            else set()
        )
        namesakes = self._namesakes(old_name, hierarchy, target)
        unplanned = self._partition_leftover(
            sites, leftover, foreign, chosen, namesakes
        )
        self._record_decorator_proofs(sites, decorator_sources, reexport_sources)
        positions = {(s.path, s.line, s.col) for s in unplanned}
        companions = tuple(
            other
            for other, position in namesakes.companions.items()
            if position in positions
        )
        return unplanned, companions

    def _occurrence_target(
        self,
        definitions: list[RenameSite],
        definition: str,
        language: cs.SupportedLanguage,
        kind: cs.RenameTargetKind,
        imports: list[ImportSite],
        hierarchy: list[str],
        old_name: str,
    ) -> tuple[Target, dict[str, bytes]]:
        owners = (
            _lua_table_owners(hierarchy, self.project, definition)
            if language == cs.SupportedLanguage.LUA
            and kind is cs.RenameTargetKind.FUNCTION
            else _owners(hierarchy)
        )
        owner_paths = frozenset(s.path for s in definitions)
        rivals = (
            self._rivals(hierarchy, owner_paths)
            if kind is cs.RenameTargetKind.METHOD
            else frozenset()
        )
        python_reexports, reexport_sources = (
            self._python_decorator_reexports(imports, definition, old_name)
            if language is cs.SupportedLanguage.PYTHON
            and kind is cs.RenameTargetKind.FUNCTION
            else ((), {})
        )
        return (
            Target(
                old_name,
                language,
                kind,
                definition,
                owners,
                owner_paths,
                rivals,
                frozenset((s.path, s.line, s.col) for s in definitions),
                python_reexports=python_reexports,
            ),
            reexport_sources,
        )

    def _rivals(
        self, hierarchy: list[str], owner_paths: frozenset[str]
    ) -> frozenset[tuple[str, str]]:
        """Every other symbol of the project named like a class a method is
        declared in, with its file: what `Cache` may mean when it is not
        the method's class."""
        classes = {_owner_class(member) for member in hierarchy}
        rivals: set[tuple[str, str]] = set()
        for name in _owners(hierarchy):
            for symbol in graph_query.resolve(self.fetch_all, self.project, name):
                path = symbol["path"]
                if (
                    path is not None
                    and path not in owner_paths
                    and symbol["qualified_name"] not in classes
                    and not _declares_one_of(path, owner_paths)
                ):
                    rivals.add((name, path))
        return frozenset(rivals)

    def _chosen_paths(self, hierarchy: list[str], old_name: str) -> set[str]:
        """JS/TS files whose bare `old_name` is a name of their own for the
        target: a default import (`import mul from`), or a barrel's chosen
        name for it (`export { default as Widget } from`) imported from
        that barrel. The plan leaves those files' sites as they are
        (`_js_import_bound`), so the cross-check leaves their bare
        occurrences too; a file that also imports the target by its own
        name is still held to it."""
        paths: set[str] = set()
        for member in hierarchy:
            by_name, aliased, _star_bound = self._js_name_bindings(member, old_name)
            paths.update(aliased - by_name)
        return paths

    def _foreign_paths(self, hierarchy: list[str], label: str | None) -> set[str]:
        """Files whose sites the graph gives to a project whose name extends
        this one: the plan leaves them alone (#1989), so its cross-check
        does too. The reads are scoped to the target's label as the plan's
        are, since a TS type and a value share one name (issue #2520)."""
        owns = graph_query._owner_check(self.fetch_all, self.project)
        paths: set[str] = set()
        for member in hierarchy:
            params = {
                cs.KEY_PROJECT_PREFIX: f"{self.project}{cs.SEPARATOR_DOT}",
                cs.KEY_QN: member,
                cs.KEY_LABEL: label,
            }
            for query in (
                cq.CYPHER_GRAPH_CALLERS,
                cq.CYPHER_GRAPH_REFERENCES,
                cq.CYPHER_GRAPH_TYPE_EDGES,
            ):
                paths.update(
                    path
                    for row in self.fetch_all(query, params)
                    if not owns(str(row.get(cs.KEY_QUALIFIED_NAME) or ""))
                    and isinstance(path := row.get(cs.KEY_PATH), str)
                )
        return paths

    def _refuse_unrewritable_sites(
        self,
        qn: str,
        members: list[str],
        old_name: str,
        sites: list[RenameSite],
        unlocatable: list[str],
    ) -> None:
        """Refuse a rename whose planned sites cannot all be rewritten.

        `allow_heuristic` opts into guessed sites, and none of these is a
        guess: each is a known site the rename would leave behind or break.
        """
        structural = [s for s in sites if s.resolution == _STRUCTURAL]
        if structural:
            raise RenameRefused(
                f"Cannot rename {qn}: {len(structural)} structural edge(s) (inherits, accepts, returns) carry no rewrite site, so the rename would leave them pointing at the old name",
                structural,
                unlocatable,
            )
        requests = [s for s in sites if s.resolution == _FIXTURE_REQUEST]
        if requests:
            owners = [site.owner for site in requests]
            shown = cs.SEPARATOR_COMMA_SPACE.join(owners[: cs.RENAME_UNPLANNED_SHOWN])
            if len(owners) > cs.RENAME_UNPLANNED_SHOWN:
                shown = f"{shown}, and {len(owners) - cs.RENAME_UNPLANNED_SHOWN} more"
            raise RenameRefused(
                f'Cannot rename {qn}: {len(owners)} test(s) or fixture(s) request the pytest fixture as {old_name}, through a parameter or a mark ({shown}), and would no longer find it; give its decorator name="{old_name}" first, which keeps the name they request',
                requests,
                unlocatable,
            )
        # Every graph-known occurrence without a rewrite location blocks,
        # whatever bound it: `allow_heuristic` accepts rewriting through a
        # guessed site, not leaving a known one under the old name.
        siteless = [s for s in sites if s.kind == "unlocatable"]
        if siteless:
            raise RenameRefused(
                f"Cannot rename {qn}: {len(siteless)} graph-known site(s) carry no rewrite location, so the rename would leave them under the old name",
                siteless,
                unlocatable,
            )
        if shared := self._sites_another_namesake_binds(members, old_name, sites):
            raise RenameRefused(
                f"Refusing to rename {qn}: {len(shared)} site(s) also name another definition of {old_name} the graph binds there ({_locations(shared)}); rewriting them would leave that definition's users without the name",
                shared,
                unlocatable,
            )

    def _sites_another_namesake_binds(
        self, hierarchy: list[str], old_name: str, sites: list[RenameSite]
    ) -> list[RenameSite]:
        """C/C++ use sites the graph also binds to another definition of
        `old_name`.

        A header expanded in two translation units binds one `LIMIT` token
        to `a.h`'s `#define LIMIT` in one and to `b.h`'s in the other, and
        the hybrid frontend records both, at that one site. Rewriting the
        token for one leaves the other's units without the name.
        """
        definitions = [s.path for s in sites if s.kind == "definition"]
        if not definitions or not all(
            get_language_for_extension(Path(path).suffix) in cs.C_FAMILY_LANGUAGES
            for path in definitions
        ):
            return []
        # An overload fan-out's guessed sibling is the ambiguity
        # `allow_heuristic` decides, not a second definition. A function-like
        # macro's use keeps tree-sitter's `heuristic` label over libclang's
        # `exact` one, so only the fan-out label is left out.
        uses = {
            (s.path, s.line, s.col): s
            for s in sites
            if s.kind != "definition" and s.resolution != cs.EdgeResolution.OVERLOAD
        }
        if not uses:
            return []
        shared: dict[tuple[str, int, int], RenameSite] = {}
        for symbol in graph_query.resolve(self.fetch_all, self.project, old_name):
            other = symbol["qualified_name"]
            if other in hierarchy:
                continue
            try:
                other_sites, _unlocatable, _name, _label = self._collect(other)
            except (RenameRefused, PatcherError):
                continue
            for site in other_sites:
                position = (site.path, site.line, site.col)
                if (
                    site.kind != "definition"
                    and site.resolution != cs.EdgeResolution.OVERLOAD
                    and position in uses
                ):
                    shared.setdefault(position, uses[position])
        return [shared[position] for position in sorted(shared)]

    def _namesakes(
        self, old_name: str, hierarchy: list[str], target: Target
    ) -> _Namesakes:
        """Where the graph writes `old_name` for a symbol outside `hierarchy`:
        each same-named definition's own name, every site the graph gives it
        and the import statements binding it, as a rename of that symbol
        would collect them. A symbol that is the target's declaration in a
        `.d.ts` beside its module is the target's, not another one."""
        namesakes = _Namesakes(set(), [], [], {})
        for symbol in graph_query.resolve(self.fetch_all, self.project, old_name):
            other = symbol["qualified_name"]
            if other in hierarchy:
                continue
            try:
                other_sites, _unlocatable, _name, _label = self._collect(other)
                other_imports = self._import_sites(other, old_name)
            except (RenameRefused, PatcherError):
                # Its definition or one of its sites cannot be located in the
                # tree: what it would cover stays unplanned, since refusing
                # over a namesake's stale graph is safer than crediting it
                # with an occurrence that may be ours.
                continue
            declared = next((s for s in other_sites if s.kind == "definition"), None)
            if declared is not None and declares_target(
                self.repo_root, target, declared.path, declared.line, declared.col
            ):
                namesakes.companions[other] = (
                    declared.path,
                    declared.line,
                    declared.col,
                )
                continue
            namesakes.positions.update((s.path, s.line, s.col) for s in other_sites)
            for site, _module in other_imports:
                namesakes.statements.append(_statement(site))
                # `from other import helper` makes every bare `helper` where
                # it binds the other symbol's: the whole file at module
                # level, the function around it inside one.
                if site.alias == old_name and (
                    scope := binding_scope(
                        self.repo_root, site.path, site.line, site.col
                    )
                ):
                    namesakes.bound.append((site.path, scope[0], scope[1]))
        return namesakes

    def _all_paths(self, hierarchy: list[str], old_name: str) -> set[str]:
        """Python modules whose `__all__` may list the name: the defining
        module of each module-level member and its `.pyi` stubs, plus the
        modules importing it."""
        paths: set[str] = set()
        for member in hierarchy:
            module_qn, module_path = self._module_of(member)
            if member != f"{module_qn}{cs.SEPARATOR_DOT}{old_name}":
                continue
            if module_path:
                paths.add(module_path)
                paths.update(_stubs_of(self.repo_root, module_path))
            paths.update(site.path for site, _m in self._import_sites(member, old_name))
        return {
            path
            for path in paths
            if get_language_for_extension(Path(path).suffix)
            == cs.SupportedLanguage.PYTHON
        }

    def _patch_site(
        self, patcher: Patcher, site: RenameSite, old_name: str, new_name: str
    ) -> None:
        if site.kind == cs.RENAME_SITE_KIND_STRING:
            _replace_in_string(patcher, site, old_name, new_name)
            return
        if site.kind == "stub_keep_alias":
            patcher.replace_identifier_at(
                site.path,
                site.line,
                site.col,
                old_name,
                f"{new_name} as {old_name}",
            )
            return
        patcher.replace_identifier_at(
            site.path, site.line, site.col, old_name, new_name
        )

    def _verify_decorator_proofs(self, patcher: Patcher) -> None:
        for path, expected in getattr(self, "_decorator_proofs", {}).items():
            if patcher.raw_source(path) != expected:
                raise RenameRefused(cs.EDIT_CONFLICT.format(path=path), [], [])

    def _stage(
        self, report: RenameReport, new_name: str
    ) -> tuple[EditTransaction, dict[str, object], list[str]]:
        """Patch every site into a transaction; nothing touches the tree."""
        old_name = report.old_name
        # Beside the import rewrite it guards, before anything is patched.
        self._refuse_twin_bound_imports(report)
        patcher = Patcher(self.repo_root)
        done: set[tuple[str, int, int]] = set()
        try:
            self._verify_decorator_proofs(patcher)
            for site in report.sites:
                key = (site.path, site.line, site.col)
                if key in done or site.kind in ("unlocatable", "import"):
                    continue
                done.add(key)
                self._patch_site(patcher, site, old_name, new_name)
            rewriter = ImportRewriter(self.repo_root, patcher)
            import_sites = [
                site
                for member in report.hierarchy
                for site, _module in self._import_sites(member, old_name)
            ]
            rewriter.retarget(
                import_sites,
                SymbolMove(
                    old_name, ANY_MODULE, ANY_MODULE, new_name=new_name, rebind=True
                ),
            )
            # `__all__` entries live in the defining module and in any Python
            # module re-exporting the name (a package `__init__`); only a
            # module-level member can be listed there.
            # Record HOW MANY entries each file had rewritten. The restoration
            # check needs to know what this rename touched, not what the file
            # contains: a whole-file existence question cannot answer a per-site
            # one, and both earlier phrasings of that check failed for exactly
            # that reason -- "does the old name appear anywhere" accepted a
            # partial undo, and "does the new name appear anywhere" rejected a
            # complete one when the new name was ALREADY exported before the
            # rename ran (Greptile and CGR-3, PR #1547).
            self._all_rewrites = {}
            all_paths = self._all_paths(list(report.hierarchy), old_name)
            if all_paths:
                all_paths.update(s.path for s in report.sites if s.kind == "stub")
                all_paths.update(self._stub_reexport_all_paths)
            for path in sorted(all_paths):
                offsets = rewriter.rename_in_all(path, old_name, new_name)
                if offsets:
                    self._all_rewrites[path] = offsets
        except PatcherError as error:
            raise RenameRefused(str(error), [], []) from error
        tx = EditTransaction(self.repo_root, project=self.project)
        try:
            results = patcher.stage_into(
                tx, check_unchanged=bool(getattr(self, "_decorator_proofs", None))
            )
        except (PatcherError, TransactionConflict) as error:
            # A new name the file's declared encoding cannot hold (#2901),
            # or a proof input modified concurrently before staging.
            tx.rollback()
            raise RenameRefused(str(error), [], []) from error
        broken = [key for key, result in results.items() if result.parses is False]
        return tx, dict(results), broken

    def preview(
        self, qn: str, new_name: str, allow_heuristic: bool = False
    ) -> RenameReport:
        """Plan and stage, return the diff, and leave the tree untouched."""
        report = self.plan(qn, new_name, allow_heuristic)
        tx, results, broken = self._stage(report, new_name)
        try:
            diff = tx.diff()
        finally:
            tx.rollback()
        message = (
            cs.RENAME_PARSE_FAILED.format(files=", ".join(broken))
            if broken
            else report.message
        )
        return report._replace(files=tuple(sorted(results)), diff=diff, message=message)

    def apply(
        self, qn: str, new_name: str, allow_heuristic: bool = False
    ) -> RenameReport:
        """Plan, patch, verify and commit; report contract rollback separately."""
        report = self.plan(qn, new_name, allow_heuristic)
        tx, results, broken = self._stage(report, new_name)
        if broken:
            tx.rollback()
            return report._replace(
                files=tuple(sorted(results)),
                message=cs.RENAME_PARSE_FAILED.format(files=", ".join(broken)),
            )

        outcome = tx.commit(self.verify)
        report = report._replace(
            applied=outcome.applied,
            transaction_id=outcome.transaction_id,
            files=outcome.files,
            diff=outcome.diff,
            message=outcome.message,
        )
        if outcome.applied and self.reingest is not None:
            report = self._enforce_contract(report, new_name, allow_heuristic)
        if report.applied and self.after_apply is not None:
            self.after_apply(list(report.files))
        return report

    def _undo_state(self, transaction_id: str) -> str:
        """What a `TransactionConflict` on this transaction actually means.

        `"stacked"` - the entry is still in the history, so a LATER edit sits
        on top of this rename and it remains applied.

        `"unknown"` - the entry is absent. That is NOT evidence of an undo:
        the history keeps `EDIT_HISTORY_LIMIT` entries, so enough later edits
        evict an entry whose rename is still on disk. An earlier version of
        this method inferred "undone" whenever the history was below its
        limit, which fails once those later entries are themselves undone --
        the history shrinks and the eviction becomes invisible (Greptile,
        PR #1547). Absence can never prove a reversal, so it is never
        reported as one; the caller keeps `undone=False` and is told the state
        could not be determined.

        Whether the files were actually restored is settled by
        `_old_name_is_back`, which reads the tree rather than the history.
        """
        try:
            entries = load_history(self.repo_root)
        # An unreadable history cannot confirm a completed rollback.
        except Exception:  # noqa: BLE001
            return cs.RENAME_UNDO_STACKED
        if any(
            str(entry.get(cs.EDIT_KEY_ID, "")) == transaction_id for entry in entries
        ):
            return cs.RENAME_UNDO_STACKED
        return "unknown"

    def _old_name_is_back(self, report: RenameReport) -> bool:
        """Whether the old name has returned AT THE SITES this rename edited.

        `undone` is a claim about the working tree, so the tree settles it,
        not the history: an entry can be evicted by later edits while its
        rename stands, and once those later entries are themselves undone the
        history is short again and the eviction leaves no trace.

        Checked at the recorded SITES, not by searching the file. A
        whole-file token search for the old name matches any unrelated
        symbol that happens to share it -- an independent `helper` elsewhere
        in a touched file read as proof that this rename had been reversed
        (Greptile, PR #1547). The sites are the exact positions this rename
        rewrote, so they are the only places its reversal can show.

        The test is the OLD name, not the new one: the new name is routinely
        present either way, since renaming onto an existing symbol is exactly
        what makes the contract fail. A site that cannot be read counts as
        NOT reverted, keeping `undone=False` rather than claiming a
        rollback that may not have happened.
        """
        by_path: dict[str, list[RenameSite]] = {}
        import_sites: list[RenameSite] = []
        for site in report.sites:
            # An `unlocatable` site has no usable position at all, so nothing
            # can be read at it either way.
            if site.kind == "unlocatable":
                continue
            # An `import` site IS rewritten -- by `ImportRewriter.retarget`,
            # not by the identifier patcher -- so it must show a reversal like
            # any other. `_stage_sites` skips it only because its recorded
            # column points at the import STATEMENT, which the patcher cannot
            # use; reading a slice there yields `from p` and never the name.
            # Excluding it outright let a tree whose import still carried the
            # NEW name report as fully reversed (Greptile, PR #1547), so it is
            # checked by LINE CONTENT instead of by column.
            if site.kind == "import":
                import_sites.append(site)
                continue
            by_path.setdefault(site.path, []).append(site)
        if not by_path:
            # Nothing was rewritten, so there is nothing to find restored.
            # Claiming a full undo here would report every rename with no
            # recorded sites as reversed.
            return False
        old_bytes = report.old_name.encode("utf-8")
        # EVERY rewritten site must carry the old name again: one restored
        # site is a PARTIAL undo, and reporting `undone=True` for it tells
        # the caller every file is back when other definitions and references
        # are still renamed (Greptile, PR #1547).
        if not all(
            self._file_has_old_name_at(relative, sites, old_bytes)
            for relative, sites in by_path.items()
        ):
            return False
        if not all(
            self._import_names_the_old_name(site, report.old_name)
            for site in import_sites
        ):
            return False
        # `__all__` entries are rewritten by `rename_in_all` and are NOT
        # recorded as sites, so nothing above can see them. A tree with every
        # definition, reference and import restored but an export still
        # naming the NEW symbol is not fully reversed (Greptile, PR #1547).
        return all(
            self._all_rewrites_are_undone(path, report.old_name, offsets)
            for path, offsets in sorted(getattr(self, "_all_rewrites", {}).items())
        )

    def _all_rewrites_are_undone(
        self, path: str, old_name: str, offsets: list[tuple[int, int, int]]
    ) -> bool:
        """Whether the exact `__all__` entries this rename rewrote read the old name.

        Checked AT THE RECORDED OFFSETS, not by scanning the file. `__all__`
        entries are not `RenameSite`s, so the offsets `rename_in_all` returns
        are the only record of which literals this rename touched.

        Three previous versions asked a whole-file question and all three
        failed, because none could tell an entry this rename rewrote from one
        that merely matched:

        * "does the old name appear anywhere" -- accepted a partial undo, one
          block restored while another still held the new name;
        * "does the new name appear anywhere" -- rejected a COMPLETE undo when
          the new name was already exported before the rename ran;
        * "at least `count` entries read the old name" -- accepted an
          INCOMPLETE undo when the old name was already exported elsewhere,
          since a pre-existing entry pushed the total over the threshold.

        Each fix moved the failure rather than removing it. An aggregate
        discards exactly the identity the question needs (CGR-3, PR #1547).

        A rollback restores the file byte for byte, so the offsets still point
        at the same literals. An offset that no longer lands on the old name
        means the file is not the file this rename edited, which is itself a
        failed restoration.

        DELIBERATE LIMITATION, and the fifth appearance of this pair on this
        function. The bounds are matched EXACTLY, so an unrelated edit that
        merely SHIFTS an `__all__` block -- a comment added above it, an
        import removed -- makes a genuine restoration answer False.

        That is accepted rather than fixed, because the consequence is not
        symmetric with the four variants above. Those failed by reporting a
        rollback COMPLETE when it was not, and a caller then trusts a
        corrupted tree. This one reports UNKNOWN when it was in fact complete,
        and the caller is told to look. `RENAME_ROLLBACK_UNKNOWN` is the
        honest answer to "someone rewrote this file underneath me and I can no
        longer identify my own edits".

        It is also reached only on an already-degraded path: the postcondition
        must have FAILED, and the undo entry must have been evicted from
        history, before this is consulted at all. Trading a conservative
        unknown for a confident wrong answer is the exact trade the previous
        four rounds were undoing (CGR-3, PR #1547).

        Matching the block by CONTENT (its text hash, or the entry's index
        within it) would let a pure shift match while a rewrite still fails.
        That is the fix if the UNKNOWN ever proves costly in practice; it is
        not free, and it can regress variants three and four.

        The recorded BLOCK BOUNDS make that assumption checkable rather than
        merely stated. An unrelated edit that shifts text before an entry
        moves every later block too, so a coincidental `old_name` sitting at
        the stale offset no longer falls inside a block at the bounds this
        rename staged from, and the check answers False -- conservative, and
        the same answer it gives for a genuinely unrestored entry.
        """
        try:
            text = (self.repo_root / path).read_text(encoding="utf-8")
        except OSError:
            return False
        # Every recorded entry must read the old name AND still sit inside an
        # `__all__` block at the bounds it was staged from. The second half is
        # what makes a stale offset detectable: if an unrelated edit shifted
        # the file, the blocks move too, so a coincidental `old_name` at the
        # old position no longer falls inside a block that starts and ends
        # where this rename saw one (Greptile, PR #1547).
        blocks = {
            (block.start(1), block.end(1))
            for block in re.finditer(_ALL_BLOCK, text, re.S)
        }
        return all(
            text[offset : offset + len(old_name)] == old_name
            and (block_start, block_end) in blocks
            and block_start <= offset < block_end
            for offset, block_start, block_end in offsets
        )

    def _import_names_the_old_name(self, site: RenameSite, old_name: str) -> bool:
        """Whether the statement IMPORTS the old name again.

        Read per ENTRY rather than as a token anywhere on the line. The
        recorded column is the statement's start, so a column read is
        useless here; but a line-level search accepts a binding that is not
        the target at all -- in
        `from util import assist, helper_of_other as helper` the symbol is
        still imported as `assist`, and the `helper` on that line is an
        unrelated alias (Greptile, PR #1547).

        What each entry IMPORTS is the question, and what it binds locally is
        not: `helper as h` does import the old name. `_imported` is the same
        parse `ImportRewriter` uses to decide what to rewrite, so the check
        and the rewrite agree by construction.
        """
        try:
            lines = (
                (self.repo_root / site.path).read_text(encoding="utf-8").splitlines()
            )
        except OSError:
            return False
        if not 0 < site.line <= len(lines):
            return False
        line = lines[site.line - 1]
        # A parenthesised import spans lines, and the recorded line is the
        # STATEMENT's first one, so reading it alone never sees an entry on a
        # continuation line: a fully restored multiline import read as not
        # restored (Greptile, PR #1547). That direction is safe -- it refuses
        # to claim a complete undo -- but it makes a restored tree and a
        # partly-restored one indistinguishable, which is the property this
        # check exists to provide.
        if "(" in line and ")" not in line[line.index("(") :]:
            for extra in lines[site.line : site.line + _MAX_IMPORT_LINES]:
                line += " " + extra.strip()
                if ")" in extra:
                    break
        _head, _sep, tail = line.partition("import ")
        # No `import` on the line: fall back to a word match rather than
        # claiming restored, since a language whose form this cannot parse
        # must not be read as evidence either way.
        if not _sep:
            return bool(re.search(rf"\b{re.escape(old_name)}\b", line))
        # Brackets stripped per entry: a joined parenthesised import yields
        # `( helper` and `)` as entries, and neither parses as a name.
        return any(
            _imported(entry.strip(" ()\t")) == old_name
            for entry in tail.split(",")
            if entry.strip(" ()\t")
        )

    def _file_has_old_name_at(
        self, relative: str, sites: list[RenameSite], old_bytes: bytes
    ) -> bool:
        """Whether every site in one file carries the old name at its column.

        An unreadable file and a site whose line is gone both answer False:
        `undone=True` claims EVERY site is back, so anything that cannot be
        SHOWN restored is a no rather than a skip.
        """
        try:
            lines = (self.repo_root / relative).read_text(encoding="utf-8").splitlines()
        except OSError:
            return False
        for site in sites:
            if not 0 < site.line <= len(lines):
                return False
            # Compared as BYTES: `site.col` is a tree-sitter byte column,
            # while a decoded line is indexed by code points, so any multibyte
            # character earlier on the line shifts the two apart and the slice
            # lands mid-token (Greptile, PR #1547).
            text = lines[site.line - 1].encode("utf-8")
            # The token must sit at the recorded column: another occurrence
            # on the same line is a different symbol.
            if text[site.col : site.col + len(old_bytes)] != old_bytes:
                return False
        return True

    def _expected_namespace_for(self, old: str, row: ResultRow | None) -> str | None:
        path = row.get(cs.KEY_PATH) if row is not None else None
        if isinstance(path, str) and path.endswith(cs.EXT_CS):
            ns = row.get(cs.KEY_NAMESPACE) if row is not None else None
            declared = csharp_namespaced_from_graph(
                old, path, self.project, ns if isinstance(ns, str) else None
            )
            if declared is not None:
                return declared.rpartition(cs.SEPARATOR_DOT)[0]
        mod_qn = self._module_of(old)[0]
        if old.startswith(mod_qn + cs.SEPARATOR_DOT):
            tail = old[len(mod_qn) + 1 :]
            return tail.rpartition(cs.SEPARATOR_DOT)[0]
        return None

    def _expected_namespaces(
        self, parents: list[tuple[str, str]], rows: list[ResultRow]
    ) -> dict[str, str]:
        row_by_qn = {
            qn: row
            for row in rows
            if isinstance(qn := row.get(cs.KEY_QUALIFIED_NAME), str)
        }
        namespaces: dict[str, str] = {}
        for old, _new in parents:
            ns = self._expected_namespace_for(old, row_by_qn.get(old))
            if ns is not None:
                namespaces[old] = ns
        return namespaces

    def _parse_patched_file(
        self,
        path: str,
        parsed_files: dict[str, tuple[Node, cs.SupportedLanguage] | None],
    ) -> tuple[Node, cs.SupportedLanguage] | None:
        if path not in parsed_files:
            lang = get_language_for_extension(Path(path).suffix)
            parser = load_parsers()[0].get(lang) if lang is not None else None
            if lang is None or parser is None:
                parsed_files[path] = None
            else:
                try:
                    raw = (self.repo_root / path).read_bytes()
                except OSError:
                    parsed_files[path] = None
                else:
                    parsed_files[path] = (
                        parser.parse(grammar_bytes(raw, lang, Path(path))).root_node,
                        lang,
                    )
        return parsed_files[path]

    @staticmethod
    def _sig_params_on_node(
        cur: Node,
        lang: cs.SupportedLanguage,
        allowed_names: set[str] | None,
    ) -> list[str] | None:
        if lang == cs.SupportedLanguage.CSHARP:
            if cur.type not in LANGUAGE_SPECS[lang].function_node_types:
                return None
            name, params = csharp_utils.extract_method_signature(cur)
        elif lang == cs.SupportedLanguage.JAVA:
            info = java_utils.extract_method_info(cur)
            name, params = info[cs.FIELD_NAME], info[cs.FIELD_PARAMETERS]
        else:
            return None
        if not name or not params:
            return None
        if allowed_names is not None and name not in allowed_names:
            return None
        return params

    def _patched_sig_candidates(
        self,
        qn: str,
        row: ResultRow,
        ctx: _SigRewriteContext,
    ) -> list[list[str]]:
        path = row.get(cs.KEY_PATH)
        start_line = row.get(cs.KEY_START_LINE)
        if not isinstance(path, str) or not isinstance(start_line, int):
            return []
        entry = self._parse_patched_file(path, ctx.parsed_files)
        if entry is None:
            return []
        root, lang = entry
        allowed_names = _declared_owner_names(row, ctx.parents)
        owner_pts = ctx.owner_points.get(qn, ())
        target_row = start_line - 1
        matches: list[list[str]] = []
        stack = [root]
        while stack:
            cur = stack.pop()
            if cur.end_point[0] < target_row or cur.start_point[0] > target_row:
                continue
            if cur.start_point[0] == target_row and (
                not owner_pts
                or all(cur.start_point <= pt < cur.end_point for pt in owner_pts)
            ):
                params = self._sig_params_on_node(cur, lang, allowed_names)
                if params is not None:
                    matches.append(params)
            stack.extend(reversed(cur.named_children))
        return matches

    def _rewrite_sig_owner(
        self,
        qn: str,
        row: ResultRow,
        ctx: _SigRewriteContext,
    ) -> str:
        candidates = {
            derived
            for params in self._patched_sig_candidates(qn, row, ctx)
            if (
                derived := rewrite_signature_qn_from_params(
                    qn,
                    ctx.parents,
                    params,
                    expected_namespaces=ctx.expected_namespaces,
                )
            )
            is not None
        }
        if len(candidates) == 1:
            return next(iter(candidates))
        return rewrite_signature_qn(
            qn, ctx.parents, expected_namespaces=ctx.expected_namespaces
        )

    def _collect_row_declared_renames(
        self,
        row: ResultRow,
        sig_owners: frozenset[str],
        sig_ctx: _SigRewriteContext,
        parents: list[tuple[str, str]],
        pairs: list[tuple[str, str]],
        sig_pairs: list[tuple[str, str]],
    ) -> None:
        qn = row.get(cs.KEY_QUALIFIED_NAME)
        if not isinstance(qn, str) or row.get(cs.KEY_AST_FINGERPRINT):
            return
        if qn in sig_owners:
            rewritten = self._rewrite_sig_owner(qn, row, sig_ctx)
            if rewritten != qn:
                sig_pairs.append((qn, rewritten))
            return
        for old, new in parents:
            if qn.startswith(old + cs.SEPARATOR_DOT):
                pairs.append((qn, new + qn[len(old) :]))

    def _declared_renames(
        self, report: RenameReport, new_name: str
    ) -> tuple[
        list[tuple[str, str]],
        list[tuple[str, str]],
        frozenset[str],
        dict[str, str],
    ]:
        parents = reindexed_names((*report.hierarchy, *report.companions), new_name)
        pairs = list(parents)
        sig_owners = frozenset(
            site.owner
            for site in report.sites
            if has_signature_qn(site.owner) and site.kind != "unlocatable"
        )
        rows = self.fetch_all(
            cq.CYPHER_DELTA_DEFINITIONS,
            {
                cs.KEY_PROJECT_PREFIX: f"{self.project}{cs.SEPARATOR_DOT}",
                cs.KEY_LONGER_PROJECT_PREFIXES: list(self._project_prefixes()),
                cs.CYPHER_PARAM_PATHS: list(report.files),
            },
        )
        expected_namespaces = self._expected_namespaces(parents, rows)
        sig_ctx = _SigRewriteContext(
            parents=parents,
            expected_namespaces=expected_namespaces,
            owner_points=_owner_patched_points(report, new_name),
            parsed_files={},
        )
        renamed = set(report.hierarchy)
        groups = {qn_markers.natural_qn(member) for member in renamed}
        left_behind: list[str] = []
        sig_pairs: list[tuple[str, str]] = []
        for row in rows:
            qn = row.get(cs.KEY_QUALIFIED_NAME)
            if not isinstance(qn, str):
                continue
            if qn not in renamed and qn_markers.natural_qn(qn) in groups:
                # A plain `def` of the old name the rename left alone.
                left_behind.append(qn)
            self._collect_row_declared_renames(
                row, sig_owners, sig_ctx, parents, pairs, sig_pairs
            )
        pairs += [(old, new) for old, new in reindexed_names(left_behind) if old != new]
        return pairs, sig_pairs, sig_owners, expected_namespaces

    def _rename_rollback_refused(
        self,
        report: RenameReport,
        reasons: str,
        error: str,
        is_conflict: bool,
        verdict: Verdict,
    ) -> PostconditionOutcome:
        if (
            not is_conflict
            or self._undo_state(report.transaction_id) == cs.RENAME_UNDO_STACKED
        ):
            return PostconditionOutcome(
                applied=False,
                message=cs.RENAME_ROLLBACK_REFUSED.format(reasons=reasons, error=error),
                verdict=verdict,
                undone=False,
            )
        # The entry is absent, which proves nothing on its own -- a bounded
        # history evicts entries whose rename is still on disk. So ask the
        # TREE, which is the thing `undone` describes, rather than reasoning
        # about history bookkeeping (Greptile, PR #1547).
        if self._old_name_is_back(report):
            return PostconditionOutcome(
                applied=False,
                message=(
                    f"Rename rolled back: its postcondition failed ({reasons}) "
                    "and its transaction had already been reversed by another actor, "
                    "so the files were restored without this rollback doing it"
                ),
                verdict=verdict,
                undone=True,
            )
        return PostconditionOutcome(
            applied=False,
            message=cs.RENAME_ROLLBACK_UNKNOWN.format(reasons=reasons),
            verdict=verdict,
            undone=False,
        )

    def _enforce_contract(
        self, report: RenameReport, new_name: str, allow_heuristic: bool
    ) -> RenameReport:
        assert self.reingest is not None

        def prepare() -> PreparedMeasurement:
            pairs, sig_pairs, sig_owners, expected_namespaces = self._declared_renames(
                report, new_name
            )
            return PreparedMeasurement(
                expectation=rename_expectation(
                    pairs,
                    allow_heuristic,
                    unique_heuristic_allowed=self.allow_unique_heuristic,
                    authorized_sig_owners=sig_owners,
                    expected_namespaces=expected_namespaces,
                ),
                declared_renames=[*pairs, *sig_pairs],
            )

        outcome = enforce_postcondition(
            PostconditionContext(
                files=report.files,
                transaction_id=report.transaction_id,
                message=report.message,
                fetch_all=self.fetch_all,
                project=self.project,
                repo_root=self.repo_root,
                reingest=self.reingest,
                messages=PostconditionMessages(
                    contract_failed="Rename rolled back, postcondition failed: {reasons}",
                    contract_unmeasured=cs.RENAME_CONTRACT_UNMEASURED,
                    rollback_unmeasured=cs.RENAME_ROLLBACK_UNMEASURED,
                    rollback_refused=cs.RENAME_ROLLBACK_REFUSED,
                ),
                rewritten=[
                    RewrittenSite(
                        f"{site.path}:{site.line}",
                        site.resolution,
                        site.candidates,
                        site.heuristic_kind,
                    )
                    for site in report.sites
                    if site.kind != "unlocatable"
                ],
            ),
            PostconditionHooks(
                prepare=prepare,
                on_rollback_refused=lambda reasons, error, is_conflict, verdict: (
                    self._rename_rollback_refused(
                        report, reasons, error, is_conflict, verdict
                    )
                ),
                measure_fn=measure,
                verify_fn=verify,
                undo_fn=undo_transaction,
            ),
        )
        return report._replace(
            applied=outcome.applied,
            verdict=outcome.verdict,
            undone=outcome.undone,
            graph_incomplete=outcome.graph_incomplete,
            message=outcome.message,
        )


def _external_override_reason(qn: str, row: ResultRow) -> str | None:
    if row.get(cs.KEY_OVERRIDES_EXTERNAL) is True:
        return f"{qn} overrides a method outside the project"
    name = str(row.get(cs.KEY_NAME) or qn.rsplit(cs.SEPARATOR_DOT, 1)[-1])
    path = row.get(cs.KEY_PATH)
    if (
        isinstance(path, str)
        and get_language_for_extension(Path(path).suffix) == cs.SupportedLanguage.PYTHON
        and _PY_PROTOCOL_NAME.fullmatch(name)
        and (
            row.get(cs.KEY_LABEL) == cs.NodeLabel.METHOD
            or (
                row.get(cs.KEY_LABEL) == cs.NodeLabel.FUNCTION
                and name in _PY_MODULE_HOOKS
            )
        )
    ):
        return f"{qn} is the Python protocol method {name}"
    outside = row.get(cs.RENAME_FACT_OUTSIDE_SUPERTYPES)
    supertypes = sorted(str(s) for s in outside) if isinstance(outside, list) else []
    # A project base explains an override marker only when the class has no
    # supertype outside the project that may declare the method as well
    # (`Task extends Base implements Runnable`).
    if row.get(cs.RENAME_FACT_BASES) and not supertypes:
        return None
    marker = _override_marker(row)
    if marker is None:
        return _implemented_outside(qn, name, supertypes)
    if row.get(cs.RENAME_FACT_BASES):
        return f"{qn} is marked {marker} and its class also extends or implements {cs.SEPARATOR_COMMA_SPACE.join(supertypes)}, outside the project, which may declare it"
    return f"{qn} is marked {marker} but overrides no method in the project"


def _implemented_outside(qn: str, name: str, supertypes: list[str]) -> str | None:
    """Why an unmarked member is the implementation of a JDK contract.

    `Base implements Runnable` with an unmarked `run()`, and `Leaf extends
    Base` with `@Override run()`: `Base.run()` explains the marker, so no
    marker points at `Runnable`. Carrying `Base`'s supertypes down to the
    marked `Leaf.run()` would also refuse `Sub.plain()` over `Task
    implements Runnable`, the same shape; only the name tells them apart.
    """
    declaring = _contract_declarers(name, supertypes)
    if not declaring:
        return None
    return f"{qn} implements {name} of {cs.SEPARATOR_COMMA_SPACE.join(declaring)}, outside the project"


def _contract_declarers(name: str, supertypes: list[str]) -> list[str]:
    """The JDK types among `supertypes` whose contract requires `name`."""
    return [
        supertype
        for supertype in supertypes
        if name in cs.JAVA_STDLIB_CONTRACT_METHODS.get(supertype, frozenset())
    ]


def _override_marker(row: ResultRow) -> str | None:
    decorators = row.get(cs.KEY_DECORATORS)
    for decorator in decorators if isinstance(decorators, list) else ():
        text = str(decorator).lstrip("@").split("(", 1)[0].strip()
        if text.rsplit(cs.SEPARATOR_DOT, 1)[-1].lower() == _OVERRIDE_MARKER:
            return str(decorator)
    modifiers = row.get(cs.KEY_MODIFIERS)
    if isinstance(modifiers, list) and _OVERRIDE_MARKER in modifiers:
        return _OVERRIDE_MARKER
    return None


class _Spelling(NamedTuple):
    """A string spelling of a member's import path: the member, its module's
    file, the dotted module path it goes through and the import root that
    path is read from (`src` for `src/pkg/core.py` as `pkg.core`)."""

    member: str
    path: str
    module: str
    root: PurePosixPath


# A quoted config value is the whole value: after `key =`, an array's `[` or
# `,`, or alone on its line, and followed by nothing but a separator or a
# comment. An unquoted entry point (`setup.cfg`) is everything after `=`, an
# extras list and a comment aside. The space after the extras list belongs to
# the list, so a run of spaces with no list has one way to match, not one per
# split between two `\s*`, and a long one is read in linear time.
_VALUE_BEFORE = re.compile(r"(?:^|[=\[,{])\s*$")
_VALUE_AFTER = re.compile(r"\s*(?:$|[,\]}#;])")
_BARE_VALUE_AFTER = re.compile(r"\s*(?:\[[^\]]*\]\s*)?(?:[#;].*)?$")
# Keeps every byte a lone undecodable byte occupied, so an offset in the
# decoded text maps back to the same offset in the file.
_EXACT_BYTES = "surrogateescape"


def _whole_value_paths(
    source: bytes, suffix: str, patterns: list[tuple[re.Pattern[str], bool]]
) -> Iterator[tuple[str, int]]:
    """The spelled paths `patterns` find in a file that are a whole string
    literal (Python) or a whole config value, each with the byte offset
    where it ends. Each pattern says whether it finds unquoted values."""
    text = source.decode(cs.ENCODING_UTF8, errors=_EXACT_BYTES)
    tree: Node | None = None
    for pattern, bare in patterns:
        for match in pattern.finditer(text):
            path = match.group("path")
            start = len(
                text[: match.start("path")].encode(
                    cs.ENCODING_UTF8, errors=_EXACT_BYTES
                )
            )
            end = start + len(path.encode(cs.ENCODING_UTF8, errors=_EXACT_BYTES))
            if suffix == cs.EXT_PY:
                tree = tree or _python_tree(source)
                whole = tree is not None and _whole_python_string(tree, start, end)
            else:
                whole = _whole_config_value(text, match, bare)
            if whole:
                yield path, end


def _python_tree(source: bytes) -> Node | None:
    parser = load_parsers()[0].get(cs.SupportedLanguage.PYTHON)
    return None if parser is None else parser.parse(source).root_node


def _whole_python_string(tree: Node, start: int, end: int) -> bool:
    # The bytes between the string's own quotes: `"Do not call
    # 'pkg.core.helper' directly"` holds the path, but is not it.
    # A fragment of `"pkg.core.helper" "_v2"` is a whole string node, but
    # the value is the concatenation, a longer path.
    node = tree.descendant_for_byte_range(start, end)
    while node is not None and node.type != cs.TS_PY_STRING:
        node = node.parent
    if (
        node is None
        or node.child_count < 2
        or (
            node.parent is not None and node.parent.type == cs.TS_PY_CONCATENATED_STRING
        )
    ):
        return False
    return node.children[0].end_byte == start and node.children[-1].start_byte == end


def _whole_config_value(text: str, match: re.Match[str], bare: bool) -> bool:
    line_start = text.rfind("\n", 0, match.start()) + 1
    line_end = text.find("\n", match.end())
    before = text[line_start : match.start()]
    after = text[match.end() : len(text) if line_end < 0 else line_end]
    if bare:
        return before.rstrip().endswith("=") and bool(_BARE_VALUE_AFTER.match(after))
    return bool(_VALUE_BEFORE.search(before)) and bool(_VALUE_AFTER.match(after))


def _owns_spelling(
    rel: PurePosixPath, spelling: _Spelling, rivals: list[PurePosixPath]
) -> bool:
    """Whether a string in `rel` spelling a path another module spells too
    means this member: the nearest import root holding `rel` is its own."""
    if not rivals:
        return True
    holding = [root for root in (spelling.root, *rivals) if rel.is_relative_to(root)]
    if not holding:
        return False
    depth = max(len(root.parts) for root in holding)
    return [root for root in holding if len(root.parts) == depth] == [spelling.root]


class _Namesakes(NamedTuple):
    positions: set[tuple[str, int, int]]
    statements: list[_Span]
    # Where an import binds the bare name to the other symbol.
    bound: list[_Span]
    # The symbols that are the target's own declaration in a `.d.ts`, each
    # with where it is declared.
    companions: dict[str, tuple[str, int, int]]


def _declares_one_of(path: str, implementations: frozenset[str]) -> bool:
    """Whether `path` is the declaration file (`.pyi`, `.d.ts`) of one of
    `implementations`."""
    return any(
        candidate.as_posix() in implementations
        for candidate in declaration_implementations(PurePosixPath(path))
    )


def _stubs_of(repo_root: Path, path: str) -> set[str]:
    """The eligible `.pyi` stubs on disk that declare the module `path` implements:
    `x.pyi` for `x.py`, and `x/__init__.pyi` or `x.pyi` for `x/__init__.py`."""
    ignore = load_ignore_patterns(repo_root)
    exclude = ignore.exclude or None
    unignore = ignore.unignore or None
    implementation = PurePosixPath(path)
    candidates = [implementation.with_suffix(cs.EXT_PYI)]
    if implementation.parent.name:
        candidates.append(implementation.parent.with_suffix(cs.EXT_PYI))
    return {
        stub.as_posix()
        for stub in candidates
        if implementation in python_stub_implementations(stub)
        and (repo_root / stub).is_file()
        and is_eligible_rel_file(stub.as_posix(), exclude, unignore)
    }


class _SigRewriteContext(NamedTuple):
    parents: list[tuple[str, str]]
    expected_namespaces: dict[str, str]
    owner_points: dict[str, list[tuple[int, int]]]
    parsed_files: dict[str, tuple[Node, cs.SupportedLanguage] | None]


def _owner_patched_points(
    report: RenameReport, new_name: str
) -> dict[str, list[tuple[int, int]]]:
    """Post-patch `(row, byte_col)` positions for each owner's rewritten sites."""
    delta = len(new_name.encode(cs.ENCODING_UTF8)) - len(
        report.old_name.encode(cs.ENCODING_UTF8)
    )
    by_line: dict[tuple[str, int], set[int]] = {}
    owner_sites: dict[str, list[tuple[str, int, int]]] = {}
    for site in report.sites:
        if site.kind in ("unlocatable", "import") or site.line <= 0:
            continue
        by_line.setdefault((site.path, site.line), set()).add(site.col)
        owner_sites.setdefault(site.owner, []).append((site.path, site.line, site.col))
    sorted_cols = {key: sorted(cols) for key, cols in by_line.items()}
    points: dict[str, list[tuple[int, int]]] = {}
    for owner, sites in owner_sites.items():
        points[owner] = [
            (
                line - 1,
                col + sum(1 for c in sorted_cols[(path, line)] if c < col) * delta,
            )
            for path, line, col in sites
        ]
    return points


def _declared_owner_names(
    row: ResultRow, parents: list[tuple[str, str]]
) -> set[str] | None:
    old_name = row.get(cs.KEY_NAME)
    if not isinstance(old_name, str):
        return None
    return {old_name} | {
        en.rpartition(cs.SEPARATOR_DOT)[2]
        for eo, en in parents
        if eo.rpartition(cs.SEPARATOR_DOT)[2] == old_name
    }


def _target_kind(label: str | None) -> cs.RenameTargetKind:
    match label:
        case cs.NodeLabel.FUNCTION.value:
            return cs.RenameTargetKind.FUNCTION
        case cs.NodeLabel.METHOD.value:
            return cs.RenameTargetKind.METHOD
        case _:
            return cs.RenameTargetKind.TYPE


def _lua_table_owners(
    hierarchy: list[str], project: str, definition_path: str
) -> frozenset[str]:
    """Table names owning a Lua table/colon function, empty for plain functions."""
    rel_parts = Path(definition_path).with_suffix("").parts
    module_qns = {cs.SEPARATOR_DOT.join((project, *rel_parts))}
    if rel_parts and rel_parts[-1] == "init":
        module_qns.add(cs.SEPARATOR_DOT.join((project, *rel_parts[:-1])))
    owners: set[str] = set()
    for member in hierarchy:
        owner_qn = _owner_class(member)
        if not owner_qn:
            continue
        if cs.LUA_METHOD_SEPARATOR not in member and owner_qn in module_qns:
            continue
        owners.add(owner_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1])
    return frozenset(owners)


def _owners(hierarchy: list[str]) -> frozenset[str]:
    # The class/table segment of each member's name; a Java or C# signature may
    # hold dots of its own (`put(Map.Entry)`), and Lua colon methods separate
    # the table with `:`, so `_owner_class` extracts the owner first.
    owners: set[str] = set()
    for member in hierarchy:
        if owner := _owner_class(member):
            owners.add(owner.rsplit(cs.SEPARATOR_DOT, 1)[-1])
    return frozenset(owners)


def _owner_class(member: str) -> str:
    head = member.partition(cs.CHAR_PAREN_OPEN)[0]
    dot = head.rfind(cs.SEPARATOR_DOT)
    colon = head.rfind(cs.LUA_METHOD_SEPARATOR)
    cut = max(dot, colon)
    return head[:cut] if cut >= 0 else ""


def _binds_python_name(node: ast.AST, name: str) -> bool:
    if isinstance(node, ast.Name):
        return node.id == name and isinstance(node.ctx, ast.Store | ast.Del)
    if isinstance(
        node,
        ast.FunctionDef
        | ast.AsyncFunctionDef
        | ast.ClassDef
        | ast.ExceptHandler
        | ast.MatchAs
        | ast.MatchStar,
    ):
        return node.name == name
    return isinstance(node, ast.MatchMapping) and node.rest == name


def _proves_python_reexport(
    parsed: ast.Module, site: ImportSite, definition: tuple[str, ...], name: str
) -> bool:
    # The graph identified this import, but its current source must still
    # bind the same definition, once and without a conditional or override.
    parent = Path(site.path).parent.parts
    matching = [
        node
        for node in parsed.body
        if isinstance(node, ast.ImportFrom)
        and node.lineno == site.line
        and 0 < node.level <= len(parent)
        and node.module is not None
        and (*parent[: len(parent) + 1 - node.level], *node.module.split("."))
        == definition
        and any(
            alias.name == name and alias.asname in (None, name) for alias in node.names
        )
    ]
    if len(matching) != 1:
        return False
    imported = 0
    for node in ast.walk(parsed):
        if isinstance(node, ast.alias):
            if node.name == "*" or (node.asname or node.name.split(".")[0]) == name:
                imported += 1
        elif _binds_python_name(node, name):
            return False
    return imported == 1


def _statement(site: ImportSite) -> _Span:
    # The statement's own span, not its lines: `import x; helper(1)` puts a
    # call on the import's line that the import does not cover.
    return site.path, (site.line, site.col), (site.end_line, site.end_col)


def _inside(occurrence: Occurrence, spans: list[_Span]) -> bool:
    position = (occurrence.line, occurrence.col)
    return any(
        path == occurrence.path and start <= position < end
        for path, start, end in spans
    )


def _is_eligible_occurrence(
    occurrence: Occurrence,
    foreign: set[str],
    chosen: set[str],
    namesakes: _Namesakes,
) -> bool:
    if occurrence.path in foreign:
        return False
    if (occurrence.path, occurrence.line, occurrence.col) in namesakes.positions:
        return False
    if _inside(occurrence, namesakes.statements):
        return False
    if occurrence.bare and (
        _inside(occurrence, namesakes.bound) or occurrence.path in chosen
    ):
        return False
    return True


def _refusal_message(
    qn: str,
    old_name: str,
    ambiguous: list[RenameSite],
    unplanned: list[RenameSite],
    unknown: int,
    option: str,
) -> str:
    # `option` is how the caller spells the opt-in: a CLI flag is not an MCP
    # parameter (issue #2886).
    if not unplanned:
        if ambiguous and all(site.is_unique_name for site in ambiguous):
            option = (
                cs.RENAME_CLI_ALLOW_UNIQUE_HEURISTIC
                if option == cs.RENAME_CLI_ALLOW_HEURISTIC
                else 'allow_heuristic="unique_name"'
            )
        return f"Refusing to rename {qn}: {len(ambiguous)} site(s) were resolved heuristically, by overload fan-out, or only by a trace; pass {option} to rewrite through them"
    message = f"Refusing to rename {qn}: {len(unplanned)} occurrence(s) of {old_name} in code have no site in the graph ({_locations(unplanned)}), so renaming only the sites it knows would leave them under the old name. The index may have missed them, or they may belong to a symbol it does not model; review them and pass {option} to rewrite them as guessed sites"
    if unknown:
        message += f". {unknown} of them may name another symbol (a call through an object the source does not show to be of its class, or a name an import may bring in from a module it does not resolve), which {option} does not rewrite: check those by hand"
    if ambiguous:
        message += f". {len(ambiguous)} graph site(s) were also resolved heuristically, by overload fan-out, or only by a trace"
    return message


def _locations(sites: list[RenameSite]) -> str:
    locations = list(dict.fromkeys(f"{s.path}:{s.line}" for s in sites))
    shown = cs.SEPARATOR_COMMA_SPACE.join(locations[: cs.RENAME_UNPLANNED_SHOWN])
    if len(locations) > cs.RENAME_UNPLANNED_SHOWN:
        shown = f"{shown}, and {len(locations) - cs.RENAME_UNPLANNED_SHOWN} more"
    return shown


def rename(
    repo_root: Path,  # NOSONAR
    fetch_all: QueryFn,
    project_name: str,
    qualified_name: str,
    new_name: str,
    allow_heuristic: bool = False,
    dry_run: bool = False,
    verify: Callable[[StagedTree], VerificationResult | bool | None] | None = None,
    after_apply: Callable[[list[str]], None] | None = None,
    reingest: Reingest | None = None,
    heuristic_opt_in: str = cs.MCPParamName.ALLOW_HEURISTIC,
    allow_external_override: bool = False,
    external_override_opt_in: str = cs.MCPParamName.ALLOW_EXTERNAL_OVERRIDE,
    allow_unique_heuristic: bool = False,
) -> RenameReport:
    """The op: plan (and refuse on ambiguity) or plan and apply.

    With `reingest` the applied rename is measured through the structural
    delta and undone when its postcondition contract fails (issue #1531).
    """
    renamer = Renamer(
        repo_root,
        fetch_all,
        project_name,
        verify=verify,
        after_apply=after_apply,
        reingest=reingest,
        allow_unique_heuristic=allow_unique_heuristic,
        heuristic_opt_in=heuristic_opt_in,
        allow_external_override=allow_external_override,
        external_override_opt_in=external_override_opt_in,
    )
    if dry_run:
        return renamer.preview(qualified_name, new_name, allow_heuristic)
    return renamer.apply(qualified_name, new_name, allow_heuristic)


def sites_for(sites: Iterable[RenameSite]) -> list[dict[str, object]]:
    return [
        {
            key: value
            for key, value in site._asdict().items()
            if value is not None
            or key not in (cs.KEY_CANDIDATES, cs.KEY_HEURISTIC_KIND)
        }
        for site in sites
    ]
