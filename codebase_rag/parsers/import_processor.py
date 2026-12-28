import hashlib
import os
import posixpath
import re
import stat
import threading
import tomllib
from bisect import bisect_left
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import lru_cache, partial
from pathlib import Path, PurePosixPath
from typing import NamedTuple, Self

from loguru import logger
from tree_sitter import Language, Node, Parser

from .. import constants as cs
from .. import logs as ls
from ..language_spec import (
    LANGUAGE_SPECS,
    LanguageSpec,
    get_language_for_extension,
    language_family,
    own_extension_module_qn,
)
from ..services import IngestorProtocol
from ..types_defs import (
    DeferredImportEdge,
    FunctionLocation,
    FunctionRegistryTrieProtocol,
    FunctionSpanKey,
    JavaStaticImport,
    JsonValue,
    JsWorkspaceMemo,
    LanguageFamily,
    LanguageQueries,
    LuaMemberAlias,
    PropertyDict,
    ScalaAlias,
    ScalaBlockImports,
    ScalaImportBinding,
    ScalaImportTarget,
    ScalaPackageBlock,
    ScalaPackageIndex,
    ScalaPackageScan,
    StemSiblingModules,
    TsAlias,
    TsconfigRules,
)
from ..utils import js_ts_ast as jt
from ..utils import tsconfig as tc
from ..utils.json_io import loads_json, strip_jsonc
from ..utils.path_utils import (
    base_module_qn,
    cached_relative_path,
    declaration_extension,
    is_regular_file,
    is_special_file_entry,
    is_symlink_entry,
    is_utf8_name,
    module_extension,
    rglob_files,
    should_skip_rel_file,
    walk_eligible_files,
    walk_position,
    walk_tree,
)
from ..utils.source_encoding import grammar_bytes
from .cpp.utils import cpp_include_local_name
from .dart import (
    DartDirective,
    dart_binding_spans,
    dart_combinators,
    dart_exposes_library,
    dart_extract_uri,
    dart_import_prefix,
    dart_is_export,
    dart_local_name,
    dart_resolve_import,
    discover_dart_packages,
)
from .dart_frontend.bindings import DartBindings
from .go import discover_go_module_paths, resolve_go_import_path
from .js_ts.commonjs_exports import (
    LocalBindings,
    commonjs_export_bindings,
    is_commonjs_module,
    is_object_export_assignment,
)
from .js_ts.module_paths import (
    JsWorkspace,
    discover_js_workspace,
    js_workspace_configs,
    names_js_workspace_package,
    resolve_js_workspace_import,
)
from .js_ts.reexports import (
    JsExport,
    JsMemberExport,
    JsNamespaceExport,
    follow_js_reexports,
    js_ts_module_qn,
)
from .js_ts.utils import get_js_ts_language_obj
from .js_ts.vite import vite_aliases
from .lean import utils as lean_utils
from .lean.names import LeanNames
from .lua import utils as lua_utils
from .lua_frontend.bindings import LuaBindings
from .module_names import build_module_qn_map
from .php.namespaces import declared_namespace
from .php.symbols import PhpFunctions
from .python_runtime_exports import (
    PythonRuntimeExports,
    eval_python_runtime_exports,
)
from .python_source_roots import discover_python_source_roots, resolve_via_source_roots
from .rs import cargo_semver
from .rs import utils as rs_utils
from .rs.item_macros import macro_wrapped_uses
from .rust_frontend.join import RustBindings
from .scala import (
    bind_scala_import,
    resolve_scala_import,
    scala_blocks_at,
    scala_enclosing_packages_at,
    scala_import_block,
    scala_import_candidates,
    scala_package_index,
    scala_package_owner,
    scan_scala_packages,
)
from .scala_frontend.bindings import ScalaBindings
from .stdlib_extractor import (
    StdlibCacheStats,
    StdlibExtractor,
    clear_stdlib_cache,
    flush_stdlib_cache,
    get_stdlib_cache_stats,
    load_persistent_cache,
    save_persistent_cache,
)
from .systemverilog.imports import Project as SystemVerilogProject
from .ts_frontend.bindings import TsBindings
from .utils import (
    PythonStarRules,
    follow_reexports,
    get_cached_query,
    get_query_cursor,
    module_qn_for_entity,
    node_site_properties,
    safe_decode_text,
    safe_decode_with_fallback,
    sorted_captures,
    unparenthesized,
)

_JS_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9.+-]*):")
# A module known to declare no Scala package: not a Scala file, or unreadable.
_EMPTY_SCALA_SCAN = ScalaPackageScan(
    packages={},
    enclosing=(),
    mentions=frozenset(),
    blocks=(),
    class_bases={},
    method_results={},
    aliases={},
)
# Bodyless `mod NAME;` declarations in a Rust crate entry file: the mod graph
# is what assigns a file to the lib or the bin crate (issue #1007). Attribute
# prefixes on the same line (`#[cfg(unix)] mod unix;`) are idiomatic; the
# source is lexed through _rs_strip_comments_and_strings first so neither a
# commented-out declaration nor one hidden behind a string literal containing
# a comment marker can flip the crate attribution.
_RS_MOD_DECL_PATTERN = re.compile(
    r"^[^\S\n]*(?:#\[[^\]\n]*\][^\S\n]*)*(?:pub\s*(?:\([^)]*\))?\s+)?"
    r"mod\s+(?:r#)?([A-Za-z_][A-Za-z0-9_]*)\s*;",
    re.MULTILINE,
)
# Top-level item declarations in an entry file: `crate::Item` attaches under
# the entry module's qn when the entry declares Item, and the declaring entry
# disambiguates the path when BOTH src/lib.rs and src/main.rs declare the
# importing module. `mod` here catches INLINE `mod x { ... }` blocks, which
# declare a name in the entry module but pull no file into the crate (the
# bodyless pattern above is what assigns files).
# A `#[path = "..."]` attribute among a bodyless declaration's attributes
# names the file backing it, which is where the qn scheme keys the module.
# Only the plain string form is read: a cfg_attr wrapper is conditional and
# no single target speaks for it (issue #1035).
_RS_MOD_REDIRECT_PATTERN = re.compile(
    r"^[^\S\n]*((?:#\[[^\]\n]*\][^\S\n]*)*)"
    r"(?:pub\s*(?:\([^)]*\))?\s+)?"
    r"mod\s+(?:r#)?([A-Za-z_][A-Za-z0-9_]*)\s*;",
    re.MULTILINE,
)
# One attribute-only line, for the linear back-walk that gathers the block
# ABOVE a declaration. Keeping every attribute group line-local is what makes
# a long unbroken attribute run scan linearly: with `\s*` crossing newlines,
# every line of the run restarted a match attempt that consumed the rest of
# the run before failing, which is quadratic in the run length (issue #1089).
_RS_ATTRIBUTE_LINE_PATTERN = re.compile(r"^[^\S\n]*((?:#\[[^\]\n]*\][^\S\n]*)+)$")
_RS_PATH_ATTRIBUTE_PATTERN = re.compile(r'#\[\s*path\s*=\s*"([^"\n]+)"\s*\]')
# The opening of a path attribute, matched against the code the lexer has
# already emitted, so the literal that follows can be kept verbatim.
_RS_PATH_ATTRIBUTE_OPEN = re.compile(r"#\[\s*path\s*=\s*$")
_RS_ITEM_DECL_PATTERN = re.compile(
    r"^[^\S\n]*(?:#\[[^\]\n]*\][^\S\n]*)*(?:pub\s*(?:\([^)]*\))?\s+)?"
    r'(?:(?:unsafe|async|const|extern\s+"[^"]*")\s+)*'
    r"(?:trait|struct|enum|fn|type|const|static|union|mod)"
    r"\s+(?:mut\s+)?(?:r#)?([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)
# A depth-0 `{` opens a macro body rather than an item body when the text
# before it ends in a macro NAME followed by `!` (an invocation: `cfg_if! {`)
# or names a macro_rules definition. Macro bodies stay visible to the
# declaration scans: libc, backtrace and getrandom declare their platform
# `mod` files inside cfg_if!. A diverging `fn abort() -> ! {` also ends in
# `!`, but with no name touching it: that brace opens an item body.
_RS_MACRO_OPEN_RE = re.compile(r"(?:\w!|\bmacro_rules!\s*(?:r#)?[A-Za-z_]\w*)\s*$")

_JULIA_SNAKE_RE_ACRONYM = re.compile(r"([A-Z]+)([A-Z][a-z])")
_JULIA_SNAKE_RE_WORD = re.compile(r"([a-z0-9])([A-Z])")


def _julia_snake_case(name: str) -> str:
    # Julia convention pairs CamelCase modules with snake_case files
    # (`SharedStructs` -> `shared_structs.jl`); acronyms keep their grouping.
    s = _JULIA_SNAKE_RE_ACRONYM.sub(r"\1_\2", name)
    return _JULIA_SNAKE_RE_WORD.sub(r"\1_\2", s).lower()


def _rs_strip_comments_and_strings(source: str) -> str:
    """Blank Rust comments and string/char contents, keeping line structure.

    A regex cannot do this: block comments NEST, and string literals may
    contain comment markers (`const P: &str = "/*";`) or newline-separated
    text that would fake a `mod x;` line.

    The one literal kept is a `#[path = "..."]` value, which names the file
    backing a mod declaration and so has to survive for the declaration
    scan to read it (issue #1035). Keeping it is safe precisely because
    this lexer decides it: the opening `#[path =` is matched in code the
    lexer has already walked, so no comment or outer string can present
    one.
    """
    out: list[str] = []
    i, n = 0, len(source)
    while i < n:
        token_end = _rs_scan_token(source, i, out)
        if token_end is None:
            out.append(source[i])
            i += 1
        else:
            i = token_end
    return "".join(out)


def _rs_scan_token(source: str, i: int, out: list[str]) -> int | None:
    """Consume the comment or literal starting at `i`, appending what it
    leaves behind to `out` and returning the index just past it; None when
    `source[i]` opens neither and passes through as plain code."""
    n = len(source)
    c = source[i]
    nxt = source[i + 1] if i + 1 < n else ""
    if c == "/" and nxt == "/":
        j = source.find("\n", i)
        return n if j == -1 else j
    if c == "/" and nxt == "*":
        return _rs_skip_block_comment(source, i + 2, out)
    if c == "r" and nxt in ('"', "#"):
        raw_end = _rs_raw_string_end(source, i)
        if raw_end is not None:
            out.append('""')
            return raw_end
    if c == '"':
        return _rs_scan_string(source, i, out)
    if c == "'":
        char_end = _rs_char_literal_end(source, i)
        if char_end is not None:
            out.append("''")
            return char_end
    return None


def _rs_skip_block_comment(source: str, i: int, out: list[str]) -> int:
    n = len(source)
    depth = 1
    while i < n and depth:
        if source.startswith("/*", i):
            depth += 1
            i += 2
        elif source.startswith("*/", i):
            depth -= 1
            i += 2
        else:
            if source[i] == "\n":
                out.append("\n")
            i += 1
    return i


def _rs_raw_string_end(source: str, i: int) -> int | None:
    n = len(source)
    j = i + 1
    hashes = 0
    while j < n and source[j] == "#":
        hashes += 1
        j += 1
    if j < n and source[j] == '"':
        end_marker = '"' + "#" * hashes
        k = source.find(end_marker, j + 1)
        return n if k == -1 else k + len(end_marker)
    return None


def _rs_scan_string(source: str, i: int, out: list[str]) -> int:
    n = len(source)
    start = i
    i += 1
    while i < n:
        if source[i] == "\\":
            i += 2
            continue
        if source[i] == '"':
            i += 1
            break
        i += 1
    literal = source[start:i]
    keep = _RS_PATH_ATTRIBUTE_OPEN.search("".join(out[-80:])) is not None
    out.append(literal if keep and "\n" not in literal else '""')
    return i


def _rs_char_literal_end(source: str, i: int) -> int | None:
    # A char literal ('x', '\n', '\u{7f}'); a lifetime ('a) has no
    # closing quote and passes through untouched. The escape must be
    # honoured: pairing '\'' at its FIRST following quote leaves an
    # orphan quote that swallows the rest of the file.
    n = len(source)
    j = i + 1
    if j < n and source[j] == "\\":
        k = _rs_char_escape_end(source, j + 1)
        if k < n and source[k] == "'":
            return k + 1
    elif j + 1 < n and source[j] not in ("'", "\n") and source[j + 1] == "'":
        return j + 2
    return None


def _rs_char_escape_end(source: str, k: int) -> int:
    n = len(source)
    if source.startswith("u{", k):
        brace = source.find("}", k + 2)
        return k + 2 if brace == -1 else brace + 1
    if k < n and source[k] == "x":
        return k + 3
    return k + 1


class _ThreadJuliaParser(threading.local):
    # The Julia fallback's lazily loaded parser, one per thread.
    def __init__(self) -> None:
        self.loaded = False
        self.parser: Parser | None = None


_JULIA_PARSER = _ThreadJuliaParser()


class RustEntryDecls(NamedTuple):
    """What an entry file's top level declares, for crate attribution."""

    mods: set[str]
    items: set[str]
    # Declared name -> the file path its `#[path]` attribute names, kept
    # separate because the qn scheme keys the module by that FILE while
    # every crate path names it by the declared name (issue #1035).
    redirects: dict[str, str]


def _rs_preceding_attribute_lines(top_level: str, decl_start: int) -> str:
    collected: list[str] = []
    end = decl_start
    while end > 0:
        line_start = top_level.rfind("\n", 0, end - 1) + 1
        line = top_level[line_start : end - 1]
        if not line.strip():
            # Whitespace between an attribute and its item is legal; keep
            # walking, exactly as the old newline-crossing `\s*` matched.
            end = line_start
            continue
        line_match = _RS_ATTRIBUTE_LINE_PATTERN.fullmatch(line)
        if line_match is None:
            break
        collected.append(line_match.group(1))
        end = line_start
    return "".join(reversed(collected))


def _rs_entry_decls_of(top_level: str) -> RustEntryDecls:
    # One name may be declared once per cfg (`#[cfg(unix)] mod platform;`
    # beside its windows twin), each redirected somewhere else. Exactly one
    # of them compiles and nothing here knows which, so disagreeing targets
    # are ambiguous and the name keeps no redirect at all.
    redirects: dict[str, str] = {}
    ambiguous: set[str] = set()
    for decl in _RS_MOD_REDIRECT_PATTERN.finditer(top_level):
        attributes, name = decl.group(1), decl.group(2)
        # The pattern only sees SAME-LINE attributes now (line-local group,
        # issue #1089); the block above the declaration is gathered by a
        # linear walk over the preceding attribute-only lines.
        attributes = _rs_preceding_attribute_lines(top_level, decl.start()) + attributes
        match = _RS_PATH_ATTRIBUTE_PATTERN.search(attributes)
        target = match.group(1) if match else None
        if name in redirects and redirects[name] != target:
            ambiguous.add(name)
        elif target is not None:
            redirects[name] = target
    for name in ambiguous:
        redirects.pop(name, None)
    return RustEntryDecls(
        set(_RS_MOD_DECL_PATTERN.findall(top_level)),
        set(_RS_ITEM_DECL_PATTERN.findall(top_level)),
        redirects,
    )


def _rs_top_level_only(stripped: str) -> str:
    """Keep only brace-depth-zero text of a comment-stripped source.

    A `mod unix;` nested in an inline `mod sys { ... }` block declares a
    file in a DIFFERENT directory, and a method inside an `impl` block is
    not a crate-root item; both would otherwise match the line-anchored
    declaration patterns. Depth-0 MACRO bodies (`cfg_if! { ... }`,
    `macro_rules! m { ... }`) are kept instead: the declarations they emit
    are top-level, so their braces and semicolons become newlines to keep
    each one line-anchored. A depth-0 `}` becomes a newline so a
    declaration following it on the same line stays anchored.
    """
    out: list[str] = []
    depth = 0
    in_macro = False
    for c in stripped:
        if c == "{":
            in_macro = _rs_open_brace(out, depth, in_macro)
            depth += 1
        elif c == "}":
            depth = max(depth - 1, 0)
            if depth == 0 or in_macro:
                out.append("\n")
            in_macro = in_macro and depth > 0
        else:
            out.extend(_rs_top_level_char(c, depth, in_macro))
    return "".join(out)


def _rs_open_brace(out: list[str], depth: int, in_macro: bool) -> bool:
    # A depth-0 `{` is kept and decides whether a macro body opens (its
    # braces then become newlines); returns the new in-macro state.
    if depth == 0:
        in_macro = bool(_RS_MACRO_OPEN_RE.search("".join(out[-80:])))
        out.append("{")
    if in_macro:
        out.append("\n")
    return in_macro


def _rs_top_level_char(c: str, depth: int, in_macro: bool) -> str:
    # What a non-brace character contributes: depth-0 text and newlines pass
    # through; inside a depth-0 macro body it passes too, with each `;`
    # followed by a newline so emitted declarations stay line-anchored.
    if depth == 0 or c == "\n":
        return c
    if not in_macro:
        return ""
    return c + "\n" if c == ";" else c


def _js_destructured_names(pattern: Node) -> list[tuple[str, str]]:
    # (local, imported) name pairs bound by an object destructuring pattern:
    # `{ writeFileSync }` -> (writeFileSync, writeFileSync); `{ x: y }` -> (y, x).
    # A default stands in only for a missing key, so `{ x = d }` reads `x`
    # as `{ x }` does (issue #3252).
    out: list[tuple[str, str]] = []
    for entry in pattern.named_children:
        child = (
            entry.child_by_field_name(cs.FIELD_LEFT)
            if entry.type == cs.TS_OBJECT_ASSIGNMENT_PATTERN
            else entry
        )
        if child is None:
            continue
        if child.type == cs.TS_SHORTHAND_PROPERTY_IDENTIFIER_PATTERN:
            if name := safe_decode_text(child):
                out.append((name, name))
        elif child.type == cs.TS_PAIR_PATTERN and (pair := _js_pair_binding(child)):
            out.append(pair)
    return out


def _js_pair_binding(pair: Node) -> tuple[str, str] | None:
    # `{ x: y }` and `{ x: y = d }` bind local `y` to imported `x`; any
    # other value shape (a nested pattern) binds nothing this reader tracks.
    key = pair.child_by_field_name(cs.FIELD_KEY)
    value = pair.child_by_field_name(cs.FIELD_VALUE)
    if value is not None and value.type == cs.TS_ASSIGNMENT_PATTERN:
        value = value.child_by_field_name(cs.FIELD_LEFT)
    if key is None or value is None or value.type != cs.TS_IDENTIFIER:
        return None
    imported = safe_decode_text(key)
    local = safe_decode_text(value)
    if imported and local:
        return local, imported
    return None


def js_declared_value(declarator: Node, name: str) -> tuple[bytes, str] | None:
    """(the value, the key of it) a declarator binds `name` to. Two that agree
    bind the same import, whatever else each of them takes from it."""
    target = declarator.child_by_field_name(cs.FIELD_NAME)
    value = declarator.child_by_field_name(cs.FIELD_VALUE)
    if target is None or value is None or value.text is None:
        return None
    if target.type != cs.TS_OBJECT_PATTERN:
        return value.text, ""
    key = dict(_js_destructured_names(target)).get(name)
    return (value.text, key) if key else None


def _js_at_module_level(declaration: Node) -> bool:
    # A declaration at the program's top level, an exported one included.
    holder = declaration.parent
    if holder is not None and holder.type == cs.TS_EXPORT_STATEMENT:
        holder = holder.parent
    return holder is not None and holder.type == cs.TS_PROGRAM


def _js_default_export_local(statement: Node) -> str | None:
    # The local name `export default` publishes: a named function or class
    # declaration, or a bare identifier. An anonymous function or any other
    # expression is known by no name a binding could hold.
    declaration = statement.child_by_field_name(cs.FIELD_DECLARATION)
    if declaration is not None:
        return safe_decode_text(declaration.child_by_field_name(cs.FIELD_NAME))
    value = statement.child_by_field_name(cs.FIELD_VALUE)
    if value is not None and value.type == cs.TS_IDENTIFIER:
        return safe_decode_text(value)
    return None


def _js_export_specifiers(statement: Node) -> Iterator[tuple[str, str]]:
    # The (local, exported) names of each `export { local as exported }` specifier.
    for clause in statement.named_children:
        if clause.type == cs.TS_EXPORT_CLAUSE:
            yield from jt.clause_specifier_pairs(clause)


def _js_namespace_export_name(namespace_export: Node) -> str | None:
    # The `ns` of `export * as ns from "./x"`.
    return next(jt.namespace_identifier_names(namespace_export), None)


def _js_declared_export_names(statement: Node) -> Iterator[str]:
    # The names `export function f`, `export class C`, `export const f = ...`
    # (and TypeScript's `export declare function f`) declare and export.
    # `export default function f` exports `default`, recorded on its own.
    if jt.is_default_export(statement):
        return
    declaration = statement.child_by_field_name(cs.FIELD_DECLARATION)
    pending = [declaration] if declaration is not None else []
    while pending:
        node = pending.pop()
        if (name := node.child_by_field_name(cs.FIELD_NAME)) is not None:
            if node.type == cs.TS_VARIABLE_DECLARATOR and name.type != cs.TS_IDENTIFIER:
                # A destructuring pattern names no single binding here.
                continue
            if text := safe_decode_text(name):
                yield text
            continue
        pending.extend(node.named_children)


def _names_js_module(site: PropertyDict | None) -> bool:
    # `export * from` and `import * as ns` record `*` as their imported name,
    # and `const m = require("./m")` records none: each names the module
    # itself, never a name inside it (issues #2464, #2934).
    if site is None:
        return False
    imported = site.get(cs.KEY_IMPORTED_NAME)
    return imported is None or imported == cs.IMPORTED_NAME_WILDCARD


def _is_js_side_effect_import(site: PropertyDict | None) -> bool:
    # `import "./x"` and `require("./x");` bind no name and import none: the
    # only import sites with neither an alias nor an imported name. The
    # target is then the whole module, never `module.name` (issue #3267).
    return (
        site is not None
        and cs.KEY_ALIAS not in site
        and cs.KEY_IMPORTED_NAME not in site
    )


def _js_clause_binds(clause: Node) -> bool:
    # Whether an import clause binds a name: a default, a namespace or a
    # specifier. `import {} from "./x"` binds none and, like `import "./x"`,
    # imports the module for its side effects (issue #3267).
    return any(
        child.type in (cs.TS_IDENTIFIER, cs.TS_NAMESPACE_IMPORT)
        or (
            child.type == cs.TS_NAMED_IMPORTS
            and any(
                spec.type == cs.TS_IMPORT_SPECIFIER for spec in child.named_children
            )
        )
        for child in clause.named_children
    )


def _js_required_member(value: Node) -> tuple[Node, str | None]:
    """What `require("./shape").Shape` reads its member of, and the member; a
    value that reads none is itself."""
    if value.type != cs.TS_MEMBER_EXPRESSION:
        return value, None
    member = safe_decode_text(value.child_by_field_name(cs.FIELD_PROPERTY))
    owner = value.child_by_field_name(cs.FIELD_OBJECT)
    return (owner, member) if owner is not None and member else (value, None)


def _js_required_module(value: Node) -> tuple[Node, str] | None:
    """The `require` a value calls and the specifier it names."""
    if value.type != cs.TS_CALL_EXPRESSION:
        return None
    loader = value.child_by_field_name(cs.FIELD_FUNCTION)
    arguments = value.child_by_field_name(cs.FIELD_ARGUMENTS)
    if (
        loader is None
        or arguments is None
        or loader.type != cs.TS_IDENTIFIER
        or safe_decode_text(loader) != cs.IMPORT_REQUIRE
    ):
        return None
    for argument in arguments.children:
        if argument.type == cs.TS_STRING:
            return loader, safe_decode_with_fallback(argument).strip("'\"")
    return None


def _js_side_effect_call(statement: Node) -> tuple[str, Node | None] | None:
    # (specifier, the `require` callee or None for `import()`) of a statement
    # that is only `require("./db")` or `import("./cache")`, awaited or not;
    # None for anything else.
    if statement.type != cs.TS_EXPRESSION_STATEMENT:
        return None
    call = statement.named_child(0)
    if (
        call is not None
        and call.type == cs.TS_JS_UNARY_EXPRESSION
        and _js_unary_operator(call) == "void"
    ):
        call = call.child_by_field_name(cs.TS_FIELD_ARGUMENT)
    if call is not None and call.type == cs.TS_AWAIT_EXPRESSION:
        call = call.named_child(0)
    if call is None or call.type != cs.TS_CALL_EXPRESSION:
        return None
    func = call.child_by_field_name(cs.FIELD_FUNCTION)
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    if func is None or args is None:
        return None
    is_require = (
        func.type == cs.TS_IDENTIFIER and safe_decode_text(func) == cs.IMPORT_REQUIRE
    )
    if not is_require and func.type != cs.TS_JS_DYNAMIC_IMPORT:
        return None
    # The loader reads its first argument; `require(name, "./db")` loads
    # `name`, whatever string follows (CodeRabbit, PR #3284).
    arg = next((a for a in args.named_children if a.type != cs.TS_COMMENT), None)
    if arg is None or arg.type != cs.TS_STRING:
        return None
    return safe_decode_with_fallback(arg).strip("'\""), func if is_require else None


def _rebased_js_specifier(specifier: str, base: str) -> str:
    # A relative specifier a loader resolves from `base`, a directory
    # relative to the importer's own, respelled relative to the importer:
    # `require("./setup")` from a loader for `../plugins/entry.js` is
    # `../plugins/./setup`. A package resolves the same from anywhere.
    if base == cs.PATH_CURRENT_DIR or not specifier.startswith(cs.PATH_CURRENT_DIR):
        return specifier
    return f"{base}{cs.SEPARATOR_SLASH}{specifier}"


def _js_unary_operator(expression: Node) -> str | None:
    operator = expression.child_by_field_name(cs.FIELD_OPERATOR)
    return safe_decode_text(operator) if operator is not None else None


def _is_js_whole_module_import(entry: DeferredImportEdge) -> bool:
    # A JS/TS star re-export, namespace import or side-effect import targets
    # the module itself.
    return entry.language in cs.JS_TS_LANGUAGES and (
        _names_js_module(entry.site) or _is_js_side_effect_import(entry.site)
    )


def _load_jsonc(path: Path) -> dict | None:
    return _read_jsonc(path).data


class _JsoncRead(NamedTuple):
    data: dict | None
    # The file is there but its bytes could not be read: an answer about this
    # moment, not about what the file says.
    unreadable: bool = False
    # Of the bytes `data` was parsed from; empty where there is no file.
    digest: str = ""


_UNREADABLE_JSONC = _JsoncRead(None, unreadable=True, digest=cs.HASH_CACHE_UNREADABLE)


def _config_bytes(path: Path) -> bytes:
    return path.read_bytes()


def _read_jsonc(path: Path) -> _JsoncRead:
    # tsconfig.json is JSONC (comments, trailing commas, a BOM), read the way
    # TypeScript reads it. A config that still is not JSON, or that cannot be
    # read or decoded, loses its `paths` and `baseUrl`, so every alias import
    # turns external: say which file.
    try:
        stat = path.stat()
    except OSError as exc:
        if isinstance(exc, (FileNotFoundError, NotADirectoryError)):
            return _JsoncRead(None)
        _warn_unparseable_tsconfig(path, 0)
        return _UNREADABLE_JSONC
    try:
        raw = _config_bytes(path)
    except OSError:
        _warn_unparseable_tsconfig(path, stat.st_mtime_ns)
        return _UNREADABLE_JSONC
    digest = _config_digest(raw)
    try:
        text = raw.decode(cs.ENCODING_UTF8_SIG)
    except UnicodeDecodeError:
        _warn_unparseable_tsconfig(path, stat.st_mtime_ns)
        return _JsoncRead(None, digest=digest)
    # A comment ends at any of the three line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for source in (text, strip_jsonc(text)):
        try:
            parsed = loads_json(source)
        except ValueError:
            continue
        return _JsoncRead(parsed if isinstance(parsed, dict) else None, digest=digest)
    _warn_unparseable_tsconfig(path, stat.st_mtime_ns)
    return _JsoncRead(None, digest=digest)


def _config_digest(raw: bytes) -> str:
    # The digest the hash cache records of the same bytes.
    return hashlib.md5(raw, usedforsecurity=False).hexdigest()


@lru_cache(maxsize=256)
def _warn_unparseable_tsconfig(path: Path, _mtime_ns: int) -> None:
    # Once per file version: each config is read for `paths` and `baseUrl`.
    logger.warning(ls.TSCONFIG_UNPARSEABLE, path=path)


def _is_tsconfig_folder(name: str) -> bool:
    # Dependency, build and VCS trees hold configs of other projects, node_modules
    # thousands of them. A folder the walk leaves out for its name goes too: an
    # alias into it would carry that name into the import map (#3722).
    return (
        name not in cs.TS_ALIAS_SKIP_DIRS
        and not name.startswith(cs.PATH_CURRENT_DIR)
        and is_utf8_name(name)
    )


def _resolution_config_candidates(repo_path: Path) -> list[Path]:
    # A config can sit at the root or in any folder below it (a monorepo's
    # `frontend/`, `packages/ui/web/`), so one walk collects them all, a folder
    # before the ones in it. A name in the listing counts whatever it is: a
    # link whose file is missing is one a sync watches. A folder that cannot
    # be listed may hold every one of them. Folder links are not followed, as
    # the indexer's walk follows none: no file it reads sits behind one.
    candidates: list[Path] = []
    unlisted = {str(repo_path)}
    for folder, subdirs, filenames in walk_tree(repo_path):
        unlisted.discard(folder)
        subdirs[:] = sorted(name for name in subdirs if _is_tsconfig_folder(name))
        unlisted.update(
            path
            for name in subdirs
            if not is_symlink_entry(path := os.path.join(folder, name))
        )
        candidates.extend(
            Path(folder, name) for name in cs.JS_RESOLUTION_CONFIGS if name in filenames
        )
    candidates.extend(
        Path(folder, name)
        for folder in sorted(unlisted)
        for name in cs.JS_RESOLUTION_CONFIGS
    )
    return candidates


def _is_vite_config(path: Path) -> bool:
    return path.name in cs.VITE_CONFIG_FILENAMES


def _find_tsconfig_files(repo_path: Path) -> list[Path]:
    # `is_regular_file` never raises: `Path.is_file` did on Python 3.12 and
    # 3.13 inside a folder cgr may not enter, which ended the run before the
    # walk began (#3748).
    real_root = Path(os.path.realpath(repo_path))
    return [
        candidate
        for candidate in _resolution_config_candidates(repo_path)
        if not _is_vite_config(candidate)
        and is_regular_file(candidate)
        and _stays_inside(candidate, real_root)
    ]


def _stays_inside(path: Path, real_root: Path) -> bool:
    # A link is read where it resolves to, which must be in the repository:
    # no file out of it sets a rule, as no import resolves to one.
    return Path(os.path.realpath(path)).is_relative_to(real_root)


def _tsconfig_base_prefix(options: dict) -> str:
    # `baseUrl` as a path prefix relative to the tsconfig's own directory.
    base = _declared_base_url(options) or cs.PATH_CURRENT_DIR
    base = base.strip(cs.SEPARATOR_SLASH)
    return "" if base in ("", cs.PATH_CURRENT_DIR) else base + cs.SEPARATOR_SLASH


def _declared_base_url(options: dict) -> str | None:
    # tsc refuses a `baseUrl` that is not a string and goes on as if the
    # config set none, so the one it extends applies; `str()` of a number or
    # a list named a folder nobody wrote.
    base = options.get(cs.TS_BASE_URL_KEY)
    return base if isinstance(base, str) and base else None


def _tsconfig_dir_prefix(cfg: Path, repo_path: Path) -> str:
    parent = cfg.parent
    if parent == repo_path:
        return ""
    return parent.relative_to(repo_path).as_posix() + cs.SEPARATOR_SLASH


def _names_a_path(entry: str) -> bool:
    # Whether the system can be asked for a file of this name at all.
    if "\x00" in entry or not is_utf8_name(entry):
        return False
    try:
        os.fsencode(entry)
    except UnicodeEncodeError:
        return False
    return True


def _extends_entries(data: dict) -> list[str]:
    # The `extends` entries of a config that can name a file, in its order.
    raw = data.get(cs.TS_EXTENDS_KEY)
    entries = raw if isinstance(raw, list) else [raw]
    return [
        entry
        for entry in entries
        if isinstance(entry, str) and entry and _names_a_path(entry)
    ]


def _relative_extends(data: dict) -> list[str]:
    # The entries that name a file by its path from the config. Any other
    # names a package's (`_ConfigReader._package_configs`).
    return [
        entry
        for entry in _extends_entries(data)
        if entry.startswith(cs.PATH_CURRENT_DIR)
    ]


def _written_extends(entry: str, cfg: Path, repo_path: Path) -> Path | None:
    # The path a relative `extends` entry of `cfg` is written as, if it is
    # inside the repository: no base out of it is read, and the root (`../..`
    # from `/tmp/project`) has no file name to add `.json` to, which raised
    # while a sync read the rules (#3983 review). A path strictly inside the
    # repository always has one.
    path = Path(os.path.normpath(cfg.parent / entry))
    return path if path != repo_path and path.is_relative_to(repo_path) else None


def _with_tsconfig_extension(path: Path) -> Path:
    # TypeScript reads `"extends": "./base"` as `./base.json` when no file
    # is named `base`.
    return path.with_name(f"{path.name}{cs.TSCONFIG_EXTENSION}")


def _probe_regular_file(path: Path) -> tuple[bool, bool]:
    # Distinguish a missing file (`False, False`) from one whose directory or
    # metadata temporarily denied access (`False, True`) so unreadable extends
    # bases still schedule a retry on their extending config (Greptile P1, #3983).
    try:
        return stat.S_ISREG(path.stat().st_mode), False
    except OSError as exc:
        if isinstance(exc, (FileNotFoundError, NotADirectoryError)):
            return False, False
        return False, True


class _ConfigPlace(NamedTuple):
    """A config file as one place in an `extends` chain: the file it resolves
    to, and the folder it is written in and each one above that up to the
    repository root, its own first, as each resolves. A relative entry
    climbs those folders as written and then descends by name, so two
    places alike send every entry to the same file, into a place alike
    again: the rest of the chain is the same from either."""

    identity: str
    folders: tuple[str, ...]


def _config_place(path: Path, repo_path: Path) -> _ConfigPlace:
    written = path.parent.relative_to(repo_path)
    return _ConfigPlace(
        os.path.realpath(path),
        tuple(
            os.path.realpath(repo_path / folder)
            for folder in (written, *written.parents)
        ),
    )


@dataclass
class _ExtendsWalk:
    """One walk of an `extends` chain: the paths it read, as written, and
    whether the branches it ended early are sound. A branch ends at a config
    on the way down to it met again in a place alike (`_ConfigPlace`), a
    true cycle, or in one that is alike but deeper, through a folder link
    back up: with `a` and `b` linking to `.`, `a/base.json` names itself as
    `a/a/base.json`, `a/b/a/base.json` and so on until the system refuses
    to follow more links. The deeper spelling reaches what the shallower one
    does, and more only through an entry that climbs above the repository
    root from the shallower one, out of it or back in by its name, where the
    deeper one climbs to a folder inside it. So `looped` ends are sound
    while no entry read has `climbed` so."""

    visited: set[Path] = field(default_factory=set)
    looped: bool = False
    climbed: bool = False

    def ends_at(
        self, place: _ConfigPlace, same_id_above: Sequence[tuple[str, ...]]
    ) -> bool:
        upper = next(
            (
                folders
                for folders in same_id_above
                if place.folders[: len(folders)] == folders
            ),
            None,
        )
        if upper is None:
            return False
        self.looped = self.looped or len(place.folders) > len(upper)
        return True


def _climbs_above_root(data: dict, cfg: Path, repo_path: Path) -> bool:
    # Whether a relative `extends` entry of `cfg` climbs more folders than
    # lie between the folder it is written in and the repository root.
    depth = len(cfg.parent.relative_to(repo_path).parts)
    return any(_climb(entry) > depth for entry in _relative_extends(data))


def _climb(entry: str) -> int:
    # How many folders a relative path climbs before it descends.
    parts = Path(os.path.normpath(entry)).parts
    return next(
        (count for count, part in enumerate(parts) if part != cs.PATH_PARENT_DIR),
        len(parts),
    )


class _DeclaredPaths(NamedTuple):
    """A `paths` table and the folder of the config declaring it, as a path
    prefix from the repository root; `refused_base` when that config also
    writes a `baseUrl` tsc refuses, such as a number."""

    table: dict[str, JsonValue]
    directory: str
    refused_base: bool = False


class _Options(NamedTuple):
    """The compiler options resolution reads of a config, each None where the
    config leaves it to the ones it extends. Each is replaced whole, never
    merged: a `paths` of the config's own, even an empty one, hides the
    inherited table."""

    base_url: str | None = None
    custom_conditions: frozenset[str] | None = None
    paths: _DeclaredPaths | None = None

    def over(self, base: Self) -> Self:
        own = {key: value for key, value in self._asdict().items() if value is not None}
        return base._replace(**own)


def _tsconfig_aliases(options: _Options) -> tuple[tuple[str, str, bool], ...]:
    # The effective `compilerOptions.paths` as (match_prefix, target_prefix,
    # is_wildcard) tuples, each target from the repository root. TypeScript
    # reads the targets against the effective `baseUrl`, and against the folder
    # of the config that declares `paths` where no config of the chain sets
    # one, or where that config's own `baseUrl` is refused. A `@/*`->`src/*` entry in `frontend/tsconfig.json` yields ("@/",
    # "frontend/src/", True); an exact `~lib`->`src/lib/index.ts` yields
    # ("~lib", ".../src/lib/index.ts", False).
    if options.paths is None:
        return ()
    paths, base = options.paths, options.base_url
    if base is None or paths.refused_base:
        base = paths.directory
    return tuple(
        alias
        for pattern, targets in paths.table.items()
        if (alias := _tsconfig_alias(pattern, targets, base)) is not None
    )


def _tsconfig_alias(
    pattern: str, targets: JsonValue, base: str
) -> tuple[str, str, bool] | None:
    if not isinstance(targets, list) or not targets:
        return None
    target = targets[0]
    if not isinstance(target, str):
        return None
    if pattern.endswith(cs.GLOB_ALL) and cs.GLOB_ALL in target:
        prefix = pattern[: -len(cs.GLOB_ALL)]
        return prefix, base + target[: target.index(cs.GLOB_ALL)], True
    if cs.GLOB_ALL not in pattern:
        return pattern, base + target, False
    return None


class _ResolvedChain(NamedTuple):
    """O(1)-size effective settings resolved from a config and its `extends`
    graph, cached per pure base so shared bases never copy subchain lists or
    bypass `TSCONFIG_EXTENDS_VISIT_BUDGET` (Greptile P1/P2, #3983)."""

    options: _Options
    has_unread: bool
    climbed: bool


@dataclass
class _ActiveFrame:
    path: Path
    place: _ConfigPlace
    options: _Options
    unread_hits: int
    climbed_hits: int
    impure_events: int
    has_unread: bool = False
    climbed: bool = False


@dataclass
class _ResolveState:
    cfg: Path
    walk: _ExtendsWalk
    frames: list[_ActiveFrame]
    above_by_id: dict[str, list[tuple[str, ...]]]
    stack: list[tuple[Path, bool]]
    climbed_hits: int
    impure_events: int = 0


def _own_options(config: Path, data: dict, repo_path: Path) -> _Options:
    options = data.get(cs.TS_COMPILER_OPTIONS_KEY)
    if not isinstance(options, dict):
        return _Options()
    directory = _tsconfig_dir_prefix(config, repo_path)
    base_url = None
    if _declared_base_url(options) is not None:
        base_url = directory + _tsconfig_base_prefix(options)
    refused_base = base_url is None and cs.TS_BASE_URL_KEY in options
    conditions = options.get(cs.TS_CUSTOM_CONDITIONS_KEY)
    paths = options.get(cs.TS_PATHS_KEY)
    return _Options(
        base_url,
        frozenset(c for c in conditions if isinstance(c, str))
        if isinstance(conditions, list)
        else None,
        _DeclaredPaths(paths, directory, refused_base)
        if isinstance(paths, dict)
        else None,
    )


def _merge_frame(parent: _ActiveFrame, base: _ResolvedChain) -> None:
    parent.options = parent.options.over(base.options)
    parent.has_unread = parent.has_unread or base.has_unread
    parent.climbed = parent.climbed or base.climbed


@dataclass
class _ConfigReader:
    """One read of the rules the tsconfig and jsconfig files set: the configs
    it could not read, and whether an `extends` walk ran out of budget."""

    repo_path: Path
    # The first-party packages a base may be named through, walked for only
    # when an `extends` names one; None walks the repository for them.
    workspace: Callable[[], JsWorkspace] | None = None
    unread: set[Path] = field(default_factory=set)
    cut: bool = False
    extended_keys: set[str] = field(default_factory=set)
    _real_root: Path = field(init=False)
    _reads: dict[Path, _JsoncRead] = field(default_factory=dict)
    _probes: dict[Path, tuple[bool, bool]] = field(default_factory=dict)
    _places: dict[Path, _ConfigPlace] = field(default_factory=dict)
    _resolved: dict[Path, _ResolvedChain] = field(default_factory=dict)
    _summaries: dict[Path, _ResolvedChain] = field(default_factory=dict)
    _keys_recorded: set[Path] = field(default_factory=set)
    _candidates: list[Path] | None = None
    _packages: JsWorkspace | None = None
    _package_bases: dict[str, tuple[Path, ...]] = field(default_factory=dict)
    _total_visits: int = 0
    _unread_hits: int = 0

    def __post_init__(self) -> None:
        self._real_root = Path(os.path.realpath(self.repo_path))

    def candidates(self) -> list[Path]:
        if self._candidates is None:
            self._candidates = _resolution_config_candidates(self.repo_path)
        return self._candidates

    def _probe(self, path: Path) -> tuple[bool, bool]:
        result = self._probes.get(path)
        if result is None:
            found, unreadable = _probe_regular_file(path)
            result = found and _stays_inside(path, self._real_root), unreadable
            self._probes[path] = result
        return result

    def _place(self, path: Path) -> _ConfigPlace:
        place = self._places.get(path)
        if place is None:
            place = _config_place(path, self.repo_path)
            self._places[path] = place
        return place

    def _record_keys(self, path: Path, data: dict) -> None:
        if path in self._keys_recorded:
            return
        self._keys_recorded.add(path)
        for candidates in self._extends_candidates(data, path):
            for candidate in candidates:
                self.extended_keys.update(
                    _tsconfig_keys(candidate, self.repo_path, self._real_root)
                )

    def _extends_candidates(self, data: dict, cfg: Path) -> list[tuple[Path, ...]]:
        # For each `extends` entry of `cfg`, last (most overriding) first, the
        # paths TypeScript asks for in turn.
        found: list[tuple[Path, ...]] = []
        for entry in reversed(_extends_entries(data)):
            if not entry.startswith(cs.PATH_CURRENT_DIR):
                found.append(self._package_configs(entry, cfg))
            elif (written := _written_extends(entry, cfg, self.repo_path)) is not None:
                found.append((written, _with_tsconfig_extension(written)))
        return found

    def _package_configs(self, entry: str, cfg: Path) -> tuple[Path, ...]:
        # The configs `entry` can name in a package of the repository; none
        # for one from outside it (`@tsconfig/node20`), which lives in
        # node_modules and is never indexed. Each entry is looked up once and
        # charges the budget a visit, as a base does: a config can list any
        # number, and each reads the `exports` of the package it names.
        if (known := self._package_bases.get(entry)) is not None:
            return known
        if self._total_visits >= cs.TSCONFIG_EXTENDS_VISIT_BUDGET:
            self.cut = True
            _warn_extends_cut(cfg)
            return ()
        self._total_visits += 1
        if self._packages is None:
            self._packages = (
                discover_js_workspace(self.repo_path)
                if self.workspace is None
                else self.workspace()
            )
        bases = tuple(
            path
            for path in js_workspace_configs(self._packages, entry)
            if _names_a_path(str(path))
        )
        self._package_bases[entry] = bases
        return bases

    def _extends(self, data: dict, cfg: Path, found: Path) -> list[Path]:
        # Resolve in-repo `extends` targets, recording unreadable targets
        # (e.g. a directory with denied permissions) against both the target
        # and `found` so a later sync retries once access returns (Greptile P1).
        resolved: list[Path] = []
        for candidates in self._extends_candidates(data, cfg):
            for candidate in candidates:
                is_reg, unreadable = self._probe(candidate)
                if unreadable:
                    self.unread.update((candidate, found))
                    self._unread_hits += 1
                if is_reg:
                    resolved.append(candidate)
                if is_reg or unreadable:
                    break
        return resolved

    def load(self, path: Path, found: Path | None = None) -> dict | None:
        # A config there but unreadable this moment is remembered: the rules
        # read without it are not the ones it sets. So is the found config
        # whose chain reached it, `found`, which a sync walks: a base it never
        # walks (under `node_modules`, say) has no hash to mark for retry.
        read = self._reads.get(path)
        if read is None:
            read = _read_jsonc(path)
            self._reads[path] = read
        if read.unreadable:
            self.unread.update((path, found or path))
            self._unread_hits += 1
        return read.data

    def script_source(self, path: Path) -> bytes | None:
        """The bytes of a config that is a script (Vite's), recorded as read;
        None without one that can be read."""
        found, unreadable = self._probe(path)
        if found:
            try:
                source = _config_bytes(path)
            except OSError:
                unreadable = True
            else:
                self._reads[path] = _JsoncRead(None, digest=_config_digest(source))
                return source
        if unreadable:
            self.unread.add(path)
        return None

    def _finish_frame(
        self,
        frames: list[_ActiveFrame],
        above_by_id: dict[str, list[tuple[str, ...]]],
        impure_events: int,
        climbed_hits: int,
    ) -> None:
        frame = frames.pop()
        entries = above_by_id[frame.place.identity]
        entries.pop()
        if not entries:
            del above_by_id[frame.place.identity]
        has_unread = frame.has_unread or (self._unread_hits > frame.unread_hits)
        climbed = frame.climbed or (climbed_hits > frame.climbed_hits)
        resolved = _ResolvedChain(frame.options, has_unread, climbed)
        if impure_events == frame.impure_events:
            self._summaries[frame.path] = resolved
        _merge_frame(frames[-1], resolved)

    def _apply_summary(
        self,
        state: _ResolveState,
        current: Path,
        summary: _ResolvedChain,
    ) -> None:
        state.walk.visited.add(current)
        if summary.has_unread:
            self.unread.add(state.cfg)
            self._unread_hits += 1
        if summary.climbed:
            state.walk.climbed = True
            state.climbed_hits += 1
            self._note_unproven(state.walk, state.cfg)
        _merge_frame(state.frames[-1], summary)

    def _visit_extends_node(self, state: _ResolveState, current: Path) -> None:
        place = self._place(current)
        if state.walk.ends_at(place, state.above_by_id.get(place.identity, ())):
            state.impure_events += 1
            self._note_unproven(state.walk, state.cfg)
            return
        state.walk.visited.add(current)
        node_unread = self._unread_hits
        node_climbed = state.climbed_hits
        node_impure = state.impure_events
        if not (cur_data := self.load(current, state.cfg)):
            return
        self._record_keys(current, cur_data)
        if _climbs_above_root(cur_data, current, self.repo_path):
            state.walk.climbed = True
            state.climbed_hits += 1
        self._note_unproven(state.walk, state.cfg)
        own = _own_options(current, cur_data, self.repo_path)
        bases = self._extends(cur_data, current, state.cfg)
        if bases:
            state.above_by_id.setdefault(place.identity, []).append(place.folders)
            state.frames.append(
                _ActiveFrame(
                    path=current,
                    place=place,
                    options=own,
                    unread_hits=node_unread,
                    climbed_hits=node_climbed,
                    impure_events=node_impure,
                )
            )
            state.stack.append((current, True))
            state.stack.extend((base, False) for base in reversed(bases))
            return
        leaf = _ResolvedChain(
            own, self._unread_hits > node_unread, state.climbed_hits > node_climbed
        )
        self._summaries[current] = leaf
        _merge_frame(state.frames[-1], leaf)

    def _run_extends_walk(self, state: _ResolveState) -> None:
        while state.stack:
            current, is_leaving = state.stack.pop()
            if is_leaving:
                self._finish_frame(
                    state.frames,
                    state.above_by_id,
                    state.impure_events,
                    state.climbed_hits,
                )
                continue
            if current in state.walk.visited:
                state.impure_events += 1
                continue
            if self._total_visits >= cs.TSCONFIG_EXTENDS_VISIT_BUDGET:
                self.cut = True
                _warn_extends_cut(state.cfg)
                break
            self._total_visits += 1
            if (summary := self._summaries.get(current)) is not None:
                self._apply_summary(state, current, summary)
                continue
            self._visit_extends_node(state, current)
        while len(state.frames) > 1:
            child = state.frames.pop()
            _merge_frame(
                state.frames[-1],
                _ResolvedChain(child.options, child.has_unread, child.climbed),
            )

    def resolve(self, cfg: Path) -> _ResolvedChain:
        # Effective options (`_Options`) of `cfg`, resolved depth
        # first across `extends` (last-listed entry first). `cfg` itself is
        # always read before checking `TSCONFIG_EXTENDS_VISIT_BUDGET` so later
        # configs retain their own direct settings even after an exhausted
        # budget. Pure base subchains cache O(1) summaries, and every `extends`
        # step (cached or uncached) charges 1 unit against `_total_visits` so
        # total `extends` work stays strictly O(budget) (Greptile P1/P2, #3983).
        if (cached := self._resolved.get(cfg)) is not None:
            return cached
        data = self.load(cfg, cfg)
        if data is None:
            empty = _ResolvedChain(_Options(), False, False)
            self._resolved[cfg] = empty
            return empty
        own = _own_options(cfg, data, self.repo_path)
        self._record_keys(cfg, data)
        if self._total_visits >= cs.TSCONFIG_EXTENDS_VISIT_BUDGET:
            if _extends_entries(data):
                self.cut = True
                _warn_extends_cut(cfg)
            direct = _ResolvedChain(own, False, False)
            self._resolved[cfg] = direct
            return direct
        walk = _ExtendsWalk(visited={cfg})
        climbed_hits = int(_climbs_above_root(data, cfg, self.repo_path))
        walk.climbed = bool(climbed_hits)
        root_place = self._place(cfg)
        root_frame = _ActiveFrame(
            path=cfg,
            place=root_place,
            options=own,
            unread_hits=self._unread_hits,
            climbed_hits=climbed_hits,
            impure_events=0,
        )
        state = _ResolveState(
            cfg=cfg,
            walk=walk,
            frames=[root_frame],
            above_by_id={root_place.identity: [root_place.folders]},
            stack=[(base, False) for base in reversed(self._extends(data, cfg, cfg))],
            climbed_hits=climbed_hits,
        )
        self._run_extends_walk(state)
        resolved = _ResolvedChain(
            root_frame.options, root_frame.has_unread, root_frame.climbed
        )
        self._resolved[cfg] = resolved
        return resolved

    def _note_unproven(self, walk: _ExtendsWalk, cfg: Path) -> None:
        # The configs a walk left unread are unknown once it has both ended
        # a branch at a deeper spelling and read an entry that climbs above
        # the repository root, as they are past the budget.
        if walk.looped and walk.climbed:
            self.cut = True
            _warn_extends_unproven(cfg)


@lru_cache(maxsize=256)
def _warn_extends_cut(cfg: Path) -> None:
    # Once per config: its rules are read for every run and re-ingest.
    logger.warning(
        ls.TSCONFIG_EXTENDS_CUT, path=cfg, budget=cs.TSCONFIG_EXTENDS_VISIT_BUDGET
    )


@lru_cache(maxsize=256)
def _warn_extends_unproven(cfg: Path) -> None:
    # Once per config, as above.
    logger.warning(ls.TSCONFIG_EXTENDS_UNPROVEN, path=cfg)


def _tsconfig_extended_keys(reader: _ConfigReader) -> frozenset[str]:
    # Every file an `extends` chain of a found config may name, repo-relative,
    # there or not, paired with the digest of the bytes read for it (or empty
    # when absent): a base under any name or at any depth decides `baseUrl`
    # and `customConditions` for the configs extending it, and no search by
    # file name finds it, so a sync knows it only from this list. Both
    # spellings of an entry are kept, so a base created later under the one
    # TypeScript would pick is a change to the rules too. Each config's chain
    # is walked on its own, as its rules are read: one file linked into two
    # folders extends a different base from each.
    repo_path = reader.repo_path
    real_root = reader._real_root
    keys: set[str] = set()
    for candidate in reader.candidates():
        # A config that is a link is edited where it resolves to, a file no
        # search by name finds. So is one whose file is missing: the search
        # passes it by, yet creating that file sets the rules it governs by,
        # as deleting it does to one read through the link, so the file is
        # named whether or not a config can be read there now (#3983 review).
        found, unreadable = reader._probe(candidate)
        if unreadable:
            reader.unread.add(candidate)
        if found or os.path.islink(candidate):
            keys.update(
                key
                for key in _tsconfig_keys(candidate, repo_path, real_root)
                if not _is_js_resolution_config(key)
            )
        if found and not _is_vite_config(candidate):
            reader.resolve(candidate)
    return frozenset(keys | reader.extended_keys)


def _tsconfig_keys(path: Path, repo_path: Path, real_root: Path) -> set[str]:
    # `path` repo-relative as written and as the file it resolves to, each
    # where it lies in the repository. A sync's walk passes folder and file
    # links by, and a re-ingest names a file by where it resolves to, so an
    # edit to a config reached through a link arrives under the second
    # (#3983 review).
    resolved = Path(os.path.realpath(path))
    return {
        candidate.relative_to(root).as_posix()
        for candidate, root in ((path, repo_path), (resolved, real_root))
        if candidate != root and candidate.is_relative_to(root)
    }


def _load_tsconfig_rules(reader: _ConfigReader) -> tuple[TsconfigRules, ...]:
    # Every config `_find_tsconfig_files` finds, in its order, with what
    # resolution reads of it, its own or inherited through `extends`. The
    # first in each directory governs it (tsconfig.json before jsconfig.json).
    # The project index hand-off writes them as they are, so it names the
    # rules resolution used (docs/reports/PHASE4_JSTS.md, section 7).
    repo_path = reader.repo_path
    governed: set[str] = set()
    rules: list[TsconfigRules] = []
    for cfg in _find_tsconfig_files(repo_path):
        directory = _tsconfig_dir_prefix(cfg, repo_path)
        options = reader.resolve(cfg).options
        rules.append(
            TsconfigRules(
                path=cfg.relative_to(repo_path).as_posix(),
                directory=directory,
                aliases=_tsconfig_aliases(options),
                governs=directory not in governed,
                base_url=options.base_url,
                custom_conditions=options.custom_conditions or frozenset(),
            )
        )
        governed.add(directory)
    return tuple(rules)


def _vite_aliases_by_folder(
    reader: _ConfigReader,
) -> dict[str, tuple[str, tuple[TsAlias, ...]]]:
    # The Vite config of each folder that has one and the aliases it sets.
    found: dict[str, tuple[str, tuple[TsAlias, ...]]] = {}
    for path in reader.candidates():
        directory = _tsconfig_dir_prefix(path, reader.repo_path)
        # Vite reads the first of its names a folder holds.
        if not _is_vite_config(path) or directory in found:
            continue
        if (source := reader.script_source(path)) is not None:
            found[directory] = (
                path.relative_to(reader.repo_path).as_posix(),
                vite_aliases(source, path.suffix, directory),
            )
    return found


def _nearest_config[T](by_folder: Mapping[str, T], directory: str) -> T | None:
    """The entry of the nearest folder at or above `directory`, a path prefix
    ending in `/`, "" at the root."""
    while directory:
        if (config := by_folder.get(directory)) is not None:
            return config
        above = directory.rstrip(cs.SEPARATOR_SLASH).rpartition(cs.SEPARATOR_SLASH)
        directory = above[0] + above[1]
    return by_folder.get("")


def _with_vite_aliases(
    configs: tuple[TsconfigRules, ...], reader: _ConfigReader
) -> tuple[TsconfigRules, ...]:
    """The configs' rules with those of the Vite configs beside them.

    TypeScript and Vite each read the nearest config of their own, so the two
    are looked up apart: a project's Vite config replaces a parent project's
    as its tsconfig does, never adding to it (PR #4227 review). `paths` come
    first and win a tie. A folder with only a Vite config gets rules of its
    own, over those of the tsconfig above it.
    """
    vite = _vite_aliases_by_folder(reader)
    if not any(aliases for _, aliases in vite.values()):
        return configs
    governing = {rules.directory: rules for rules in configs if rules.governs}
    own = [
        TsconfigRules(
            path=path,
            directory=directory,
            aliases=above.aliases if above else (),
            governs=True,
            base_url=above.base_url if above else None,
            custom_conditions=above.custom_conditions if above else frozenset(),
        )
        for directory, (path, _) in vite.items()
        if directory not in governing
        for above in (_nearest_config(governing, directory),)
    ]
    return tuple(
        rules._replace(aliases=rules.aliases + nearest[1])
        if rules.governs
        and (nearest := _nearest_config(vite, rules.directory)) is not None
        else rules
        for rules in (*configs, *own)
    )


class _ExtendedConfigs(NamedTuple):
    """The files the `extends` chains of the found configs name."""

    # Each of them, and where each config read resolves to
    # (`_tsconfig_extended_keys`).
    keys: frozenset[str]
    # The digest of the bytes read for each: empty where the read found no
    # file, so a base that appears after it is not recorded as resolved by.
    digests: dict[str, str]
    # Whether an `extends` walk stopped at its budget, so the files the rest
    # of its chain names are unknown.
    cut: bool


class TsconfigIndex(NamedTuple):
    """What the repository's tsconfig and jsconfig files say about resolution."""

    configs: tuple[TsconfigRules, ...]
    # The config governing each folder that holds one, by its
    # `TsconfigRules.directory`.
    governing: dict[str, TsconfigRules]
    extended: _ExtendedConfigs
    # The configs there but unreadable when these were read, and the found
    # configs whose chains reached one, repo-relative: these rules are not
    # the ones they set.
    unread: frozenset[str]
    # The digest of every config these were read from.
    observed_digests: dict[str, str]

    def nearest(self, folders: Sequence[str]) -> TsconfigRules | None:
        """The config governing the files of a folder, given as its path's
        parts from the root: TypeScript reads the nearest one's options and no
        other's, so a sibling package's `paths` and `baseUrl` never reach it.
        Whole parts are compared: `packages/mylib` governs nothing in
        `packages/mylib.extra`."""
        if not self.governing:
            return None
        return _nearest_config(
            self.governing, "".join(f"{part}{cs.SEPARATOR_SLASH}" for part in folders)
        )


def load_tsconfig_index(
    repo_path: Path, workspace: Callable[[], JsWorkspace] | None = None
) -> TsconfigIndex:
    """Read the repository's configs, `workspace` its packages where an
    `extends` names one."""
    reader = _ConfigReader(repo_path, workspace)
    configs = _with_vite_aliases(_load_tsconfig_rules(reader), reader)
    extended = _extended_configs(reader)
    return TsconfigIndex(
        configs,
        {rules.directory: rules for rules in configs if rules.governs},
        extended,
        frozenset(
            key
            for path in reader.unread
            for key in _tsconfig_keys(path, repo_path, reader._real_root)
        ),
        {key: digest for key, digest in _read_digests(reader).items() if digest},
    )


def tsconfig_inputs(repo_path: Path, configs: Iterable[Path]) -> list[Path]:
    """Every config TypeScript reads for `configs`: they themselves, the
    projects they reference, and what the `extends` chains of both name, a
    file there or not."""
    reader = _ConfigReader(repo_path)
    pending = list(configs)
    seen: set[Path] = set()
    while pending:
        cfg = pending.pop()
        if cfg in seen:
            continue
        seen.add(cfg)
        reader.resolve(cfg)
        for referenced in _referenced_projects(reader.load(cfg) or {}, cfg):
            found, _ = reader._probe(referenced)
            if found and referenced.is_relative_to(repo_path):
                pending.append(referenced)
    return sorted(seen | {repo_path / key for key in reader.extended_keys})


def _referenced_projects(data: dict, cfg: Path) -> Iterator[Path]:
    references = data.get(cs.TS_REFERENCES_KEY)
    for reference in references if isinstance(references, list) else ():
        if not isinstance(reference, dict):
            continue
        name = reference.get(cs.TS_REFERENCE_PATH_KEY)
        if isinstance(name, str) and _names_a_path(name):
            path = Path(os.path.normpath(cfg.parent / name))
            # A folder stands for the config in it.
            yield (
                path if path.suffix == cs.EXT_JSON else path / cs.TSCONFIG_FILENAMES[0]
            )


def _extended_configs(reader: _ConfigReader) -> _ExtendedConfigs:
    keys = _tsconfig_extended_keys(reader)
    read = _read_digests(reader)
    return _ExtendedConfigs(
        keys,
        {
            key: read[key]
            if key in read
            else _unread_digest(reader, reader.repo_path / key)
            for key in sorted(keys)
        },
        reader.cut,
    )


def _read_digests(reader: _ConfigReader) -> dict[str, str]:
    return {
        key: read.digest
        for path, read in reader._reads.items()
        for key in _tsconfig_keys(path, reader.repo_path, reader._real_root)
    }


def _unread_digest(reader: _ConfigReader, path: Path) -> str:
    # Of a file a chain names and the walk did not read: the spelling of an
    # entry it passed by, or one past the budget.
    found, unreadable = reader._probe(path)
    if unreadable:
        return cs.HASH_CACHE_UNREADABLE
    if not found:
        return ""
    try:
        return _config_digest(_config_bytes(path))
    except OSError:
        return cs.HASH_CACHE_UNREADABLE


def _is_js_resolution_config(key: str) -> bool:
    """Whether the rules a JS/TS import resolves by are read from the file at
    the repo-relative `key` by its name and place alone: a Vite config, tsconfig or
    jsconfig the search (`_find_tsconfig_files`) finds, or a package.json the
    workspace walk (`discover_js_workspace`) reads. A base that
    only an `extends` names, and the file a config reached through a link
    resolves to, are in `_ExtendedConfigs.keys` instead."""
    *folders, name = PurePosixPath(key).parts
    if name == cs.DEP_FILE_PACKAGE_JSON:
        return not any(folder in cs.IGNORE_PATTERNS for folder in folders)
    return name in cs.JS_RESOLUTION_CONFIGS and all(map(_is_tsconfig_folder, folders))


def _has_aliased_scheme(specifier: str) -> bool:
    # Non-standard URI schemes (`ext:deno_node/x`) alias first-party code;
    # standard schemes (node:/npm:/jsr:/http(s):) and bare/scoped packages stay
    # external (tsconfig `paths` aliases are resolved precisely upstream).
    match = _JS_SCHEME_RE.match(specifier)
    return bool(match) and match.group(1).lower() not in cs.JS_EXTERNAL_IMPORT_SCHEMES


class JsImportTarget(NamedTuple):
    """The module qn a JS/TS specifier resolves to, and whether it is a package."""

    module_qn: str
    # Recorded at resolution time because an external package name can collide
    # with the project name or a repo-root module stem.
    is_package: bool
    # A bare specifier a project rule maps to a path in the repository (a
    # `paths` alias, the importer's `baseUrl`, a workspace package it names)
    # where no module is yet. Adding the file there moves the import into
    # the project with the importer unchanged, so the specifier is recorded
    # for a sync to match the files it adds against. No other bare specifier
    # can move that way: only a config edit can, and that re-parses every
    # JS/TS file.
    awaits_file: bool = False


def _is_conditional_import_node(import_node: Node) -> bool:
    # An import nested under an if/try (click's platform-conditional
    # `if WIN: from ._winconsole import X ... else: def X(...)`) binds its
    # name only on some runtime paths; a same-named local def is then a
    # mutually-exclusive fallback variant, not shadowed dead code.
    current = import_node.parent
    while current is not None:
        if current.type in (cs.TS_PY_IF_STATEMENT, cs.TS_PY_TRY_STATEMENT):
            return True
        current = current.parent
    return False


def _is_negated_type_checking_test(
    condition: Node | None,
    guard_index: "_PythonTypingGuardIndex | None" = None,
) -> bool:
    unwrapped = unparenthesized(condition)
    if unwrapped is None or unwrapped.type != cs.TS_PY_NOT_OPERATOR:
        return False
    operand = unwrapped.child_by_field_name(cs.TS_FIELD_ARGUMENT)
    return _is_type_checking_test(operand, guard_index)


def _is_dead_type_checking_branch(
    parent: Node,
    branch: Node,
    guard_index: "_PythonTypingGuardIndex | None" = None,
) -> bool:
    if parent.type == cs.TS_PY_IF_STATEMENT:
        condition = parent.child_by_field_name(cs.TS_FIELD_CONDITION)
        if branch == parent.child_by_field_name(cs.TS_FIELD_CONSEQUENCE):
            return _is_type_checking_test(condition, guard_index)
        return branch.type in (
            cs.TS_PY_ELIF_CLAUSE,
            cs.TS_PY_ELSE_CLAUSE,
        ) and _is_negated_type_checking_test(condition, guard_index)
    if parent.type == cs.TS_PY_ELIF_CLAUSE:
        condition = parent.child_by_field_name(cs.TS_FIELD_CONDITION)
        return branch == parent.child_by_field_name(
            cs.TS_FIELD_CONSEQUENCE
        ) and _is_type_checking_test(condition, guard_index)
    return False


def _python_import_scope(
    import_node: Node,
    guard_index: "_PythonTypingGuardIndex | None" = None,
) -> cs.ImportScope | None:
    """Why a Python import does not run when its module is imported, or None
    when it does.

    A function or lambda body runs when it is called, and an `if
    TYPE_CHECKING:` body (or the `else` of `if not TYPE_CHECKING:`) never
    runs; those imports are how two modules refer to each other without a
    circular import (issue #2685). A class body, and the `else` of a
    TYPE_CHECKING test, run at import time.
    """
    child = import_node
    current = import_node.parent
    while current is not None:
        if current.type in (cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_LAMBDA):
            return cs.ImportScope.FUNCTION
        if _is_dead_type_checking_branch(current, child, guard_index):
            return cs.ImportScope.TYPE_CHECKING_BLOCK
        child = current
        current = current.parent
    return None


def _is_type_checking_test(
    condition: Node | None,
    guard_index: "_PythonTypingGuardIndex | None" = None,
) -> bool:
    # `TYPE_CHECKING`, an alias imported from `typing`/`typing_extensions`
    # (`from typing import TYPE_CHECKING as TC`), or `typing`'s under any name
    # the module imports it as (`typing.TYPE_CHECKING`, `t.TYPE_CHECKING` after
    # `import typing as t`), with surrounding parentheses unwrapped. Another
    # module's `settings.TYPE_CHECKING` may be true at import time (bot review
    # on PR #2728).
    unwrapped = unparenthesized(condition)
    if unwrapped is None:
        return False
    if unwrapped.type == cs.TS_PY_IDENTIFIER:
        name = safe_decode_text(unwrapped)
        if not name:
            return False
        index = guard_index or _PythonTypingGuardIndex.for_node(unwrapped)
        return index.is_flag_name_false_at(unwrapped, name)
    if unwrapped.type == cs.TS_PY_ATTRIBUTE:
        attr = safe_decode_text(unwrapped.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE))
        obj = unparenthesized(unwrapped.child_by_field_name(cs.FIELD_OBJECT))
        if (
            attr != cs.PY_TYPE_CHECKING
            or obj is None
            or obj.type != cs.TS_PY_IDENTIFIER
        ):
            return False
        head = safe_decode_text(obj)
        if not head:
            return False
        index = guard_index or _PythonTypingGuardIndex.for_node(unwrapped)
        return index.is_module_typing_at(unwrapped, head)
    return False


_PY_TYPING_MODULES = frozenset({"typing", "typing_extensions"})
_PY_TYPING_FLAG_BINDINGS = frozenset(
    f"{module}{cs.SEPARATOR_DOT}{cs.PY_TYPE_CHECKING}" for module in _PY_TYPING_MODULES
)
# What a bare `TYPE_CHECKING` guard may be bound to and be false at import
# time: typing's constant, `TYPE_CHECKING = False`, or no binding the walk
# sees (taken at its word, as before).
_PY_FALSE_TYPE_CHECKING = frozenset(
    {
        cs.PY_TYPE_CHECKING,
        "=False",
        *_PY_TYPING_FLAG_BINDINGS,
    }
)


# Statements whose body may not run, so a binding inside one may not be the
# active one at a later guard.
_PY_BRANCHING = frozenset(
    {
        cs.TS_PY_IF_STATEMENT,
        cs.TS_PY_FOR_STATEMENT,
        cs.TS_PY_WHILE_STATEMENT,
        cs.TS_PY_TRY_STATEMENT,
        cs.TS_PY_MATCH_STATEMENT,
    }
)
_PY_SCOPE_CONTAINERS = frozenset(
    {
        cs.TS_PY_BLOCK,
        cs.TS_PY_IF_STATEMENT,
        cs.TS_PY_ELIF_CLAUSE,
        cs.TS_PY_ELSE_CLAUSE,
        cs.TS_PY_TRY_STATEMENT,
        cs.TS_PY_EXCEPT_CLAUSE,
        "except_group_clause",
        cs.TS_PY_FINALLY_CLAUSE,
        cs.TS_PY_WITH_STATEMENT,
        cs.TS_PY_FOR_STATEMENT,
        cs.TS_PY_WHILE_STATEMENT,
        cs.TS_PY_MATCH_STATEMENT,
        cs.TS_PY_CASE_CLAUSE,
    }
)
_PY_DEFINITIONS = frozenset({cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_CLASS_DEFINITION})


@dataclass(frozen=True, slots=True)
class _ScopeBindingTable:
    """Source-ordered active-binding index for typing-relevant names in one scope."""

    candidate_flags: frozenset[str]
    tables: Mapping[str, tuple[tuple[int, ...], tuple[frozenset[str | None], ...]]]

    def bound_before(self, name: str, before: int) -> frozenset[str | None] | None:
        table = self.tables.get(name)
        if table is None:
            return None
        positions, snapshots = table
        idx = bisect_left(positions, before) - 1
        return snapshots[idx] if idx >= 0 else None


@dataclass(slots=True)
class _PythonTypingGuardIndex:
    """Per-module linear-scan cache of typing-guard bindings (avoids O(N^2) walks)."""

    root: Node
    _known_flags: frozenset[str] | None = None
    _known_modules: frozenset[str] | None = None
    _scopes: dict[int, _ScopeBindingTable] = field(default_factory=dict)

    @classmethod
    def for_node(cls, node: Node) -> Self:
        root = node
        while root.parent is not None:
            root = root.parent
        return cls(root)

    @classmethod
    def from_imports(cls, root: Node, import_nodes: Sequence[Node]) -> Self:
        flags = {cs.PY_TYPE_CHECKING}
        modules = set(_PY_TYPING_MODULES)
        for stmt in import_nodes:
            for name, bound in _collect_statement_bindings(stmt):
                if bound in _PY_TYPING_FLAG_BINDINGS:
                    flags.add(name)
                elif bound in _PY_TYPING_MODULES:
                    modules.add(name)
        return cls(root, frozenset(flags), frozenset(modules))

    def _scope_table(self, body: Node) -> _ScopeBindingTable:
        key = body.id
        if (cached := self._scopes.get(key)) is not None:
            return cached
        table = _scan_python_scope_bindings(body, track_all=(key != self.root.id))
        self._scopes[key] = table
        return table

    def _enclosing_class_bodies(self, node: Node) -> list[Node]:
        bodies: list[Node] = []
        scope = node.parent
        while scope is not None:
            if scope.type == cs.TS_PY_CLASS_DEFINITION and (
                body := scope.child_by_field_name(cs.FIELD_BODY)
            ):
                bodies.append(body)
            scope = scope.parent
        return bodies

    def bound_at(self, node: Node, name: str) -> frozenset[str | None]:
        before = node.start_byte
        for body in self._enclosing_class_bodies(node):
            if (
                bound := self._scope_table(body).bound_before(name, before)
            ) is not None:
                return bound
        if (
            bound := self._scope_table(self.root).bound_before(name, before)
        ) is not None:
            return bound
        return frozenset({name})

    def is_module_typing_at(self, node: Node, head: str) -> bool:
        if self._known_modules is not None and head not in self._known_modules:
            return False
        return self.bound_at(node, head) <= _PY_TYPING_MODULES

    def is_flag_name_false_at(self, node: Node, name: str) -> bool:
        if self._known_flags is not None and name not in self._known_flags:
            return False
        if self._known_flags is None:
            class_bodies = self._enclosing_class_bodies(node)
            if not any(
                name in self._scope_table(body).candidate_flags
                for body in (*class_bodies, self.root)
            ):
                return False
        bound = self.bound_at(node, name)
        if name == cs.PY_TYPE_CHECKING:
            return bound <= _PY_FALSE_TYPE_CHECKING
        return bool(bound) and bound <= _PY_TYPING_FLAG_BINDINGS

    def is_type_checking(self, condition: Node | None) -> bool:
        return _is_type_checking_test(condition, self)

    def is_negated_type_checking(self, condition: Node | None) -> bool:
        return _is_negated_type_checking_test(condition, self)


def _scan_python_scope_bindings(
    body: Node, *, track_all: bool = False
) -> _ScopeBindingTable:
    """Walk one scope body once and index typing-relevant bindings by byte offset."""
    events: dict[str, list[tuple[int, bool, str | None]]] = {}
    stack: list[tuple[Node, bool]] = [
        (child, False) for child in reversed(body.named_children)
    ]
    while stack:
        stmt, branched = stack.pop()
        if (definition := _python_definition(stmt)) is not None:
            if def_name := safe_decode_text(
                definition.child_by_field_name(cs.TS_FIELD_NAME)
            ):
                events.setdefault(def_name, []).append(
                    (stmt.start_byte, branched, None)
                )
            continue
        for name, bound in _collect_statement_bindings(stmt):
            events.setdefault(name, []).append((stmt.start_byte, branched, bound))
        if stmt.type in _PY_SCOPE_CONTAINERS:
            inner = branched or stmt.type in _PY_BRANCHING
            stack.extend((child, inner) for child in reversed(stmt.named_children))

    candidate_flags, candidate_modules = _candidate_typing_names(events)
    tracked = set(events) if track_all else (candidate_flags | candidate_modules)
    tables = {
        name: _build_active_table(events[name]) for name in tracked if name in events
    }
    return _ScopeBindingTable(frozenset(candidate_flags), tables)


def _candidate_typing_names(
    events: Mapping[str, Sequence[tuple[int, bool, str | None]]],
) -> tuple[set[str], set[str]]:
    candidate_flags = {cs.PY_TYPE_CHECKING}
    candidate_modules = set(_PY_TYPING_MODULES)
    for name, entries in events.items():
        for _start, _branched, bound in entries:
            if bound in _PY_TYPING_FLAG_BINDINGS:
                candidate_flags.add(name)
            elif bound in _PY_TYPING_MODULES:
                candidate_modules.add(name)
    return candidate_flags, candidate_modules


def _build_active_table(
    entries: list[tuple[int, bool, str | None]],
) -> tuple[tuple[int, ...], tuple[frozenset[str | None], ...]]:
    entries.sort(key=lambda entry: entry[0])
    positions: list[int] = []
    snapshots: list[frozenset[str | None]] = []
    active: set[str | None] = set()
    for start, branched, bound in entries:
        if not branched:
            active.clear()
        active.add(bound)
        frozen = frozenset(active)
        if positions and positions[-1] == start:
            snapshots[-1] = frozen
        else:
            positions.append(start)
            snapshots.append(frozen)
    return tuple(positions), tuple(snapshots)


def _python_definition(stmt: Node) -> Node | None:
    # The function or class a statement defines, through its decorators;
    # None for any other statement.
    definition = stmt
    if stmt.type == cs.TS_PY_DECORATED_DEFINITION:
        definition = stmt.child_by_field_name(cs.FIELD_DEFINITION) or stmt
    return definition if definition.type in _PY_DEFINITIONS else None


def _collect_statement_bindings(stmt: Node) -> list[tuple[str, str | None]]:
    stmt_type = stmt.type
    if stmt_type == cs.TS_PY_IMPORT_STATEMENT:
        return _collect_python_import_bindings(stmt)
    if stmt_type == cs.TS_PY_IMPORT_FROM_STATEMENT:
        return _collect_python_import_from_bindings(stmt)
    if stmt_type == cs.TS_PY_EXPRESSION_STATEMENT:
        return _collect_python_assignment_bindings(stmt)
    if stmt_type == cs.TS_PY_DELETE_STATEMENT:
        return [
            (name, None)
            for child in stmt.named_children
            if (unwrapped := unparenthesized(child)) is not None
            and unwrapped.type == cs.TS_PY_IDENTIFIER
            and (name := safe_decode_text(unwrapped))
        ]
    return []


def _collect_python_import_bindings(stmt: Node) -> list[tuple[str, str | None]]:
    found: list[tuple[str, str | None]] = []
    for child in stmt.named_children:
        if child.type == cs.TS_ALIASED_IMPORT:
            alias = safe_decode_text(child.child_by_field_name(cs.FIELD_ALIAS))
            if alias:
                found.append(
                    (
                        alias,
                        safe_decode_text(child.child_by_field_name(cs.TS_FIELD_NAME)),
                    )
                )
        elif child.type == cs.TS_DOTTED_NAME:
            module = safe_decode_text(child)
            if module:
                head = module.split(cs.SEPARATOR_DOT, 1)[0]
                found.append((head, head))
    return found


def _collect_python_import_from_bindings(stmt: Node) -> list[tuple[str, str | None]]:
    module = safe_decode_text(stmt.child_by_field_name(cs.FIELD_MODULE_NAME))
    found: list[tuple[str, str | None]] = []
    for child in stmt.children_by_field_name(cs.TS_FIELD_NAME):
        member = child.child_by_field_name(cs.TS_FIELD_NAME) or child
        target = child.child_by_field_name(cs.FIELD_ALIAS) or child
        if target_name := safe_decode_text(target):
            found.append(
                (target_name, f"{module}{cs.SEPARATOR_DOT}{safe_decode_text(member)}")
            )
    return found


def _collect_python_assignment_bindings(stmt: Node) -> list[tuple[str, str | None]]:
    found: list[tuple[str, str | None]] = []
    for child in stmt.named_children:
        if child.type == cs.TS_PY_ASSIGNMENT:
            found.extend(_collect_single_assignment_bindings(child))
    return found


def _collect_single_assignment_bindings(
    assignment: Node,
) -> list[tuple[str, str | None]]:
    targets: list[Node] = []
    rhs: Node | None = assignment
    while rhs is not None and rhs.type == cs.TS_PY_ASSIGNMENT:
        left = rhs.child_by_field_name(cs.TS_FIELD_LEFT)
        nxt = rhs.child_by_field_name(cs.TS_FIELD_RIGHT)
        if nxt is None:
            return []
        if left is not None:
            targets.append(left)
        rhs = nxt
    if not targets or rhs is None:
        return []
    found: list[tuple[str, str | None]] = []
    for left in targets:
        found.extend(_collect_target_assignment_bindings(left, rhs))
    return found


def _collect_target_assignment_bindings(
    left: Node, right: Node
) -> list[tuple[str, str | None]]:
    unwrapped = unparenthesized(left)
    if (
        unwrapped is not None
        and unwrapped.type == cs.TS_PY_IDENTIFIER
        and (name := safe_decode_text(unwrapped))
    ):
        return [(name, f"={safe_decode_text(right)}")]
    if left.type not in cs.PY_UNPACKING_TARGET_TYPES:
        return []
    targets = left.named_children
    values = right.named_children if right.type in cs.PY_UNPACKING_VALUE_TYPES else []
    paired = len(values) == len(targets)
    found: list[tuple[str, str | None]] = []
    for idx, target in enumerate(targets):
        if name := safe_decode_text(target):
            value_node = values[idx] if paired else right
            found.append((name, f"={safe_decode_text(value_node)}"))
    return found


def _same_module(
    full_name: str | None, site: PropertyDict, other: str, other_site: PropertyDict
) -> bool:
    # `from app.db import save` and `from app.db import User` (or `import
    # app.db`) load one module; `import app.other` and `import app.db` share
    # only a parent (bot review on PR #2728).
    return full_name is not None and _imported_module(full_name, site) == (
        _imported_module(other, other_site)
    )


def _imported_module(full_name: str, site: PropertyDict) -> str:
    # The module a Python import loads: the binding's own target for a
    # whole-module import, the module it takes the name from otherwise.
    member = site.get(cs.KEY_IMPORTED_NAME)
    suffix = f"{cs.SEPARATOR_DOT}{member}"
    if isinstance(member, str) and full_name.endswith(suffix):
        return full_name[: -len(suffix)]
    return full_name


def _rust_member_pattern(pattern: str) -> str:
    # A workspace member glob relative to the root: leading `./` and a
    # trailing `/` dropped, and the root itself (`.`) as the empty pattern.
    # Whitespace is part of a TOML path, so it is kept.
    while pattern.startswith(cs.RS_CURRENT_DIR_PREFIX):
        pattern = pattern[len(cs.RS_CURRENT_DIR_PREFIX) :]
    pattern = pattern.rstrip(cs.SEPARATOR_SLASH)
    return "" if pattern == "." else pattern


def _rust_norm_manifest_path(path: str) -> str:
    # Cargo normalises manifest paths (a ./ prefix, backslashes); the
    # matcher compares against repo-relative posix form, so mirror it.
    return posixpath.normpath(path.replace("\\", cs.SEPARATOR_SLASH))


def _include_path_suffix(include_path: str) -> str:
    """A written include path as the repository path suffix it names:
    normalised, with every `.` and `..` segment dropped wherever it falls
    (after `normpath`, only leading `..` segments can remain)."""
    parts = [
        part
        for part in posixpath.normpath(include_path.replace("\\", "/")).split("/")
        if part not in ("", ".", "..")
    ]
    return "/".join(parts)


def _file_segments(dotted_path: str) -> str:
    # `Name.h` of `.src.dir.Name.h`.
    return cs.SEPARATOR_DOT.join(dotted_path.rsplit(cs.SEPARATOR_DOT, 2)[-2:])


def _nearest_header(matches: list[str], includer: str) -> str:
    # Prefer, deterministically, the header sharing the longest path prefix
    # with the includer (the same source tree). commonpath (not commonprefix)
    # so sibling dirs with a shared name prefix (src/ast vs src/ast_new) rank
    # by whole components.
    return min(
        matches,
        key=lambda rel: (-len(os.path.commonpath([rel, includer])), rel),
    )


def _dotted_include_path(include_path: str) -> str:
    """An include path as dotted module segments: `sys/types.h` -> `sys.types.h`.

    The qualified name is a dotted path everywhere else in the graph, so a
    slash left in it (`std.sys/types.h`) is not addressable by any dotted
    lookup and does not segment (issue #1758).
    """
    return include_path.replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT)


def _external_module_name(module_path: str) -> str:
    """The display name for an ExternalModule qn.

    The last DOTTED segment names a package path (`os.path` -> `path`,
    `std.fmt` -> `fmt`), but a C/C++ header carries its EXTENSION in that
    position, so every `.h` include minted an ExternalModule called `h`:
    `std.stdio.h`, `std.signal.h` and `std.sys.types.h` alike (issue #1758).
    A header is named by its own stem instead, the same name
    `cpp_include_local_name` binds it under, so the node and the local name
    agree.

    The header rule is deliberately confined to the `std.` prefix that
    `_cpp_include_full_name` puts on an include, AND to qns of three or more
    segments. This function serves EVERY language's external imports, and a
    package whose last segment is literally `h` is a real thing (the Python
    HTTP/2 library), so an unconditional rule would rename `mypkg.h` to
    `mypkg` for languages that have no header extensions at all.

    The three-segment floor leaves one known inconsistency: `<std.h>` has the
    two-segment qn `std.h`, indistinguishable here from a package `h` under
    `std`, so its node is named `h` while `cpp_include_local_name` binds it
    as `std`. Lowering the floor to two would rename every `<pkg.h>`-shaped
    external of every language; `<std.h>` is not a real header, so the
    inconsistency is the cheaper of the two errors.

    A second, unfixable-here case: this sees only the qn, and slash
    segmentation has already erased the difference between a PATH and dots
    inside one basename. `<foo/bar.h>` and `<foo.bar.h>` both become
    `std.foo.bar.h`, yet `cpp_include_local_name` binds the first as `bar`
    (basename stem) and the second as `foo` (first stem segment). One name
    must therefore disagree with its binding, and no rule at this layer can
    tell which. It is `<foo/bar.h>` -- a real path, the common shape -- that
    is served correctly; `<foo.bar.h>` gets `bar` where its binding says
    `foo`. Fixing that means passing the ORIGINAL include path down to node
    creation rather than deriving from the qn, which is a wider change than
    the naming defect warrants (#1758 review).
    """
    segments = module_path.split(cs.SEPARATOR_DOT)
    # `stdio.h` occupies the last TWO dotted segments, stem and extension.
    if (
        len(segments) >= 3
        and module_path.startswith(cs.IMPORT_STD_PREFIX)
        and f"{cs.SEPARATOR_DOT}{segments[-1]}" in (cs.EXT_H, cs.EXT_HPP)
    ):
        return segments[-2]
    return segments[-1]


def _php_use_group(use_node: Node) -> tuple[str, list[Node]] | None:
    """`(dotted prefix, clauses)` for `use App\\{Resolver as R}`, else None.

    The clauses are children of the group, not of the declaration, and each
    path is relative to the prefix. A plain `use Vendor\\Widget` has no group.
    """
    group = next(
        (
            child
            for child in use_node.named_children
            if child.type == "namespace_use_group"
        ),
        None,
    )
    if group is None:
        return None
    prefix_node = next(
        (
            child
            for child in use_node.named_children
            if child.type == cs.TS_PHP_NAMESPACE_NAME
        ),
        None,
    )
    prefix_text = safe_decode_with_fallback(prefix_node).lstrip("\\")
    parts = [part for part in prefix_text.split(cs.PHP_NAMESPACE_SEPARATOR) if part]
    clauses = [
        child
        for child in group.named_children
        if child.type == cs.TS_PHP_NAMESPACE_USE_CLAUSE
    ]
    return cs.SEPARATOR_DOT.join(parts), clauses


def _php_use_clause_path(clause: Node, prefix: str) -> str | None:
    qn_node = next(
        (c for c in clause.named_children if c.type == cs.TS_PHP_QUALIFIED_NAME),
        None,
    )
    if qn_node is not None:
        # A leading separator makes a name absolute. It adds no namespace
        # component, and `use \Foo` has no module prefix, just like `use Foo`.
        imported_path = safe_decode_with_fallback(qn_node).lstrip(
            cs.PHP_NAMESPACE_SEPARATOR
        )
        if not imported_path or (
            not prefix and cs.PHP_NAMESPACE_SEPARATOR not in imported_path
        ):
            return None
        return imported_path.replace(cs.PHP_NAMESPACE_SEPARATOR, cs.SEPARATOR_DOT)
    if not prefix:
        return None
    alias_node = clause.child_by_field_name(cs.FIELD_ALIAS)
    alias_at = alias_node.start_byte if alias_node is not None else None
    name_node = next(
        (
            child
            for child in clause.named_children
            if child.type == cs.TS_PHP_NAME and child.start_byte != alias_at
        ),
        None,
    )
    return safe_decode_with_fallback(name_node) or None


def _php_use_clause_binding(clause: Node, prefix: str = "") -> tuple[str, str] | None:
    """Return (imported dotted path, local name) for one `use` clause.

    `prefix` is the group head (`App` in `use App\\{Resolver as R}`). A bare
    name is a class only under that prefix: a top-level `use Foo` has never
    been bound.
    """
    imported_path = _php_use_clause_path(clause, prefix)
    if not imported_path:
        return None
    if prefix:
        imported_path = f"{prefix}{cs.SEPARATOR_DOT}{imported_path}"
    alias_node = clause.child_by_field_name(cs.FIELD_ALIAS)
    if alias_node and alias_node.text:
        return imported_path, safe_decode_with_fallback(alias_node)
    parts = imported_path.split(cs.SEPARATOR_DOT)
    return imported_path, parts[-1] if parts else imported_path


def _php_use_clauses(use_node: Node) -> tuple[str, list[Node]]:
    """(group prefix, clauses) of one `use` declaration.

    A grouped `use` stores its clauses under the group. Reading only the
    declaration's children drops `use App\\{Resolver as R}`, and the callback
    then resolves `R` as a class in the enclosing namespace.
    """
    grouped = _php_use_group(use_node)
    if grouped is not None:
        return grouped
    return "", [
        child
        for child in use_node.named_children
        if child.type == cs.TS_PHP_NAMESPACE_USE_CLAUSE
    ]


def _js_binds_whole_module(site: PropertyDict | None) -> bool:
    # A JS/TS binding that names one export records it as the site's imported
    # name; a namespace import and `export *` record the wildcard, and a bare
    # `require` or the CommonJS fallback (no site) record none.
    if site is None:
        return True
    return site.get(cs.KEY_IMPORTED_NAME) in (None, cs.IMPORTED_NAME_WILDCARD)


def _js_binding_source(
    full_name: str, site: PropertyDict | None
) -> tuple[str, str | None]:
    """A JS/TS binding's source module and the member it takes from it.

    The member is `""` for a whole-module binding and None where the site
    does not say, which leaves the split to the modules the name crosses.
    """
    if site is None:
        return full_name, None
    if _js_binds_whole_module(site):
        return full_name, ""
    member = f"{cs.SEPARATOR_DOT}{site.get(cs.KEY_IMPORTED_NAME)}"
    if full_name.endswith(member):
        return full_name[: -len(member)], member
    return full_name, None


def _is_known_js_module(qn: str, known_module_paths: Mapping[str, str]) -> bool:
    # A registered module whose FILE is JS/TS. Another language can own the
    # same qn (`pkg/__init__.py` is `proj.pkg`), and a JS/TS import must never
    # bind to it.
    path = known_module_paths.get(qn)
    return path is not None and path.endswith(
        (*cs.JS_TS_MODULE_EXTENSIONS, *cs.COMPONENT_EXTENSIONS)
    )


def _lua_relative_module(import_path: str, current_module: str) -> str:
    # Resolve `./x` / `../x` against the importing module's package.
    parts = current_module.split(cs.SEPARATOR_DOT)[:-1]
    for p in import_path.replace("\\", cs.SEPARATOR_SLASH).split(cs.SEPARATOR_SLASH):
        if p == cs.PATH_PARENT_DIR:
            if parts:
                parts.pop()
        elif p and p != cs.PATH_CURRENT_DIR:
            parts.append(p)
    return cs.SEPARATOR_DOT.join(parts)


def _rust_auto_location(
    dir_parts: list[str],
) -> tuple[tuple[str, ...], str | None, bool] | None:
    """Where `dir_parts` sits among cargo's auto target locations.

    Returns (package dir parts, the manifest auto-discovery key governing it,
    whether it is a multi-file target's own subdirectory), with key None for
    a package's src/ (governed by autolib and autobins both); None when the
    directory is not an auto location.
    """
    if not dir_parts:
        return None
    last = dir_parts[-1]
    if last == cs.LANG_SRC_DIR:
        return tuple(dir_parts[:-1]), None, False
    if (
        len(dir_parts) >= 2
        and last == cs.RS_BIN_DIR
        and dir_parts[-2] == cs.LANG_SRC_DIR
    ):
        return tuple(dir_parts[:-2]), cs.RS_MANIFEST_AUTOBINS_KEY, False
    if last in cs.RS_AUTO_TARGET_DIRS:
        return tuple(dir_parts[:-1]), cs.RS_AUTO_DIR_KEYS[last], False
    if (
        len(dir_parts) >= 3
        and dir_parts[-2] == cs.RS_BIN_DIR
        and dir_parts[-3] == cs.LANG_SRC_DIR
    ):
        return tuple(dir_parts[:-3]), cs.RS_MANIFEST_AUTOBINS_KEY, True
    if len(dir_parts) >= 2 and dir_parts[-2] in cs.RS_AUTO_TARGET_DIRS:
        return tuple(dir_parts[:-2]), cs.RS_AUTO_DIR_KEYS[dir_parts[-2]], True
    return None


def _rust_manifest_section_tables(manifest: dict, section: str) -> list[dict]:
    # A manifest target section's tables: `[lib]` is one table, `[[bin]]` an
    # array of them; anything malformed contributes nothing.
    entries = manifest.get(section)
    if isinstance(entries, dict):
        entries = [entries]
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, dict)]


def _rust_manifest_dep_entries(
    manifest: dict,
) -> Iterator[tuple[str, str | dict[str, object]]]:
    # Every dependency entry a manifest declares, of every kind, its
    # `[target.<cfg>]` tables included: a version string or a table.
    tables = [manifest]
    target = manifest.get("target")
    if isinstance(target, dict):
        tables.extend(t for t in target.values() if isinstance(t, dict))
    for table in tables:
        for section in cs.RS_MANIFEST_DEP_SECTIONS:
            entries = table.get(section)
            if isinstance(entries, dict):
                yield from entries.items()


def _rust_dep_source(value: object) -> str | None:
    # Where a pathless dependency entry fetches its package from: its git
    # URL, its alternate registry, or crates.io. None for a path entry,
    # which binds a directory instead, and for a malformed one.
    if isinstance(value, str):
        return cs.RS_DEFAULT_REGISTRY
    if not isinstance(value, dict) or cs.RS_MANIFEST_PATH_KEY in value:
        return None
    for key in cs.RS_MANIFEST_DEP_SOURCE_KEYS:
        if isinstance(source := value.get(key), str):
            return source
    return cs.RS_DEFAULT_REGISTRY


def _rust_dep_requirement(value: object) -> str | None:
    # The version requirement a dependency entry states, if any.
    if isinstance(value, str):
        return value
    version = value.get(cs.RS_MANIFEST_VERSION_KEY) if isinstance(value, dict) else None
    return version if isinstance(version, str) else None


def _rust_patch_winner(
    local: list[tuple[str | None, tuple[str, ...]]], foreign: list[str | None]
) -> tuple[str, ...] | None:
    # The repo dir Cargo builds against, given the qualifying in-repo
    # patches as (version, dir) and every other patch of the package by its
    # own `version` requirement, each one able to meet the dependency's.
    # Cargo takes the highest qualifying version wherever it comes from,
    # and an out-of-repo patch's version cannot be read, so the local copy
    # wins only when each of those is pinned below it; otherwise the
    # dependency is external, as for any unreadable version.
    if not local:
        return None
    version, target = max(local, key=lambda candidate: _rust_version_rank(candidate[0]))
    if foreign and (
        version is None
        or not all(
            req is not None and cargo_semver.all_below(req, version) for req in foreign
        )
    ):
        return None
    return target


def _rust_patch_may_qualify(own: str | None, requirement: str | None) -> bool:
    # Whether a patch whose version is unknown could meet the dependency's
    # requirement. Its own `version` requirement says what it can be, and
    # one that cannot overlap the dependency's is a patch Cargo leaves
    # unused (`=2.0.0` against `=1.2.0`), so it never outranks the local
    # copy (PR #2791 review).
    return (
        own is None
        or requirement is None
        or not cargo_semver.requirements_disjoint(own, requirement)
    )


def _rust_version_rank(version: str | None) -> tuple[bool, tuple]:
    # Readable versions in Cargo's order, after every unreadable one.
    key = cargo_semver.version_key(version) if version else None
    return key is not None, key or ()


def _rust_dep_package(key: str, value: object) -> str:
    # The package a dependency entry names, underscore-spelled: its
    # `package =` rename, else its key.
    package = value.get(cs.RS_MANIFEST_PACKAGE_KEY) if isinstance(value, dict) else None
    name = package if isinstance(package, str) and package else key
    return name.replace(cs.CHAR_HYPHEN, cs.CHAR_UNDERSCORE)


def _java_import_shape(import_node: Node) -> tuple[str | None, bool, bool]:
    # (imported path, is static, is wildcard) of a Java import declaration.
    imported_path = None
    is_static = False
    is_wildcard = False
    for child in import_node.children:
        if child.type == cs.TS_STATIC:
            is_static = True
        elif child.type == cs.TS_SCOPED_IDENTIFIER:
            imported_path = safe_decode_with_fallback(child)
        elif child.type == "asterisk":
            is_wildcard = True
    return imported_path, is_static, is_wildcard


def _cpp_import_module_name(template_args: Node) -> str | None:
    # The module a C++ `import<...>` names; the last type identifier wins,
    # reading a type_descriptor's first type identifier.
    module_name = None
    for child in template_args.children:
        if child.type == "type_descriptor":
            inner = next(
                (c for c in child.children if c.type == cs.TS_TYPE_IDENTIFIER), None
            )
            if inner is not None:
                module_name = safe_decode_with_fallback(inner)
        elif child.type == cs.TS_TYPE_IDENTIFIER:
            module_name = safe_decode_with_fallback(child)
    return module_name


def _kept_mod_scope_writers(
    writers: list[tuple[str, bool, dict[str, str]]],
    owner_path: str | None,
    known_module_paths: Mapping[str, str],
) -> list[tuple[str, bool, dict[str, str]]]:
    # An owned key keeps only writers from its owning file. An unowned one
    # lets pure module chains oust fn-/block-local forgeries, and drops the
    # key entirely when writers from several files survive (cfg/macro twins).
    if owner_path:
        return [w for w in writers if known_module_paths.get(w[0]) == owner_path]
    kept = writers
    if any(w[1] for w in writers) and not all(w[1] for w in writers):
        kept = [w for w in writers if w[1]]
    return [] if len({w[0] for w in kept}) > 1 else kept


def _import_site_props(
    node: Node, local_name: str, imported_name: str | None
) -> PropertyDict:
    # Sentinel keys (`*pkg` wildcards, Go `.pkg` dot-imports) bind no name,
    # so they carry no alias.
    site = node_site_properties(node)
    if not local_name.startswith((cs.IMPORTED_NAME_WILDCARD, cs.SEPARATOR_DOT)):
        site[cs.KEY_ALIAS] = local_name
    if imported_name:
        site[cs.KEY_IMPORTED_NAME] = imported_name
    return site


def _site_start(site: PropertyDict | None) -> tuple[int, int]:
    """Where a recorded import site starts; (0, 0) when none was recorded."""
    line = site.get(cs.KEY_LINE) if site else None
    col = site.get(cs.KEY_COL) if site else None
    return (line, col) if isinstance(line, int) and isinstance(col, int) else (0, 0)


def _python_string_literal(node: Node) -> str | None:
    if node.type != cs.TS_PY_STRING or node.text is None:
        return None
    match = re.fullmatch(
        cs.PY_DUNDER_ALL_ENTRY_PATTERN, node.text.decode(cs.ENCODING_UTF8)
    )
    return match.group(cs.KEY_NAME) if match else None


def _python_entries(node: Node) -> list[Node]:
    # A comment between a literal's entries or a call's arguments is a named
    # child too, and spells no entry (Greptile, PR #2989).
    return [c for c in node.named_children if c.type != cs.TS_COMMENT]


def _unwrap_py_parens(node: Node | None) -> Node | None:
    while node is not None and node.type == cs.TS_PY_PARENTHESIZED_EXPRESSION:
        node = next(iter(node.named_children), None)
    return node


def _python_literal_names(node: Node | None) -> list[str] | None:
    # The names a `__all__` list or tuple literal spells, None for anything
    # computed (`base.__all__ + [...]`), whose entries cannot be read here.
    node = _unwrap_py_parens(node)
    if node is None or node.type not in (cs.TS_PY_LIST, cs.TS_PY_TUPLE):
        return None
    names = [_python_string_literal(c) for c in _python_entries(node)]
    return None if None in names else [n for n in names if n is not None]


def _python_assignment_chain(assignment: Node) -> tuple[list[str], Node | None] | None:
    """The bare target names and final RHS of `a = b = rhs`, or None when any
    target is an unpacking, attribute, or subscript shape."""
    targets: list[str] = []
    current: Node | None = assignment
    while current is not None and current.type == cs.TS_PY_ASSIGNMENT:
        left = current.child_by_field_name(cs.TS_FIELD_LEFT)
        if left is None or left.type != cs.TS_PY_IDENTIFIER or left.text is None:
            return None
        targets.append(left.text.decode())
        current = current.child_by_field_name(cs.TS_FIELD_RIGHT)
    return targets, current


def _python_dunder_all_part(
    statement: Node,
    aliases: Collection[str] = (cs.PY_DUNDER_ALL,),
    *,
    mutable_list: bool = False,
) -> list[str] | None:
    """What one module-level statement adds to `__all__` (or a mutable list
    alias of it): its assignment, an `+=`, an `.extend([...])` or an
    `.append("x")`. None when it does not touch a tracked name; raises
    _UnreadableDunderAll when it changes it in a way literals do not spell."""
    expression = next(iter(statement.named_children), None)
    if expression is None:
        return None
    if expression.type == cs.TS_PY_ASSIGNMENT:
        if not _is_dunder_all_target(expression):
            return None
        return _readable(
            _python_literal_names(expression.child_by_field_name(cs.TS_FIELD_RIGHT))
        )
    allowed = aliases if mutable_list else (cs.PY_DUNDER_ALL,)
    if expression.type == cs.TS_PY_AUGMENTED_ASSIGNMENT:
        return _python_dunder_all_added_part(expression, allowed)
    if expression.type != cs.TS_PY_CALL:
        return None
    return _python_dunder_all_call_part(expression, allowed)


def _python_dunder_all_added_part(
    augmented: Node, aliases: Collection[str]
) -> list[str] | None:
    """What `<alias> += [...]` adds; None when it assigns to another name,
    raising _UnreadableDunderAll for any other operator."""
    left = augmented.child_by_field_name(cs.TS_FIELD_LEFT)
    if (
        left is None
        or left.type != cs.TS_PY_IDENTIFIER
        or left.text is None
        or left.text.decode() not in aliases
    ):
        return None
    if not any(c.type == cs.PY_AUG_ASSIGN_ADD for c in augmented.children):
        raise _UnreadableDunderAll
    return _readable(
        _python_literal_names(augmented.child_by_field_name(cs.TS_FIELD_RIGHT))
    )


def _python_dunder_all_call_part(
    call: Node,
    aliases: Collection[str] = (cs.PY_DUNDER_ALL,),
) -> list[str] | None:
    """What an `<alias>.extend([...])` or `<alias>.append("x")` call adds;
    None when the call is not on a tracked alias, raising _UnreadableDunderAll
    for any other method call on one."""
    func = call.child_by_field_name(cs.TS_FIELD_FUNCTION)
    if func is None or func.type != cs.TS_PY_ATTRIBUTE:
        return None
    owner = func.child_by_field_name(cs.FIELD_OBJECT)
    method = func.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)
    if (
        owner is None
        or owner.type != cs.TS_PY_IDENTIFIER
        or owner.text is None
        or owner.text.decode() not in aliases
        or method is None
    ):
        return None
    args = call.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
    entries = _python_entries(args) if args is not None else []
    if len(entries) != 1:
        raise _UnreadableDunderAll
    arg = entries[0]
    if method.text == cs.PY_LIST_APPEND.encode():
        name = _python_string_literal(arg)
        return _readable(None if name is None else [name])
    if method.text == cs.PY_LIST_EXTEND.encode():
        return _readable(_python_literal_names(arg))
    raise _UnreadableDunderAll


class _UnreadableDunderAll(Exception):
    """`__all__` is set in a way the source does not spell out."""


class _LateDunderAll(_UnreadableDunderAll):
    """`__all__` is changed in a def or lambda body, which can run after any
    later statement, so no later literal settles what it holds."""


def _is_dunder_all_target(assignment: Node) -> bool:
    left = assignment.child_by_field_name(cs.TS_FIELD_LEFT)
    return left is not None and left.text == cs.PY_DUNDER_ALL.encode()


def _readable(names: list[str] | None) -> list[str]:
    if names is None:
        raise _UnreadableDunderAll
    return names


class _NameUse(Enum):
    """How one occurrence of a name uses it."""

    BIND = auto()
    MUTATE = auto()
    GLOBAL = auto()
    READ = auto()


# The field of these nodes that holds what they bind.
_PY_TARGET_FIELDS = {
    **dict.fromkeys(cs.PY_LEFT_BINDERS | {cs.TS_PY_FOR_IN_CLAUSE}, cs.TS_FIELD_LEFT),
    **dict.fromkeys(
        cs.PY_NAME_BINDERS
        | {cs.TS_PY_DEFAULT_PARAMETER, cs.TS_PY_TYPED_DEFAULT_PARAMETER},
        cs.FIELD_NAME,
    ),
    cs.TS_PY_AS_PATTERN: cs.FIELD_ALIAS,
    cs.TS_PY_ALIASED_IMPORT: cs.FIELD_ALIAS,
}
# Nodes that bind every name they hold.
_PY_BINDING_HOLDERS = frozenset(
    {
        cs.TS_PY_PARAMETERS,
        cs.TS_PY_LAMBDA_PARAMETERS,
        cs.TS_PY_DELETE_STATEMENT,
        cs.TS_PY_CASE_PATTERN,
        cs.TS_PY_KEYWORD_PATTERN,
        cs.TS_PY_SPLAT_PATTERN,
    }
)
# The shapes a target is spelled in, climbed to reach what binds it:
# `a, *b`, `(a)`, `del a, b`, `from m import a`, `*a: int`, `**a`.
_PY_TARGET_SHAPES = cs.PY_BINDING_PATTERN_TYPES | {
    cs.TS_PY_PARENTHESIZED_EXPRESSION,
    cs.TS_PY_EXPRESSION_LIST,
    cs.TS_PY_DOTTED_NAME,
    cs.TS_PY_TYPED_PARAMETER,
    cs.TS_PY_DICTIONARY_SPLAT_PATTERN,
}


def _is_field(node: Node, field: str, child: Node) -> bool:
    found = node.child_by_field_name(field)
    return found is not None and found.id == child.id


def _python_name_use(identifier: Node) -> _NameUse:
    """How one occurrence uses its name: binds it (an assignment, `for`,
    `as`, walrus, def or class name, parameter, import, `del` or `case`
    capture), mutates what it holds (a method call, or an item or attribute
    of it as a target), declares it `global`, or reads it. A `nonlocal`
    names a binding of an enclosing def, which that def's own uses show."""
    child, node = identifier, identifier.parent
    held = False
    while node is not None:
        if node.type == cs.TS_PY_ATTRIBUTE and _is_field(node, cs.FIELD_OBJECT, child):
            call = node.parent
            if (
                call is not None
                and call.type == cs.TS_PY_CALL
                and _is_field(call, cs.TS_FIELD_FUNCTION, node)
            ):
                return _NameUse.MUTATE
            held = True
        elif node.type == cs.TS_PY_SUBSCRIPT and _is_field(node, cs.FIELD_VALUE, child):
            held = True
        elif node.type not in _PY_TARGET_SHAPES:
            break
        child, node = node, node.parent
    use = _python_binding_use(node, child) if node is not None else _NameUse.READ
    return _NameUse.MUTATE if held and use is _NameUse.BIND else use


def _python_binding_use(node: Node, child: Node) -> _NameUse:
    """How `node` uses the target shape `child` it holds."""
    if node.type == cs.TS_PY_GLOBAL_STATEMENT:
        return _NameUse.GLOBAL
    if node.type in _PY_BINDING_HOLDERS or (
        node.type in cs.PY_IMPORT_TYPES
        and not _is_field(node, cs.FIELD_MODULE_NAME, child)
    ):
        return _NameUse.BIND
    field = _PY_TARGET_FIELDS.get(node.type)
    if field is not None and _is_field(node, field, child):
        return _NameUse.BIND
    return _NameUse.READ


def _python_name_scope(node: Node, walrus: bool = False) -> Node:
    """The def, class body, lambda or comprehension whose names `node` is
    one of, else the module. A def's or class's own name, decorators and
    bases are the enclosing scope's, as is a parameter default, which runs
    when the def or lambda is defined; a walrus target is the scope's around
    its comprehension, as Python binds them."""
    child, current = node, node.parent
    in_default = False
    while current is not None and current.parent is not None:
        if current.type in cs.PY_NAMED_PARAMETER_TYPES and _is_field(
            current, cs.FIELD_VALUE, child
        ):
            in_default = True
        elif in_default and current.type in cs.PY_CALLABLE_CLOSURE_TYPES:
            # The def or lambda that owns the default is passed over.
            in_default = False
        elif (
            current.type == cs.TS_PY_LAMBDA
            or (current.type in cs.PY_COMPREHENSION_TYPES and not walrus)
            or (
                current.type == cs.TS_PY_FUNCTION_DEFINITION
                and not _is_field(current, cs.FIELD_NAME, child)
            )
            or (
                current.type == cs.TS_PY_CLASS_DEFINITION
                and _is_field(current, cs.FIELD_BODY, child)
            )
        ):
            return current
        child, current = current, current.parent
    return current if current is not None else node


def _python_module_owns(scope: Node, uses: Mapping[int, set[_NameUse]]) -> bool:
    """Whether the name `scope` reads is the module's, by Python's scope
    rules: the first scope out that declares it `global` makes it the
    module's, one that binds it keeps it its own, and a class body is passed
    over from the scopes inside it."""
    from_inner = False
    while scope.parent is not None:
        if not (from_inner and scope.type == cs.TS_PY_CLASS_DEFINITION):
            seen = uses.get(scope.id, set())
            if _NameUse.GLOBAL in seen:
                return True
            if _NameUse.BIND in seen:
                return False
        from_inner = from_inner or scope.type != cs.TS_PY_CLASS_DEFINITION
        scope = _python_name_scope(scope)
    return True


def _runs_later(node: Node, statement: Node) -> bool:
    """Whether `node` sits in a def or lambda body inside `statement`, which
    runs whenever it is called rather than where it is written."""
    child, current = node, node.parent
    while current is not None and child.id != statement.id:
        if current.type in cs.PY_CALLABLE_CLOSURE_TYPES and _is_field(
            current, cs.FIELD_BODY, child
        ):
            return True
        child, current = current, current.parent
    return False


def _python_dunder_all_names(statement: Node) -> Iterator[Node]:
    """Each `__all__` name the statement holds, at any depth; another
    object's `__all__` (`ns.__all__ = ...`) is not one."""
    return _python_names(statement, cs.PY_DUNDER_ALL)


def _python_names(statement: Node, name: str) -> Iterator[Node]:
    """Each occurrence of the bare name `name` the statement holds, at any
    depth; an attribute of that name (`ns.name`) is not one."""
    text = name.encode()
    if statement.text is None or text not in statement.text:
        return
    stack = [statement]
    while stack:
        node = stack.pop()
        stack.extend(node.children)
        if node.type != cs.TS_PY_IDENTIFIER or node.text != text:
            continue
        owner = node.parent
        if owner is None or not _is_field(owner, cs.TS_PY_FIELD_ATTRIBUTE, node):
            yield node


def _python_dunder_all_writes(
    statement: Node, *, mutable_list: bool = True
) -> Iterator[Node]:
    """Each `__all__` the statement rebinds or mutates that is the module's.
    One a def, class body, lambda or comprehension binds as its own is not,
    so a helper's local `__all__` leaves the module's list alone."""
    found = []
    uses: dict[int, set[_NameUse]] = {}
    for name in _python_dunder_all_names(statement):
        use = _python_name_use(name)
        walrus = (
            name.parent is not None and name.parent.type == cs.TS_PY_NAMED_EXPRESSION
        )
        scope = _python_name_scope(name, walrus=walrus and use is _NameUse.BIND)
        uses.setdefault(scope.id, set()).add(use)
        found.append((name, use, scope))
    for name, use, scope in found:
        if use not in (_NameUse.BIND, _NameUse.MUTATE):
            continue
        if _python_module_owns(scope, uses):
            yield name
            continue
        if (
            use is _NameUse.MUTATE
            or (
                (mutable_list or _runs_later(name, statement))
                and use is _NameUse.BIND
                and _is_augmented_assign_target(name)
            )
        ) and _python_class_body_reaches_module(name, scope, found, uses):
            yield name


def _is_augmented_assign_target(identifier: Node) -> bool:
    """Whether `identifier` is the left-hand target of an augmented assignment
    (`x += ...`), which reads and mutates an existing list before rebinding."""
    child, cur = identifier, identifier.parent
    while cur is not None and cur.type == cs.TS_PY_PARENTHESIZED_EXPRESSION:
        child, cur = cur, cur.parent
    return (
        cur is not None
        and cur.type == cs.TS_PY_AUGMENTED_ASSIGNMENT
        and _is_field(cur, cs.TS_FIELD_LEFT, child)
    )


def _python_class_body_reaches_module(
    name: Node,
    scope: Node,
    found: Sequence[tuple[Node, _NameUse, Node]],
    uses: Mapping[int, set[_NameUse]],
) -> bool:
    """Whether `name` in a class body `scope` that also binds that identifier
    still resolves to the module's binding when `name` runs: before a plain
    class-body fresh-list assignment finishes, or after a `del` unbinds it
    (CodeRabbit & Greptile, PR #3624 / #3904)."""
    seen = uses.get(scope.id, set())
    return (
        scope.type == cs.TS_PY_CLASS_DEFINITION
        and _NameUse.BIND in seen
        and _NameUse.GLOBAL not in seen
        and _python_module_owns(_python_name_scope(scope), uses)
        and not any(
            bound_scope.id == scope.id
            and _python_class_assigns(bound, scope)
            and _python_statement_end(bound) <= name.start_byte
            and not any(
                gone_scope.id == scope.id
                and _python_deletes(gone)
                and not _python_never_runs(gone, scope)
                and _python_statement_end(bound) <= gone.start_byte
                and gone.start_byte < name.start_byte
                for gone, _, gone_scope in found
            )
            for bound, bound_use, bound_scope in found
            if bound_use is _NameUse.BIND
        )
    )


def _python_deletes(name: Node) -> bool:
    """Whether `name` is a target of a `del`, which unbinds it so a later
    read looks it up in the scopes around (CodeRabbit, PR #3624)."""
    current = name.parent
    while current is not None and current.type in _PY_TARGET_SHAPES:
        current = current.parent
    return current is not None and current.type == cs.TS_PY_DELETE_STATEMENT


def _python_never_runs(node: Node, scope: Node) -> bool:
    """Whether `node` sits, inside `scope`, in the body of an `if` whose
    condition is a literal false constant (`if False:` or `if 0:`), so it
    cannot run. Any other condition may hold (Greptile, PR #3624)."""
    child, current = node, node.parent
    while current is not None and current.id != scope.id:
        if current.type == cs.TS_PY_IF_STATEMENT and _is_field(
            current, cs.TS_FIELD_CONSEQUENCE, child
        ):
            condition = current.child_by_field_name(cs.TS_FIELD_CONDITION)
            if condition is not None and (
                condition.type == cs.TS_PY_FALSE
                or (condition.type == cs.TS_PY_INTEGER and condition.text == b"0")
            ):
                return True
        child, current = current, current.parent
    return False


def _python_statement_end(node: Node) -> int:
    """Where the statement holding `node` ends, so a use inside an
    assignment's value counts as running before its target binds
    (CodeRabbit, PR #3624)."""
    current = node
    while current.parent is not None and current.type != cs.TS_PY_EXPRESSION_STATEMENT:
        current = current.parent
    return current.end_byte


def _python_class_assigns(name: Node, klass: Node) -> bool:
    """Whether `name` is the target of a plain assignment that is a
    statement of `klass`'s body, so it binds a fresh class-local value each
    time the body runs (`__all__ = []` or `x = __all__ = []`). An augmented
    assignment or one in a block or expression may not rebind it first, and
    one whose value is not a new list (`__all__ = __all__`) may still hold
    the module's (CodeRabbit, PR #3624)."""
    child, current = name, name.parent
    if (
        current is None
        or current.type != cs.TS_PY_ASSIGNMENT
        or not _is_field(current, cs.FIELD_LEFT, child)
    ):
        return False
    value = current.child_by_field_name(cs.FIELD_RIGHT)
    while value is not None and value.type == cs.TS_PY_ASSIGNMENT:
        value = value.child_by_field_name(cs.FIELD_RIGHT)
    if value is None or not _python_fresh_list(value):
        return False
    while current is not None and current.type == cs.TS_PY_ASSIGNMENT:
        child, current = current, current.parent
        if (
            current is not None
            and current.type == cs.TS_PY_ASSIGNMENT
            and not _is_field(current, cs.FIELD_RIGHT, child)
        ):
            return False
    if current is None or current.type != cs.TS_PY_EXPRESSION_STATEMENT:
        return False
    block = current.parent
    return (
        block is not None
        and block.type == cs.TS_PY_BLOCK
        and _is_field(klass, cs.FIELD_BODY, block)
    )


def _python_fresh_list(value: Node) -> bool:
    """Whether `value` builds a new list each time it runs: a list display
    or comprehension, in parentheses or not (`([])`), or a call of the
    builtin `list` (Greptile, PR #3624)."""
    while value.type == cs.TS_PY_PARENTHESIZED_EXPRESSION:
        inner = next(iter(value.named_children), None)
        if inner is None:
            return False
        value = inner
    if value.type in (cs.TS_PY_LIST, cs.TS_PY_LIST_COMPREHENSION):
        return True
    func = value.child_by_field_name(cs.TS_FIELD_FUNCTION)
    return (
        value.type == cs.TS_PY_CALL
        and func is not None
        and func.type == cs.TS_PY_IDENTIFIER
        and func.text == b"list"
        and _python_names_builtin(func)
    )


def _python_names_builtin(name: Node) -> bool:
    """Whether the bare name `name` reads the builtin of that name: no scope
    its lookup passes through binds it or declares it `global`, and no
    scope rebinds the module's (`list = lambda: __all__` makes `list()` hand
    back the module's list, Greptile, PR #3624). A binding that can only run
    after the read does not count."""
    root = name
    while root.parent is not None:
        root = root.parent
    uses: dict[int, set[_NameUse]] = {}
    for found in _python_names(root, (name.text or b"").decode()):
        use = _python_name_use(found)
        walrus = (
            found.parent is not None and found.parent.type == cs.TS_PY_NAMED_EXPRESSION
        )
        scope = _python_name_scope(found, walrus=walrus and use is _NameUse.BIND)
        if use is _NameUse.BIND and _python_binds_after(found, name, scope):
            continue
        uses.setdefault(scope.id, set()).add(use)
    if any({_NameUse.GLOBAL, _NameUse.BIND} <= seen for seen in uses.values()):
        return False
    scope = _python_name_scope(name)
    from_inner = False
    while True:
        if not (from_inner and scope.type == cs.TS_PY_CLASS_DEFINITION):
            seen = uses.get(scope.id, set())
            if _NameUse.BIND in seen or _NameUse.GLOBAL in seen:
                return False
        if scope.parent is None:
            return True
        from_inner = from_inner or scope.type != cs.TS_PY_CLASS_DEFINITION
        scope = _python_name_scope(scope)


def _python_binds_after(bound: Node, read: Node, scope: Node) -> bool:
    """Whether `bound`, a binding in the module or class body `scope`, sits
    in a later statement of that body than the one holding `read`, which
    reads the name as its statement runs, so the binding runs only after the
    read (Greptile, PR #3624). A read in a def or lambda body runs whenever
    it is called, and a binding in the same statement (a loop) may run
    before it, so neither counts as after."""
    if scope.parent is not None and scope.type != cs.TS_PY_CLASS_DEFINITION:
        return False
    reading = _python_body_statement(read, scope)
    binding = _python_body_statement(bound, scope)
    return (
        reading is not None
        and binding is not None
        and not _runs_later(read, reading)
        and binding.start_byte >= reading.end_byte
    )


def _python_body_statement(node: Node, scope: Node) -> Node | None:
    """The statement of the module or class body `scope` that holds `node`,
    or None when `node` is not inside it."""
    body = scope if scope.parent is None else scope.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return None
    child, current = node, node.parent
    while current is not None:
        if current.id == body.id:
            return child
        child, current = current, current.parent
    return None


def _python_class_all_changes(klass: Node, writes: list[Node]) -> list[str]:
    """Literal list mutations run directly in a top-level class body (#3579).

    Before the first possible class binding, a bare `__all__` reads the
    module's list. A later mutation of a fresh class list is already absent
    from `writes`. A conditional binding or alias leaves ownership uncertain.
    """
    first_binding = min(
        (
            name.start_byte
            for name in _python_dunder_all_names(klass)
            if _python_name_use(name) is _NameUse.BIND
            and _python_name_scope(name).id == klass.id
        ),
        default=klass.end_byte,
    )
    names: list[str] = []
    for write in writes:
        direct = _python_body_statement(write, klass)
        attr = write.parent
        call = attr.parent if attr is not None else None
        if (
            write.start_byte >= first_binding
            or direct is None
            or direct.type != cs.TS_PY_EXPRESSION_STATEMENT
            or attr is None
            or call is None
            or call.type != cs.TS_PY_CALL
            or (stmt_call := direct.named_child(0)) is None
            or stmt_call.id != call.id
            or not _is_field(call, cs.TS_FIELD_FUNCTION, attr)
            or not _is_field(attr, cs.FIELD_OBJECT, write)
        ):
            raise _UnreadableDunderAll
        names.extend(_readable(_python_dunder_all_call_part(call)))
    return names


class _NameSites(NamedTuple):
    """Each occurrence of a name in a statement, with its use and its scope,
    and the uses each scope makes of the name, by the scope's node id."""

    found: list[tuple[Node, _NameUse, Node]]
    uses: dict[int, set[_NameUse]]

    def reaches_module(self, name: Node, use: _NameUse, scope: Node) -> bool:
        """Whether the occurrence is the module's name, not one a scope
        around it binds as its own."""
        if _python_module_owns(scope, self.uses):
            return True
        return (
            use in (_NameUse.READ, _NameUse.MUTATE)
            or (use is _NameUse.BIND and _is_augmented_assign_target(name))
        ) and _python_class_body_reaches_module(name, scope, self.found, self.uses)


def _python_is_walrus_target(name: Node) -> bool:
    return name.parent is not None and name.parent.type == cs.TS_PY_NAMED_EXPRESSION


def _python_name_sites(statement: Node, name: str) -> _NameSites:
    sites = _NameSites([], {})
    for node in _python_names(statement, name):
        use = _python_name_use(node)
        walrus = use is _NameUse.BIND and _python_is_walrus_target(node)
        scope = _python_name_scope(node, walrus=walrus)
        sites.uses.setdefault(scope.id, set()).add(use)
        sites.found.append((node, use, scope))
    return sites


def _python_module_uses(
    statement: Node, names: Iterable[str]
) -> Iterator[tuple[str, Node, _NameUse]]:
    """Each use the statement makes of the module's own `names`."""
    for name in names:
        sites = _python_name_sites(statement, name)
        for node, use, scope in sites.found:
            if sites.reaches_module(node, use, scope):
                yield name, node, use


def _python_callable_may_run(callable_node: Node, root: Node) -> bool:
    """Whether `callable_node`, a def or lambda, may be invoked while the
    module runs. An uncalled `def __dir__()` or a `list = lambda: __all__`
    bound after every call to `list()` never exposes `__all__` at import."""
    parent = callable_node.parent
    if parent is not None and parent.type == cs.TS_PY_DECORATED_DEFINITION:
        return True
    names = _python_callable_names(callable_node)
    return not names or any(_python_may_call(name, names, root) for name in names)


def _python_callable_names(callable_node: Node) -> list[Node]:
    """The names a def, or a lambda a plain assignment binds, is called by;
    none when anything else holds it."""
    if callable_node.type == cs.TS_PY_FUNCTION_DEFINITION:
        name = callable_node.child_by_field_name(cs.FIELD_NAME)
        return [] if name is None else [name]
    child, parent = callable_node, callable_node.parent
    while parent is not None and parent.type == cs.TS_PY_PARENTHESIZED_EXPRESSION:
        child, parent = parent, parent.parent
    names: list[Node] = []
    while (
        parent is not None
        and parent.type == cs.TS_PY_ASSIGNMENT
        and _is_field(parent, cs.TS_FIELD_RIGHT, child)
    ):
        left = parent.child_by_field_name(cs.TS_FIELD_LEFT)
        if left is None or left.type != cs.TS_PY_IDENTIFIER:
            return []
        names.append(left)
        child, parent = parent, parent.parent
    if parent is None or parent.type != cs.TS_PY_EXPRESSION_STATEMENT:
        return []
    return names


def _python_may_call(name: Node, names: Sequence[Node], root: Node) -> bool:
    """Whether anything but `names` uses the callable `name` binds once it is
    bound; a name of a class body is taken to be used."""
    scope = _python_name_scope(name)
    if name.text is None or scope.type == cs.TS_PY_CLASS_DEFINITION:
        return True
    bound = {n.id for n in names}
    return any(
        use.id not in bound
        and _python_name_use(use) in (_NameUse.READ, _NameUse.MUTATE)
        and not _python_binds_after(name, use, scope)
        for use in _python_names(root, name.text.decode())
    )


def _unwrap_python_parens(node: Node) -> Node:
    cur = node
    while (
        cur.type == cs.TS_PY_PARENTHESIZED_EXPRESSION and len(cur.named_children) == 1
    ):
        cur = cur.named_children[0]
    return cur


def _python_is_module_alias_read(
    node: Node, statement: Node, aliases: Collection[str]
) -> bool:
    """Whether `node` is a read of a tracked module-level alias in `aliases`
    rather than a local or class-local binding that shadows the same name."""
    if node.type != cs.TS_PY_IDENTIFIER or node.text is None:
        return False
    alias = node.text.decode()
    if alias not in aliases:
        return False
    sites = _python_name_sites(statement, alias)
    scope = _python_name_scope(node)
    if _python_module_owns(scope, sites.uses):
        return True
    if (
        scope.type != cs.TS_PY_CLASS_DEFINITION
        or _NameUse.GLOBAL in sites.uses.get(scope.id, set())
        or not _python_module_owns(_python_name_scope(scope), sites.uses)
    ):
        return False
    return not any(
        use is _NameUse.BIND
        and bound_scope.id == scope.id
        and _python_may_bind_before(bound, node, scope)
        for bound, use, bound_scope in sites.found
    )


def _python_may_bind_before(bound: Node, read: Node, scope: Node) -> bool:
    """Whether `bound`, a binding in the body of `scope`, may run before
    `read` does: it stands before it, or in a loop."""
    current = bound.parent
    while current is not None and current.id != scope.id:
        if current.type in (cs.TS_PY_FOR_STATEMENT, cs.TS_PY_WHILE_STATEMENT):
            return True
        current = current.parent
    if _python_is_walrus_target(bound):
        return bound.start_byte <= read.start_byte
    return _python_statement_end(bound) <= read.start_byte


def _python_harmless_value(
    node: Node, statement: Node, aliases: Collection[str] = ()
) -> bool:
    """Whether `node` evaluates to a built-in scalar/container literal (or a
    tracked `list[str]` alias) whose comparisons cannot invoke user code."""
    cur = _unwrap_python_parens(node)
    if cur.type in cs.PY_HARMLESS_SCALAR_TYPES:
        return True
    if cur.type == cs.TS_PY_IDENTIFIER:
        return _python_is_module_alias_read(cur, statement, aliases)
    if cur.type == cs.TS_PY_UNARY_OPERATOR:
        return _python_operand_type(cur) in (cs.TS_PY_INTEGER, cs.TS_PY_FLOAT)
    entries = _python_entries(cur)
    if cur.type == cs.TS_PY_DICTIONARY:
        if any(e.type != cs.TS_PY_PAIR or len(e.named_children) != 2 for e in entries):
            return False
        entries = [part for pair in entries for part in pair.named_children]
    elif cur.type not in (cs.TS_PY_LIST, cs.TS_PY_TUPLE, cs.TS_PY_SET):
        return False
    return all(_python_harmless_value(e, statement, aliases) for e in entries)


def _python_operand_type(unary: Node) -> str | None:
    """The type of what `-x`, `+x` or `~x` applies to."""
    operand = unary.child_by_field_name(cs.TS_FIELD_ARGUMENT)
    return None if operand is None else _unwrap_python_parens(operand).type


def _python_is_list_read(node: Node, statement: Node, aliases: Collection[str]) -> bool:
    """Whether `node` is a list display or a read of a tracked alias."""
    value = _unwrap_python_parens(node)
    return value.type == cs.TS_PY_LIST or _python_is_module_alias_read(
        value, statement, aliases
    )


def _python_comparison_is_harmless(
    comp: Node, child: Node, statement: Node, aliases: Collection[str] = ()
) -> bool:
    operators = comp.children_by_field_name(cs.TS_FIELD_OPERATORS)
    operator_ids = {op.id for op in operators}
    operands = [
        c
        for c in comp.named_children
        if c.id not in operator_ids and c.type != cs.TS_COMMENT
    ]
    if len(operands) != len(operators) + 1:
        return False
    return all(
        _python_operator_is_harmless(left, operator, right, child, statement, aliases)
        for left, operator, right in zip(operands, operators, operands[1:])
        if child.id in {left.id, right.id}
    )


def _python_operator_is_harmless(
    left: Node,
    operator: Node,
    right: Node,
    child: Node,
    statement: Node,
    aliases: Collection[str],
) -> bool:
    """`_python_comparison_is_harmless` for one operator of a chain, whose
    `left` or `right` is the list `child`."""
    text = operator.text.decode() if operator.text is not None else ""
    if cs.PY_OP_IN in text.split():
        return left.id != child.id or (
            _unwrap_python_parens(right).type in cs.PY_HARMLESS_CONTAINER_TYPES
            and _python_harmless_value(right, statement, aliases)
        )
    if text not in cs.PY_COMPARISON_DUNDERS or left.id == right.id:
        return True
    other = right if left.id == child.id else left
    return (
        text in cs.PY_EQUALITY_OPERATORS
        or _python_is_list_read(other, statement, aliases)
    ) and _python_harmless_value(other, statement, aliases)


def _python_binary_is_harmless(
    bop: Node, child: Node, statement: Node, aliases: Collection[str] = ()
) -> bool:
    op_node = bop.child_by_field_name(cs.FIELD_OPERATOR)
    op_text = (
        op_node.text.decode()
        if op_node is not None and op_node.text is not None
        else ""
    )
    left = bop.child_by_field_name(cs.TS_FIELD_LEFT)
    right = bop.child_by_field_name(cs.TS_FIELD_RIGHT)
    if left is None or right is None:
        return False
    other = _unwrap_python_parens(right if left.id == child.id else left)
    if op_text == cs.PY_OP_ADD:
        return _python_is_list_read(
            other, statement, aliases
        ) and _python_harmless_value(other, statement, aliases)
    if op_text == cs.PY_OP_MUL:
        return other.type in (cs.TS_PY_INTEGER, cs.TS_PY_TRUE, cs.TS_PY_FALSE) or (
            other.type == cs.TS_PY_UNARY_OPERATOR
            and _python_operand_type(other) == cs.TS_PY_INTEGER
        )
    return False


def _python_read_is_harmless(
    identifier: Node,
    statement: Node,
    root: Node,
    aliases: Collection[str] = (),
) -> bool:
    """Whether reading `identifier` (a mutable `__all__` list or alias) cannot
    bind another reference to that list or pass it to code that mutates it."""
    if _python_never_runs(identifier, _python_name_scope(identifier)):
        return True
    outer = _python_outermost_callable(identifier, statement)
    if outer is not None and not _python_callable_may_run(outer, root):
        return True
    child, parent = identifier, identifier.parent
    while parent is not None and parent.type in (
        cs.TS_PY_PARENTHESIZED_EXPRESSION,
        cs.TS_PY_BOOLEAN_OPERATOR,
    ):
        child, parent = parent, parent.parent
    if parent is None:
        return True
    if parent.type == cs.TS_PY_COMPARISON_OPERATOR:
        return _python_comparison_is_harmless(parent, child, statement, aliases)
    if parent.type == cs.TS_PY_BINARY_OPERATOR:
        return _python_binary_is_harmless(parent, child, statement, aliases)
    if parent.type == cs.TS_ARGUMENT_LIST:
        return _python_passed_to_reader(parent)
    return _python_only_reads(parent, child)


def _python_outermost_callable(identifier: Node, statement: Node) -> Node | None:
    """The outermost def or lambda of `statement` whose body holds
    `identifier`."""
    outermost: Node | None = None
    child, current = identifier, identifier.parent
    while current is not None and child.id != statement.id:
        if current.type in cs.PY_CALLABLE_CLOSURE_TYPES and _is_field(
            current, cs.FIELD_BODY, child
        ):
            outermost = current
        child, current = current, current.parent
    return outermost


# The field each of these reads a value through without handing it on.
_PY_READING_FIELDS = {
    **dict.fromkeys(
        (
            cs.TS_PY_IF_STATEMENT,
            cs.TS_PY_ELIF_CLAUSE,
            cs.TS_PY_WHILE_STATEMENT,
            cs.TS_PY_IF_CLAUSE,
        ),
        cs.TS_FIELD_CONDITION,
    ),
    **dict.fromkeys(
        (cs.TS_PY_FOR_STATEMENT, cs.TS_PY_FOR_IN_CLAUSE), cs.TS_FIELD_RIGHT
    ),
    cs.TS_PY_SUBSCRIPT: cs.FIELD_VALUE,
}


def _python_only_reads(parent: Node, child: Node) -> bool:
    """Whether `parent` tests, loops over or indexes `child`, or drops it."""
    if parent.type in (cs.TS_PY_EXPRESSION_STATEMENT, cs.TS_PY_NOT_OPERATOR):
        return True
    if parent.type == cs.TS_PY_ASSERT_STATEMENT:
        return parent.named_children[0].id == child.id
    field = _PY_READING_FIELDS.get(parent.type)
    return field is not None and _is_field(parent, field, child)


def _python_passed_to_reader(arguments: Node) -> bool:
    """Whether the call these arguments belong to is one of a builtin that
    only reads a sequence, such as `len` or `sorted`."""
    call = arguments.parent
    if call is None or call.type != cs.TS_PY_CALL:
        return False
    func = call.child_by_field_name(cs.TS_FIELD_FUNCTION)
    return (
        func is not None
        and func.type == cs.TS_PY_IDENTIFIER
        and func.text is not None
        and func.text.decode() in cs.PY_READONLY_SEQUENCE_BUILTINS
        and _python_names_builtin(func)
    )


def _python_alias_escapes_or_writes(
    statement: Node,
    aliases: Collection[str],
    root: Node,
    *,
    mutable_list: bool,
    deferred_unsafe_reads: set[str] | None = None,
) -> list[Node]:
    """Writes to a tracked alias of `__all__`, raising _UnreadableDunderAll (or
    _LateDunderAll) when the mutable list escapes into another binding or call."""
    writes = list(_python_dunder_all_writes(statement, mutable_list=mutable_list))
    escapes = False
    for alias, node, use in _python_module_uses(statement, aliases):
        if use is _NameUse.READ:
            if not _python_read_is_harmless(node, statement, root, aliases):
                _note_late_read(
                    alias, node, statement, mutable_list, deferred_unsafe_reads
                )
                escapes = mutable_list
        elif alias != cs.PY_DUNDER_ALL and _python_changes_alias(node, use, statement):
            if _runs_later(node, statement):
                raise _LateDunderAll
            writes += [node] * mutable_list
    if any(_runs_later(write, statement) for write in writes):
        raise _LateDunderAll
    if escapes:
        raise _UnreadableDunderAll
    return writes


def _note_late_read(
    alias: str,
    node: Node,
    statement: Node,
    mutable_list: bool,
    deferred_unsafe_reads: set[str] | None,
) -> None:
    """Note an unsafe read a def or lambda body makes, which hands `alias` on
    whenever it is called."""
    if not _runs_later(node, statement):
        return
    if deferred_unsafe_reads is not None:
        deferred_unsafe_reads.add(alias)
    if mutable_list:
        raise _LateDunderAll


def _python_changes_alias(node: Node, use: _NameUse, statement: Node) -> bool:
    return use is _NameUse.MUTATE or (
        use is _NameUse.BIND and not _is_top_level_rebind_target(node, statement)
    )


def _is_top_level_rebind_target(identifier: Node, statement: Node) -> bool:
    """Whether `identifier` is a bare target in a plain top-level `a = b = rhs`
    assignment of `statement`, which rebinds the alias without mutating the list
    it previously pointed to."""
    if statement.type != cs.TS_PY_EXPRESSION_STATEMENT:
        return False
    parent = identifier.parent
    if (
        parent is None
        or parent.type != cs.TS_PY_ASSIGNMENT
        or not _is_field(parent, cs.TS_FIELD_LEFT, identifier)
    ):
        return False
    cur: Node | None = parent
    while cur is not None and cur.type == cs.TS_PY_ASSIGNMENT:
        nxt = cur.parent
        if (
            nxt is not None
            and nxt.type == cs.TS_PY_ASSIGNMENT
            and not _is_field(nxt, cs.TS_FIELD_RIGHT, cur)
        ):
            return False
        cur = nxt
    return cur is not None and cur.id == statement.id


def _python_dunder_all_change(
    statement: Node,
    aliases: Collection[str] = (cs.PY_DUNDER_ALL,),
    root: Node | None = None,
    *,
    mutable_list: bool = False,
    deferred_unsafe_reads: set[str] | None = None,
) -> list[str] | None:
    """What one top-level statement adds to `__all__`, as
    _python_dunder_all_part reads it; None when it leaves `__all__` alone.
    A change the literals do not spell (inside a block, by a function,
    through an alias, `del`, or an import) raises _UnreadableDunderAll, or
    _LateDunderAll when it runs in a def or lambda."""
    module_root = root if root is not None else statement
    if statement.type == cs.TS_PY_EXPRESSION_STATEMENT:
        try:
            if (
                part := _python_dunder_all_part(
                    statement, aliases, mutable_list=mutable_list
                )
            ) is not None:
                return part
        except _UnreadableDunderAll:
            _python_alias_escapes_or_writes(
                statement,
                aliases,
                module_root,
                mutable_list=mutable_list,
                deferred_unsafe_reads=deferred_unsafe_reads,
            )
            raise
    writes = _python_alias_escapes_or_writes(
        statement,
        aliases,
        module_root,
        mutable_list=mutable_list,
        deferred_unsafe_reads=deferred_unsafe_reads,
    )
    if any(_runs_later(write, statement) for write in writes):
        raise _LateDunderAll
    if not writes:
        return None
    definition = statement.child_by_field_name(cs.FIELD_DEFINITION) or statement
    if definition.type == cs.TS_PY_CLASS_DEFINITION:
        return _python_class_all_changes(definition, writes)
    # `def f(x=__all__.append("A"))` changes the module's list as the def
    # runs, and only when that def runs as this statement does; any other
    # change here is one the literals do not spell.
    names: list[str] = []
    for write in sorted(writes, key=lambda w: w.start_byte):
        names += _python_dunder_all_default_part(write, statement, aliases)
    return names


def _python_dunder_all_default_runs(defined: Node, statement: Node) -> bool:
    """Whether `defined`, the def or lambda a parameter default belongs to,
    runs exactly once, unconditionally, as `statement` runs."""
    if defined.type == cs.TS_PY_FUNCTION_DEFINITION:
        parent = defined.parent
        return defined.id == statement.id or (
            parent is not None
            and parent.type == cs.TS_PY_DECORATED_DEFINITION
            and parent.id == statement.id
        )
    if defined.type != cs.TS_PY_LAMBDA:
        return False
    # `name = lambda x=__all__.append("A"): ...`, the statement's expression.
    assignment = next(iter(statement.named_children), None)
    return (
        statement.type == cs.TS_PY_EXPRESSION_STATEMENT
        and assignment is not None
        and assignment.type == cs.TS_PY_ASSIGNMENT
        and _is_field(assignment, cs.TS_FIELD_RIGHT, defined)
    )


def _python_dunder_all_default_part(
    write: Node,
    statement: Node,
    aliases: Collection[str] = (cs.PY_DUNDER_ALL,),
) -> list[str]:
    """What a parameter default that is exactly an `__all__.append("x")` or
    `__all__.extend([...])` call adds, when its def or lambda runs exactly
    once as `statement` does; raises _UnreadableDunderAll for any other
    write of the module's `__all__`."""
    call = write.parent.parent if write.parent is not None else None
    if call is None or call.type != cs.TS_PY_CALL:
        raise _UnreadableDunderAll
    value = call
    while (
        value.parent is not None
        and value.parent.type == cs.TS_PY_PARENTHESIZED_EXPRESSION
    ):
        value = value.parent
    parameter = value.parent
    if (
        parameter is None
        or parameter.type not in cs.PY_NAMED_PARAMETER_TYPES
        or not _is_field(parameter, cs.FIELD_VALUE, value)
    ):
        raise _UnreadableDunderAll
    # A default runs when its def or lambda is defined. The parameter's
    # parent is the parameters node, and that node's parent is the callable;
    # it counts only when that callable runs as the statement does. A def in
    # a branch, class body or another callable's default does not (Greptile
    # and CodeRabbit, PR #3624).
    parameters = parameter.parent
    defined = parameters.parent if parameters is not None else None
    if (
        parameters is None
        or defined is None
        or parameters.type not in (cs.TS_PY_PARAMETERS, cs.TS_PY_LAMBDA_PARAMETERS)
        or not _python_dunder_all_default_runs(defined, statement)
    ):
        raise _UnreadableDunderAll
    return _readable(_python_dunder_all_call_part(call, aliases))


def _python_name_has_deferred_hazard_after(
    root: Node, name: str, after_byte: int
) -> bool:
    """Whether an earlier statement in `root` defines a callable that may still
    run at or after `after_byte` and mutates, rebinds, or unsafely reads the
    module's `name`."""
    for stmt in root.named_children:
        if stmt.start_byte >= after_byte:
            break
        for _, node, use in _python_module_uses(stmt, (name,)):
            if _runs_later(node, stmt) and (
                use in (_NameUse.MUTATE, _NameUse.BIND)
                or (
                    use is _NameUse.READ
                    and not _python_read_is_harmless(node, stmt, root, (name,))
                )
            ):
                return True
    return False


class _DunderAllReader:
    """Reads what a module's `__all__` lists, one top-level statement after
    the other, and which other names hold the same list."""

    __slots__ = ("_root", "_names", "_defined", "_is_tuple", "_aliases", "_late_reads")

    def __init__(self, root: Node) -> None:
        self._root = root
        # None once the source no longer spells what `__all__` holds.
        self._names: list[str] | None = []
        self._defined = False
        self._is_tuple = False
        self._aliases: set[str] = {cs.PY_DUNDER_ALL}
        # The names a def or lambda body may hand on whenever it is called.
        self._late_reads: set[str] = set()

    def read(self) -> frozenset[str] | None:
        for statement in self._root.named_children:
            try:
                self._take(statement)
            except _LateDunderAll:
                return None
            except _UnreadableDunderAll:
                self._set(None)
        if not self._defined or self._names is None:
            return None
        return frozenset(self._names)

    def _set(self, names: list[str] | None, is_tuple: bool = False) -> None:
        self._defined, self._names, self._is_tuple = True, names, is_tuple

    def _take(self, statement: Node) -> None:
        if self._drops_aliases(statement):
            return
        assignment = _python_statement_assignment(statement)
        chain = _python_assignment_chain(assignment) if assignment is not None else None
        if chain is not None and self._binds_aliases(statement, *chain):
            return
        part = _python_dunder_all_change(
            statement,
            self._aliases,
            self._root,
            mutable_list=self._defined
            and not self._is_tuple
            and self._names is not None,
            deferred_unsafe_reads=self._late_reads,
        )
        # When a plain assignment rebinds an old alias (`_exported = []`)
        # without touching `__all__`, drop that name from the aliases (#3580).
        if chain is not None and cs.PY_DUNDER_ALL not in chain[0]:
            self._aliases.difference_update(chain[0])
        if part is not None:
            self._add(part, assignment)

    def _add(self, part: list[str], assignment: Node | None) -> None:
        # A plain assignment replaces what earlier statements listed; only
        # `+=`, `.append` and `.extend` add to it (Greptile, PR #2989).
        if assignment is not None and _is_dunder_all_target(assignment):
            value = _unwrap_py_parens(assignment.child_by_field_name(cs.TS_FIELD_RIGHT))
            self._set(list(part), value is not None and value.type == cs.TS_PY_TUPLE)
            self._aliases = {cs.PY_DUNDER_ALL}
        else:
            self._defined = True
            if self._names is not None:
                self._names += part
        if (
            not self._is_tuple
            and self._names is not None
            and self._aliases & self._late_reads
        ):
            raise _LateDunderAll

    def _drops_aliases(self, statement: Node) -> bool:
        """Take a `del x` of names other than `__all__`."""
        targets = statement.named_children
        if statement.type != cs.TS_PY_DELETE_STATEMENT or any(
            c.type != cs.TS_PY_IDENTIFIER or c.text == cs.PY_DUNDER_ALL.encode()
            for c in targets
        ):
            return False
        self._aliases -= {(c.text or b"").decode() for c in targets}
        return True

    def _binds_aliases(
        self, statement: Node, targets: list[str], rhs: Node | None
    ) -> bool:
        """Take a plain `a = b = rhs` that sets `__all__` or names its list;
        False for any other, which the general analyzer reads."""
        value = _unwrap_py_parens(rhs)
        shares = (
            value is not None
            and value.type == cs.TS_PY_IDENTIFIER
            and value.text is not None
            and value.text.decode() in self._aliases
        )
        sets_all = cs.PY_DUNDER_ALL in targets
        if shares and (self._defined or not sets_all):
            self._share(targets, statement)
        elif shares:
            self._set(None)
        elif sets_all:
            self._replace(statement, targets, rhs, value)
        return shares or sets_all

    def _share(self, targets: list[str], statement: Node) -> None:
        """`targets` name what `__all__` holds: one list with it, or a tuple,
        which nothing changes."""
        if self._defined and not self._is_tuple:
            self._refuse_late_changes(
                [t for t in targets if t not in self._aliases], statement
            )
            self._aliases.update(targets)
        elif cs.PY_DUNDER_ALL not in targets:
            self._aliases.difference_update(targets)

    def _replace(
        self, statement: Node, targets: list[str], rhs: Node | None, value: Node | None
    ) -> None:
        """`__all__` holds a new value, and every other target with it."""
        names = _python_literal_names(rhs)
        if names is None:
            _python_alias_escapes_or_writes(
                statement,
                self._aliases,
                self._root,
                mutable_list=False,
                deferred_unsafe_reads=self._late_reads,
            )
            self._aliases = set(targets)
            self._set(None)
            return
        is_tuple = value is not None and value.type == cs.TS_PY_TUPLE
        if not is_tuple:
            if not self._late_reads.isdisjoint(targets):
                raise _LateDunderAll
            self._refuse_late_changes(targets, statement)
        self._aliases = {cs.PY_DUNDER_ALL} if is_tuple else set(targets)
        self._set(names, is_tuple)

    def _refuse_late_changes(self, names: Iterable[str], statement: Node) -> None:
        if any(
            _python_name_has_deferred_hazard_after(self._root, name, statement.end_byte)
            for name in names
        ):
            raise _LateDunderAll


def _python_statement_assignment(statement: Node) -> Node | None:
    """The assignment an expression statement is, if it is one."""
    if statement.type != cs.TS_PY_EXPRESSION_STATEMENT:
        return None
    expression = next(iter(statement.named_children), None)
    if expression is None or expression.type != cs.TS_PY_ASSIGNMENT:
        return None
    return expression


def _python_dunder_all(root: Node) -> frozenset[str] | None:
    """The names a Python module's `__all__` lists, read from its literal.

    None when the module sets none at its top level, or builds it in a way
    the source does not spell out; a star import then binds every public
    name, as it does for a module without one. An empty `__all__` binds
    nothing.
    """
    return _DunderAllReader(root).read()


class _KnownModules(NamedTuple):
    """The modules of the run and the tables that look one up by a name."""

    paths: dict[str, str]
    qns: set[str]
    aliases: dict[str, list[str]]
    siblings: StemSiblingModules
    suffixes: tuple[dict[str, list[str]], dict[str, list[tuple[str, list[str]]]]]


class ImportProcessor:
    __slots__ = (
        "repo_path",
        "project_name",
        "ingestor",
        "function_registry",
        "exclude_paths",
        "unignore_paths",
        "module_qn_to_file_path",
        "import_mapping",
        "csharp_static_imports",
        "csharp_global_static_imports",
        "csharp_global_usings",
        "java_static_imports",
        "lua_member_aliases",
        "lua_returned_tables",
        "lua_factory_delegates",
        "lua_table_parents",
        "commonjs_direct_exports",
        "esm_default_exports",
        "conditional_imports",
        "python_import_rebinds",
        "python_module_all",
        "python_binding_order",
        "python_runtime_exports",
        "python_runtime_export_states",
        "_active_py_stmt_imports",
        "php_functions",
        "php_names",
        "_php_edges",
        "php_function_imports",
        "php_const_imports",
        "php_module_namespaces",
        "php_class_index",
        "php_class_module",
        "js_ts_bare_imports",
        "js_ts_package_imports",
        "js_member_imports",
        "dart_analyzer",
        "scala_semanticdb",
        "lua_lsp",
        "rust_scip",
        "ts_bindings",
        "_tsconfig_rules",
        "_tsconfig_extended",
        "_js_workspace_packages",
        "_js_workspace_manifests",
        "_js_workspace_unread",
        "stdlib_extractor",
        "_is_local_module_cached",
        "_is_local_java_import_cached",
        "_java_source_root_prefix_cached",
        "_java_module_prefixes",
        "java_generated_roots",
        "_project_named_package",
        "_repo_is_package",
        "_map_py_source_root",
        "_map_go_import_path",
        "go_module_paths",
        "_map_js_workspace_import",
        "_cpp_module_qn_map",
        "_cpp_qn_to_rel",
        "_cpp_headers_by_name",
        "_cpp_angle_headers",
        "_julia_file_stems",
        "_julia_declared",
        "_julia_scope_declared",
        "_julia_scope_bindings",
        "systemverilog",
        "_lean_names",
        "_lean_private_imports",
        "lean_declaration_modules",
        "_deferred_import_edges",
        "unresolved_specifiers",
        "unresolved_references",
        "js_export_bindings",
        "js_dynamic_imports",
        "_js_missing_file_modules",
        "_import_sites",
        "_import_site_owners",
        "_import_site_writers",
        "_inferred_module_imports",
        "_csharp_module_namespaces",
        "_csharp_module_identifiers",
        "_csharp_recovered_usings",
        "_cpp_declaration_mappings",
        "_cpp_include_targets",
        "_cpp_shadowed_include_targets",
        "_python_displaced_eager_imports",
        "_python_deferred_modules",
        "_emitted_py_runtime_edges",
        "_cpp_shadowed_include_sites",
        "_js_unbound_imports",
        "_dart_packages",
        "_rust_dir_listing",
        "_rust_entry_mod_decls",
        "_rust_module_mod_decls",
        "_rust_redirect_parents",
        "_rust_explicit_targets",
        "_rust_auto_build_flags",
        "_rust_auto_discovery_flags",
        "_rust_workspace_crates",
        "_rust_pkg_deps",
        "_rust_dep_closures",
        "_rust_qn_packages",
        "_rust_dep_members",
        "_rust_member_packages",
        "_rust_inline_scope_keys",
        "rust_impl_self_paths",
        "rust_impl_trait_paths",
        "rust_borrowed_trait_args",
        "rust_impl_parameters",
        "_rust_impl_self_path_keys",
        "_rust_pending_fn_scope_uses",
        "rust_fn_scope_imports",
        "rust_fn_scope_mod_imports",
        "rust_block_items",
        "rust_block_item_qns",
        "dart_prefix_shadows",
        "dart_import_aliases",
        "dart_bare_imports",
        "dart_exports",
        "dart_part_of",
        "dart_exposed_libraries",
        "rust_block_scope_imports",
        "rust_self_module_imports",
        "rust_restricted_use_names",
        "_rust_restricted_use_keys",
        "rust_restricted_mod_names",
        "_rust_restricted_mod_keys",
        "_rust_fn_scope_keys",
        "_rust_pending_mod_scope_uses",
        "_rust_mod_scope_registry",
        "_rust_mod_scope_shadows",
        "_scala_scans",
        "_scala_imports",
        "_scala_block_imports",
        "_scala_resolved_edges",
        "_scala_requeue",
        "_scala_import_members",
        "_scala_package_index",
    )

    def __init__(
        self,
        repo_path: Path,
        project_name: str,
        ingestor: IngestorProtocol | None = None,
        function_registry: FunctionRegistryTrieProtocol | None = None,
        exclude_paths: frozenset[str] | None = None,
        unignore_paths: frozenset[str] | None = None,
        module_qn_to_file_path: dict[str, Path] | None = None,
    ) -> None:
        self.repo_path = repo_path
        self.project_name = project_name
        self.ingestor = ingestor
        self.function_registry = function_registry
        # Walk filters mirrored from the indexer so redirect sweeps see the same file set (#1088).
        self.exclude_paths = exclude_paths
        self.unignore_paths = unignore_paths
        # Shared module -> file map; needed because dotted stems (`url.test.ts`) lose dir boundaries in qns (#2565).
        self.module_qn_to_file_path: dict[str, Path] = (
            module_qn_to_file_path if module_qn_to_file_path is not None else {}
        )
        self.lua_member_aliases: dict[str, dict[str, LuaMemberAlias]] = {}
        self.lua_returned_tables: dict[str, str] = {}
        self.lua_factory_delegates: dict[str, tuple[str, str]] = {}
        self.lua_table_parents: dict[str, dict[str, str]] = {}
        self.import_mapping: dict[str, dict[str, str]] = {}
        # C# `using static N.T;` per module: {(enclosing_ns, type_path)}, "" for file-level (#2005).
        self.csharp_static_imports: dict[str, set[tuple[str, str]]] = {}
        # C# `global using [static]` keyed by declaring module so re-parse/removal drops only its own.
        self.csharp_global_static_imports: dict[str, set[str]] = {}
        self.csharp_global_usings: dict[str, set[str]] = {}
        # Java `import static` per module in source order (distinct from type/package imports, #2544).
        self.java_static_imports: dict[str, list[JavaStaticImport]] = {}
        # Whole-module direct exports: CJS `module.exports = fn` and ESM `export default` -> target qn (#2724).
        self.commonjs_direct_exports: dict[str, str] = {}
        self.esm_default_exports: dict[str, str] = {}
        # Python imports nested under if/try (dead-code fan-out treats same-named defs as fallback variants).
        self.conditional_imports: dict[str, set[str]] = {}
        # All targets for rebound Python names across try/if branches (#2360).
        self.python_import_rebinds: dict[str, dict[str, set[str]]] = {}
        # Literal Python `__all__` per module; absent when omitted or dynamic (#2928).
        self.python_module_all: dict[str, frozenset[str]] = {}
        # Python import-map keys in last-bound order when different from `import_mapping` insertion order.
        self.python_binding_order: dict[str, tuple[str, ...]] = {}
        # Python module-namespace runtime imports in last-bound source order (excludes function/class/TYPE_CHECKING imports).
        self.python_runtime_exports: dict[str, dict[str, str]] = {}
        self.python_runtime_export_states: dict[str, PythonRuntimeExports] = {}
        self._active_py_stmt_imports: list[tuple[str, str]] | None = None
        # Lazy C++ repo-wide file map, built on first `#include`.
        self._cpp_module_qn_map: dict[str, str] | None = None
        self._cpp_qn_to_rel: dict[str, str] = {}
        # Each header's dotted path and repo path, by its last two segments.
        self._cpp_headers_by_name: dict[str, list[tuple[str, str]]] | None = None
        self._cpp_angle_headers: dict[tuple[str, str], str] = {}
        # Julia file -> nested-scope map key -> bindings written; parse record (survives layout cache resets, #3787).
        self._julia_scope_bindings: dict[str, dict[str, dict[str, str]]] = {}
        self.systemverilog = SystemVerilogProject()
        # Lean project-wide names (lazy), non-public module imports, and decl qn -> owning module.
        self._lean_names: LeanNames | None = None
        self._lean_private_imports: dict[str, set[str]] = {}
        self.lean_declaration_modules: dict[str, str] = {}
        # IMPORTS edges deferred until all files parse so internal targets verify against full registry (#652).
        self._deferred_import_edges: list[DeferredImportEdge] = []
        # Per module qn: the LITERAL relative specifiers ("./index") that named
        # no file on disk when this module was parsed. A relative JS/TS import
        # of a path that does not exist yet has its IMPORTS edge dropped at
        # flush as an unverifiable internal target, so the target-side lookup
        # that finds waiting importers has no row to match and the waiter is
        # never re-parsed when the file is finally created (issue #1714).
        # Recorded here so the importer stays findable from the path alone.
        # A bare specifier a project rule maps to a missing file is kept too
        # (`JsImportTarget.awaits_file`): its ExternalModule edge is spelled
        # with dots, which no created file's path matches.
        self.unresolved_specifiers: dict[str, set[str]] = {}
        # Unresolved names per module across import/class/call passes, written to Module nodes (#1568).
        self.unresolved_references: dict[str, set[str]] = {}
        # JS/TS module -> {exported_name: JsExport}; separate from `import_mapping` since imports != exports (#2464).
        self.js_export_bindings: dict[str, dict[str, JsExport]] = {}
        self.js_dynamic_imports: dict[str, dict[int, str | None]] = {}
        # Explicit-extension JS/TS targets (`./fmt.js`) that do not exist as files (must not fall back to `fmt/index`).
        self._js_missing_file_modules: set[str] = set()
        # Import site metadata per scope (#1522), plus owner/writer tracking so re-parses retract only owned entries.
        self._import_sites: dict[str, dict[str, PropertyDict]] = {}
        self._import_site_owners: dict[str, set[tuple[str, str]]] = {}
        self._import_site_writers: dict[tuple[str, str], str] = {}
        self._inferred_module_imports: dict[str, set[str]] = {}
        self._csharp_module_namespaces: dict[str, dict[str, set[str]]] = {}
        self._csharp_module_identifiers: dict[str, frozenset[str]] = {}
        # Recovered `using` maps for unchanged C# files.
        self._csharp_recovered_usings: dict[str, dict[str, str]] = {}
        # Scala package scans, written imports, block-local maps, resolved project edges, and package index (#2450).
        self._scala_scans: dict[str, ScalaPackageScan] = {}
        self._scala_imports: dict[str, list[ScalaImportBinding]] = {}
        self._scala_block_imports: dict[str, list[ScalaBlockImports]] = {}
        self._scala_resolved_edges: set[tuple[str, str]] = set()
        self._scala_requeue: set[str] = set()
        self._scala_import_members: dict[str, dict[str, str]] = {}
        self._scala_package_index = ScalaPackageIndex(modules={}, owners={})
        # Rust filesystem/manifest caches (cleared per run by `reset_rust_path_caches`, #1007).
        self._rust_dir_listing: dict[str, frozenset[str]] = {}
        self._rust_entry_mod_decls: dict[
            tuple[str, ...], dict[str, RustEntryDecls]
        ] = {}
        # Ordinary Rust module `mod` decls + base dir; kept apart from crate entry candidates (#1065).
        self._rust_module_mod_decls: dict[
            tuple[tuple[str, ...], bool, bool],
            tuple[RustEntryDecls, list[str]] | None,
        ] = {}
        # Lazy `#[path]` target qn -> declaring module for `super::` climbs (#1083).
        self._rust_redirect_parents: dict[str, str] | None = None
        # Explicit Cargo target paths and auto-discovery flags per package dir.
        self._rust_explicit_targets: dict[tuple[str, ...], frozenset[str]] = {}
        self._rust_auto_build_flags: dict[tuple[str, ...], bool] = {}
        self._rust_auto_discovery_flags: dict[tuple[str, ...], dict[str, bool]] = {}
        # Lazy workspace crate map and per-package dependency closures/members (#1033).
        self._rust_workspace_crates: (
            dict[str, tuple[tuple[str, ...], tuple[str, ...], str]] | None
        ) = None
        self._rust_pkg_deps: dict[
            tuple[str, ...], dict[str, tuple[str, ...] | None]
        ] = {}
        self._rust_dep_closures: dict[
            tuple[str, ...], frozenset[tuple[str, ...]] | None
        ] = {}
        self._rust_qn_packages: dict[str, tuple[str, ...] | None] = {}
        self._rust_dep_members: dict[tuple[str, ...], dict[str, tuple[str, ...]]] = {}
        self._rust_member_packages: dict[str, tuple[str, ...]] | None = None
        # Inline-mod scope keys and impl self-type paths tracked per declaring file for re-parse drops (#2595).
        self._rust_inline_scope_keys: dict[str, set[str]] = {}
        self.rust_impl_self_paths: dict[str, set[str]] = {}
        self.rust_impl_trait_paths: dict[str, str] = {}
        self.rust_borrowed_trait_args: set[str] = set()
        # The type parameters of each impl on an array or a tuple.
        self.rust_impl_parameters: dict[str, frozenset[str]] = {}
        self._rust_impl_self_path_keys: dict[str, set[str]] = {}
        # Queued Rust fn-body uses (bool=weak mod-level fan-out) until fn qns register.
        self._rust_pending_fn_scope_uses: dict[
            str, list[tuple[int, int, dict[str, str], bool]]
        ] = {}
        # Rust fn-body uses keyed by registered fn qn (separate from `import_mapping`: `mod x` != `fn x`).
        self.rust_fn_scope_imports: dict[str, dict[str, str]] = {}
        # Weak mod-level uses fanned out to functions in impure inline mods (consulted after locals).
        self.rust_fn_scope_mod_imports: dict[str, dict[str, str]] = {}
        # Rust nested-block function items by byte span and their qns (keeps external lookups out, #1026, #1061).
        self.rust_block_items: dict[str, list[tuple[int, int, dict[str, str]]]] = {}
        self.rust_block_item_qns: set[str] = set()
        # Dart prefix shadow spans, aliased imports, bare/export directives, parts, and exposed libraries (#2033, #2482, #3286).
        self.dart_prefix_shadows: dict[str, dict[str, list[tuple[int, int]]]] = {}
        self.dart_import_aliases: dict[str, dict[str, list[DartDirective]]] = {}
        self.dart_bare_imports: dict[str, list[DartDirective]] = {}
        self.dart_exports: dict[str, list[DartDirective]] = {}
        self.dart_part_of: dict[str, str] = {}
        self.dart_exposed_libraries: dict[str, list[str]] = {}
        # Rust const/static block uses, span-gated against nested mod/fn/item boundaries.
        self.rust_block_scope_imports: dict[
            str,
            list[
                tuple[
                    int,
                    int,
                    dict[str, str],
                    list[tuple[int, int]],
                    list[tuple[int, int]],
                    list[tuple[int, int, dict[str, tuple[int, int]]]],
                ]
            ],
        ] = {}
        self._rust_fn_scope_keys: dict[str, set[str]] = {}
        # Rust `use path::{self}` module-namespace bindings per scope qn (#1054).
        self.rust_self_module_imports: dict[str, dict[str, str]] = {}
        # Non-`pub` Rust module uses -> visible subtree root (blocks wider glob re-exports, #2542).
        self.rust_restricted_use_names: dict[str, dict[str, str]] = {}
        self._rust_restricted_use_keys: dict[str, set[str]] = {}
        # Non-`pub` Rust `mod` declarations -> visible subtree root (blocks wider glob imports).
        self.rust_restricted_mod_names: dict[str, dict[str, str]] = {}
        self._rust_restricted_mod_keys: dict[str, set[str]] = {}
        # Rust inline-mod arbitration state: pending, live registry (for watch mode), and pre-commit shadows.
        self._rust_pending_mod_scope_uses: dict[
            str, list[tuple[str, bool, dict[str, str]]]
        ] = {}
        self._rust_mod_scope_registry: dict[
            str, list[tuple[str, bool, dict[str, str]]]
        ] = {}
        self._rust_mod_scope_shadows: dict[str, list[tuple[str, str, str | None]]] = {}
        # C++20 module declarations (no IMPORTS edge) and `#include` target/shadow tracking (#1758, #2944).
        self._cpp_declaration_mappings: set[tuple[str, str]] = set()
        self._cpp_include_targets: set[tuple[str, str]] = set()
        self._cpp_shadowed_include_targets: set[tuple[str, str]] = set()
        # Python eager imports displaced by a later deferred import of the same name.
        self._python_displaced_eager_imports: dict[
            str, list[tuple[str, PropertyDict]]
        ] = {}
        # Python modules queued for deferred IMPORTS edge emission in this run.
        self._python_deferred_modules: set[str] = set()
        # Active during flush_deferred_import_edges: emitted runtime Python Module->Module edges.
        self._emitted_py_runtime_edges: (
            dict[str, set[tuple[str, str | None, str | None]]] | None
        ) = None
        self._cpp_shadowed_include_sites: dict[tuple[str, str], list[PropertyDict]] = {}
        # JS/TS side-effect imports and namespace re-exports have a site
        # but no local binding, so the import map cannot carry them.
        self._js_unbound_imports: dict[str, list[tuple[str, PropertyDict]]] = {}
        # Lazy Dart pubspec `name:` -> `lib/` qn map (#3278).
        self._dart_packages: dict[str, str] | None = None
        # PHP function/const imports, declared dotted namespaces, and folded FQCN class index (#1185, #3117).
        self.php_function_imports: dict[str, set[str]] = {}
        self.php_functions = PhpFunctions()
        self.php_names: dict[tuple[str, int, int], tuple[str, ...]] = {}
        self._php_edges: dict[str, list[DeferredImportEdge]] = {}
        # Local names from `use const`. Constants share the import map with
        # classes, but PHP keeps them in a different symbol table, so a
        # class lookup must ignore these (issue #3117 review).
        self.php_const_imports: dict[str, set[str]] = {}
        self.php_module_namespaces: dict[str, str] = {}
        self.php_class_index: dict[str, set[str]] = {}
        self.php_class_module: dict[str, str] = {}
        # JS/TS non-standard-scheme names (trie-eligible) vs external package names (never bind locally).
        self.js_ts_bare_imports: dict[str, set[str]] = {}
        self.js_ts_package_imports: dict[str, set[str]] = {}
        # JS/TS locals bound by property destructuring (`const { default: fn } =
        # require("./obj")`), so `.default` reads the property rather than an ES
        # default import of `export =`.
        self.js_member_imports: dict[str, set[str]] = {}
        self.dart_analyzer = DartBindings(repo_path, self.module_qn_to_file_path)
        self.scala_semanticdb = ScalaBindings(repo_path, self.module_qn_to_file_path)
        self.lua_lsp = LuaBindings(repo_path, self.module_qn_to_file_path)
        self.rust_scip = RustBindings()
        # The rules a JS/TS import resolves by, read from the tsconfig and
        # jsconfig files and from every package.json on first use, and again
        # after `reset_js_resolution_rules`: the watcher and the MCP server
        # hold one processor across runs, which an edit to those files must
        # reach. A project with no JS/TS reads none of them.
        self.ts_bindings = TsBindings(
            repo_path, project_name, self.module_qn_to_file_path
        )
        self._tsconfig_rules: TsconfigIndex | None = None
        self._tsconfig_extended: _ExtendedConfigs | None = None
        self._js_workspace_packages: list[tuple[str, Path]] | None = None
        # What each of those packages' package.json held when the map was
        # read (`JsWorkspace.manifests`).
        self._js_workspace_manifests: dict[Path, dict[str, JsonValue]] = {}
        # The package.json files there but unreadable when that map was read.
        self._js_workspace_unread: frozenset[str] = frozenset()
        self.stdlib_extractor = StdlibExtractor(
            function_registry, repo_path, project_name
        )

        repo_is_package = (repo_path / cs.INIT_PY).is_file()
        self._repo_is_package = repo_is_package

        # True for `proj/proj` layouts where absolute `proj.x` needs the project prefix twice.
        # `os.path.isdir` tolerates ENAMETOOLONG when project_name > 255 bytes (#3687).
        self._project_named_package = not repo_is_package and os.path.isdir(
            repo_path / project_name
        )

        # Python nested source roots (src-layout, monorepos, pyproject package-dir remaps).
        py_source_roots = discover_python_source_roots(repo_path)

        @lru_cache(maxsize=4096)
        def _map_py_source_root_cached(module_name: str) -> str | None:
            return resolve_via_source_roots(repo_path, py_source_roots, module_name)

        self._map_py_source_root = _map_py_source_root_cached

        # Go module directives -> directory map (also shared with the Rust Go engine).
        self.go_module_paths = discover_go_module_paths(repo_path)
        go_module_paths = self.go_module_paths

        @lru_cache(maxsize=4096)
        def _map_go_import_path_cached(import_path: str) -> str | None:
            return resolve_go_import_path(go_module_paths, import_path)

        self._map_go_import_path = _map_go_import_path_cached

        # A JS/TS monorepo imports its own packages by manifest NAME
        # (`@acme/sdk/admin`), which no relative-path arithmetic resolves, so
        # every first-party package.json name maps to its directory, the
        # same way go.mod module directives are mapped above (issue #945).
        @lru_cache(maxsize=4096)
        def _map_js_workspace_import_cached(
            import_path: str,
            require: bool = False,
            conditions: frozenset[str] = frozenset(),
        ) -> str | None:
            # Read first: reading the map reads what its manifests hold.
            packages = self.js_workspace_packages
            return resolve_js_workspace_import(
                packages,
                import_path,
                repo_path,
                require,
                conditions,
                self._js_workspace_manifests,
            )

        self._map_js_workspace_import = _map_js_workspace_import_cached

        @lru_cache(maxsize=4096)
        def _is_local_module_cached(module_name: str) -> bool:
            if repo_is_package:
                return module_name == project_name
            # Include `.pyi` stubs alongside `.py` (#2445).
            return (repo_path / module_name).is_dir() or any(
                (repo_path / f"{module_name}{ext}").is_file()
                for ext in cs.PY_EXTENSIONS
            )

        self._java_module_prefixes: dict[str, str] = {}
        # Annotation-processor roots (#1140); mutated via `set_java_generated_roots`.
        self.java_generated_roots: tuple[tuple[str, ...], ...] = ()

        @lru_cache(maxsize=4096)
        def _java_source_root_prefix_cached(import_path: str) -> str | None:
            return self._resolve_java_source_root_prefix(import_path)

        def _is_local_java_import_cached(import_path: str) -> bool:
            return _java_source_root_prefix_cached(import_path) is not None

        self._is_local_module_cached = _is_local_module_cached
        self._is_local_java_import_cached = _is_local_java_import_cached
        self._java_source_root_prefix_cached = _java_source_root_prefix_cached

        load_persistent_cache()

    def _resolve_java_source_root_prefix(self, import_path: str) -> str | None:
        # Probe full path + class-file ancestors (static/nested members) under each Java root (#1121, #3750).
        parts = import_path.split(cs.SEPARATOR_DOT)
        for root in (
            (),
            *cs.JAVA_MAVEN_SOURCE_ROOTS,
            *self.java_generated_roots,
        ):
            base = self.repo_path.joinpath(*root)
            if os.path.isdir(base.joinpath(*parts)) or any(
                is_regular_file(
                    base.joinpath(*parts[: end - 1], f"{parts[end - 1]}{cs.EXT_JAVA}")
                )
                for end in range(len(parts), 0, -1)
            ):
                return cs.SEPARATOR_DOT.join(root) + cs.SEPARATOR_DOT if root else ""
        # Nested modules are indexed by their complete targets. Avoid
        # probing every subproject for every external import (#3122).
        candidate = import_path
        while candidate:
            if prefix := self._java_module_prefixes.get(candidate):
                return prefix
            candidate = candidate.rpartition(cs.SEPARATOR_DOT)[0]
        return self._java_module_prefixes.get(
            f"{import_path}{cs.SEPARATOR_DOT}{cs.IMPORTED_NAME_WILDCARD}"
        )

    def __del__(self) -> None:
        try:
            save_persistent_cache()
        except Exception:  # noqa: S110 - a destructor must not raise
            pass

    def detached_copy(self) -> Self:
        """A copy whose import state can grow without this one's changing.

        It reads the same function registry and standard-library lookups as
        this processor, and has no ingestor, so nothing it parses reaches the
        graph.
        """
        shared = {
            id(self.function_registry): self.function_registry,
            id(self.stdlib_extractor): self.stdlib_extractor,
            id(self.ingestor): None,
        }
        return deepcopy(self, shared)

    @staticmethod
    def flush_stdlib_cache() -> None:
        flush_stdlib_cache()

    @staticmethod
    def clear_stdlib_cache() -> None:
        clear_stdlib_cache()

    @staticmethod
    def get_stdlib_cache_stats() -> StdlibCacheStats:
        return get_stdlib_cache_stats()

    def _clear_module_import_state(self, module_qn: str) -> None:
        """Drop everything a previous parse of this module recorded.

        Extracted from `parse_imports` to keep it under the cognitive
        complexity limit (S3776); the grouping is also the honest one, since
        these four writes share a single invariant: a re-parse must carry
        nothing the edited file no longer says.
        """
        self.import_mapping[module_qn] = {}
        self._js_unbound_imports.pop(module_qn, None)
        self._lean_private_imports.pop(module_qn, None)
        # Re-recorded once the Scala parse completes; a parse that fails
        # midway must not leave the previous imports to be restored.
        self._scala_imports.pop(module_qn, None)
        self._scala_block_imports.pop(module_qn, None)
        self.csharp_static_imports.pop(module_qn, None)
        self.csharp_global_static_imports.pop(module_qn, None)
        self.csharp_global_usings.pop(module_qn, None)
        self.java_static_imports.pop(module_qn, None)
        self._drop_julia_scope_bindings(module_qn)
        # Cleared with the mapping it shadows: these entries ADD edges, so a
        # stale one would resurrect an include the edited file has removed
        # (issue #1758).
        self._cpp_shadowed_include_targets = {
            entry
            for entry in self._cpp_shadowed_include_targets
            if entry[0] != module_qn
        }
        self._cpp_shadowed_include_sites = {
            entry: site
            for entry, site in self._cpp_shadowed_include_sites.items()
            if entry[0] != module_qn
        }
        # Cleared here too, now that the shadowed sweep READS it. These
        # entries SUPPRESS edges, so a stale one is the opposite hazard: a
        # re-parse that removes an `export module X;` used to leave an
        # exemption that only ever matched the declaration binding it came
        # from -- already gone, so inert. The sweep matches on the resolved
        # qn instead, so the same stale entry can now suppress a real
        # include's edge (#1758 review).
        self._cpp_declaration_mappings = {
            entry for entry in self._cpp_declaration_mappings if entry[0] != module_qn
        }
        self._cpp_include_targets = {
            entry for entry in self._cpp_include_targets if entry[0] != module_qn
        }
        # Re-derived from the export statements the re-parse finds.
        self.js_export_bindings.pop(module_qn, None)
        self.js_dynamic_imports.pop(module_qn, None)
        # The Dart prefix maps share the same invariant. Both are written
        # only when the file HAS prefixed imports, so removing the last one
        # left the previous parse's entries in place: a stale alias kept
        # resolving a name the file no longer binds, and a stale shadow span
        # kept suppressing a fold at a line that had moved (Copilot,
        # PR #2040).
        self.dart_prefix_shadows.pop(module_qn, None)
        self.dart_import_aliases.pop(module_qn, None)
        self.lua_lsp.drop_module(module_qn)
        self.scala_semanticdb.drop_module(module_qn)
        self.dart_analyzer.drop_module(module_qn)
        self.dart_bare_imports.pop(module_qn, None)
        self.dart_exports.pop(module_qn, None)
        # Keyed by the part but written by its LIBRARY's parse: the library's
        # re-parse drops the links it wrote, and the part's keeps them, as
        # the library still names it.
        self.dart_part_of = {
            part: library
            for part, library in self.dart_part_of.items()
            if library != module_qn
        }
        self.dart_exposed_libraries.pop(module_qn, None)
        self._retract_import_sites(module_qn)

    def _drop_julia_scope_bindings(self, module_qn: str) -> None:
        """Take back what this module's nested Julia `module`s bound.

        A nested `module` keys its bindings under its own qn, which the parse
        recorded; they go with the record, or a re-parse that drops the nested
        module, or the file's deletion, left its map behind. Exactly the
        recorded keys, never a prefix sweep, and not one that is a file
        module's own qn (`a/A.jl` beside `a.jl`'s `module A`): that map is
        the other file's parse output. A key two files' nested modules share
        (`module B; module C` in `a.jl`, `module C` in `a/B.jl`) is rebuilt
        from the bindings the other files recorded, which no re-parse of
        theirs writes again (#3787 review).
        """
        self._rebuild_julia_scope_keys(self._julia_scope_bindings.pop(module_qn, {}))

    def _rebuild_julia_scope_keys(self, keys: Iterable[str]) -> None:
        """Rebuild each nested-scope key no file module owns."""
        for key in keys:
            if key not in self.module_qn_to_file_path:
                self._restore_julia_scope_key(key)

    def _restore_julia_scope_key(self, key: str) -> None:
        """Rebuild an unowned map key from the nested `module` bindings the
        files still parsed record under it, or drop it when none do.

        Also the deleted file module's own key: `a.jl`'s `module B` writes
        under `a/B.jl`'s qn, held back while that file owns the map, and
        takes it once the file goes. The writers merge in walk order, so a
        name two of them bind keeps the binding of the one a fresh index
        parses last, whichever this updater parsed last (#3787 review)."""
        writers = sorted(
            (
                writer
                for writer, scopes in self._julia_scope_bindings.items()
                if key in scopes
            ),
            key=self._julia_writer_position,
        )
        if kept := {
            local_name: target
            for writer in writers
            for local_name, target in self._julia_scope_bindings[writer][key].items()
        }:
            self.import_mapping[key] = kept
        else:
            self.import_mapping.pop(key, None)

    def _julia_writer_position(
        self, writer_qn: str
    ) -> tuple[tuple[str, ...], str, str]:
        """Where a fresh index parses the file `writer_qn` names, by its path;
        the qn breaks a tie."""
        path = self.module_qn_to_file_path.get(writer_qn)
        rel_path = "" if path is None else path.as_posix()
        if path is not None and path.is_relative_to(self.repo_path):
            rel_path = cached_relative_path(path, self.repo_path).as_posix()
        return (*walk_position(rel_path), writer_qn)

    def _clear_module_side_tables(self, module_qn: str) -> None:
        """Drop the rest of what a previous parse of this module recorded.

        Kept apart from `_clear_module_import_state`, which `parse_imports`
        calls first, for the cognitive complexity limit (S3776). Both run
        before a re-parse writes the module again, and both before a deleted
        module's keys go (`drop_module_import_state`), so a table added to
        either is dropped with a deleted module too.
        """
        # A watch-mode re-parse must not carry references the edited file no
        # longer makes (issue #1347).
        self._inferred_module_imports.pop(module_qn, None)
        # A re-parsed module that no longer directly exports one function
        # must not leave the stale whole-module alias mapping behind.
        self.lua_member_aliases.pop(module_qn, None)
        self.lua_returned_tables.pop(module_qn, None)
        prefix = f"{module_qn}{cs.SEPARATOR_DOT}"
        for key in [k for k in self.lua_factory_delegates if k.startswith(prefix)]:
            del self.lua_factory_delegates[key]
        self.lua_table_parents.pop(module_qn, None)
        self.commonjs_direct_exports.pop(module_qn, None)
        self.esm_default_exports.pop(module_qn, None)
        # Reset per-module PHP use-function state too, so a re-index that drops a
        # `use function` import does not leave a stale exemption behind.
        self.php_function_imports.pop(module_qn, None)
        self._php_edges.pop(module_qn, None)
        self.php_const_imports.pop(module_qn, None)
        # A re-index that removes or edits the `namespace` declaration must not
        # leave the old namespace bound to this module.
        self.php_module_namespaces.pop(module_qn, None)
        # The class index is filled as classes are ingested, which is after
        # this clear. Drop the previous parse of this module first or a
        # renamed class keeps answering `App\\Old::m`.
        self.drop_php_classes_for_module(module_qn)
        self.js_ts_bare_imports.pop(module_qn, None)
        self.js_ts_package_imports.pop(module_qn, None)
        self.js_member_imports.pop(module_qn, None)
        # A re-parse that drops a fallback import must not leave the binding
        # it removed standing beside the one that remains.
        self.python_import_rebinds.pop(module_qn, None)
        self.python_module_all.pop(module_qn, None)
        self.python_binding_order.pop(module_qn, None)
        self.python_runtime_exports.pop(module_qn, None)
        self.python_runtime_export_states.pop(module_qn, None)
        self._python_deferred_modules.discard(module_qn)
        # A re-parse re-derives these from the current source, so the previous
        # run's specifiers must not survive: an import the edit removed, or one
        # whose target now exists, would otherwise keep nominating this file
        # for ever (issue #1714).
        self.unresolved_specifiers.pop(module_qn, None)
        self.unresolved_references.pop(module_qn, None)

    def declares_cpp_module(self, module_qn: str, target: str) -> bool:
        """Whether the file's binding to `target` is its own `module X;`
        declaration alone, which includes nothing: a global module fragment's
        `#include "foo.h"` before `export module foo;` still includes it."""
        return (module_qn, target) in self._cpp_declaration_mappings and (
            module_qn,
            target,
        ) not in self._cpp_include_targets

    def displaced_include_targets(self) -> dict[str, frozenset[str]]:
        """The headers each file includes under a local name a later include
        took over (#1758), by including module.

        The mapping holds one binding per local name, so these are the rest
        of what a file includes: `a/util.h` and `b/util.h` both bind `util`,
        and both are compiled into the file (Greptile, PR #2593).
        """
        displaced: dict[str, set[str]] = {}
        for module_qn, target in self._cpp_shadowed_include_targets:
            if not self.declares_cpp_module(module_qn, target):
                displaced.setdefault(module_qn, set()).add(target)
        return {module: frozenset(targets) for module, targets in displaced.items()}

    def _record_deferred_python_module(
        self, module_qn: str, language: cs.SupportedLanguage
    ) -> None:
        if language == cs.SupportedLanguage.PYTHON:
            self._python_deferred_modules.add(module_qn)

    def _defer_module_import_edges(
        self,
        module_qn: str,
        language: cs.SupportedLanguage,
        plain_imports: Sequence[DeferredImportEdge],
    ) -> None:
        """Queue this module's IMPORTS edges for the post-parse flush.

        They come from the mapping's own bindings, the imports that bind no
        name, and the bindings a later import or include displaced.
        """
        self._record_deferred_python_module(module_qn, language)
        # Hold the edges back: an internal target is only real if some file
        # yields that module qn, known only after every file is parsed
        # (flush_deferred_import_edges).
        if language == cs.SupportedLanguage.PHP:
            # Multiple namespace blocks can import the same alias. The
            # module-wide simple-name map holds only the last occurrence.
            self._deferred_import_edges.extend(self._php_edges.pop(module_qn, ()))
            return
        # A plain Python import loads its written path but binds only the
        # package. Its site already has an edge, even if another statement
        # has since taken the name. Skip only those exact site records.
        self._deferred_import_edges.extend(plain_imports)
        recorded = {id(edge.site) for edge in plain_imports if edge.site is not None}
        # Nested Julia `module` bindings are keyed under `module_qn.scope`,
        # but the IMPORTS edge stays on the file module (#652). Read from
        # the bindings this parse recorded, not the shared map: a key can
        # hold another file's bindings too (`module C` in `a.jl` and in
        # `a/B.jl`), or be a file module's map that holds none of these
        # (`a.jl`'s `module B` beside `a/B.jl`), and the explicit record
        # keeps a sibling FILE module whose qn is a prefix (`proj.a.b`
        # beside `proj.a`) out.
        scoped = self._julia_scope_bindings.get(module_qn, {})
        for bindings in (self.import_mapping.get(module_qn, {}), *scoped.values()):
            self._defer_bound_import_edges(module_qn, language, bindings, recorded)
        for full_name, site in self._python_displaced_eager_imports.pop(module_qn, ()):
            if id(site) not in recorded:
                self._defer_import_edge(module_qn, language, full_name, site)
        # The map above only carries imports with a local binding.
        for target, site in self._js_unbound_imports.get(module_qn, ()):
            self._defer_import_edge(module_qn, language, target, site)
        self._defer_shadowed_include_edges(module_qn, language)

    def _defer_import_edge(
        self,
        module_qn: str,
        language: cs.SupportedLanguage,
        full_name: str,
        site: PropertyDict | None,
    ) -> None:
        self._deferred_import_edges.append(
            DeferredImportEdge(
                module_qn=module_qn,
                full_name=full_name,
                language=language,
                site=site,
            )
        )

    def _defer_bound_import_edges(
        self,
        module_qn: str,
        language: cs.SupportedLanguage,
        bindings: Mapping[str, str],
        recorded: set[int],
    ) -> None:
        """Queue the edge of each import the bindings hold, but those whose
        site is in `recorded`."""
        sites = self._import_sites.get(module_qn, {})
        for local_name, full_name in bindings.items():
            site = sites.get(local_name)
            if (
                (recorded and id(site) in recorded)
                or self.declares_cpp_module(module_qn, full_name)
                # The unrepresentable-#[path] sentinel names no module;
                # never let it become a phantom IMPORTS edge (#1082).
                or full_name == cs.RUST_UNRESOLVABLE_QN
            ):
                continue
            self._defer_import_edge(module_qn, language, full_name, site)

    def _defer_shadowed_include_edges(
        self, module_qn: str, language: cs.SupportedLanguage
    ) -> None:
        # Includes whose local binding a later include took over: the
        # file includes them, so they keep their edge even though the
        # map no longer names them (issue #1758), at the site each had
        # before it lost the name.
        for module_key, shadowed in self._cpp_shadowed_include_targets:
            # The displaced binding can be one `export module X;`
            # wrote, not an include: re-emitting it here would
            # rebuild the self-import the loop over the bindings filters
            # out, which `test_cpp_module_declarations_emit_no_
            # self_import` forbids (#1758 review).
            if module_key != module_qn or self.declares_cpp_module(module_qn, shadowed):
                continue
            sites = self._cpp_shadowed_include_sites.get((module_qn, shadowed))
            for site in sites or [None]:
                self._defer_import_edge(module_qn, language, shadowed, site)

    def php_paths(self, module: str, node: Node) -> tuple[tuple[str, ...], ...]:
        if not self.php_names:
            return ()
        from .php.class_names import name_token

        row, column = name_token(node).start_point
        return tuple(
            tuple(path.split(cs.SEPARATOR_DOT))
            for path in self.php_names.get((module, row + 1, column), ())
        )

    def register_php_class(
        self,
        namespace: str | None,
        class_name: str,
        class_qn: str,
        module_qn: str,
    ) -> None:
        # Anonymous classes are positional and have no FQCN a string or a
        # `use` alias can name. A namespaced class is keyed by its declared
        # namespace plus its simple name; a global one by the simple name
        # alone, which is what `'Resolver::m'` means (the global class, not
        # the current namespace).
        if not class_name or class_name.startswith(cs.PREFIX_ANONYMOUS):
            return
        simple = class_name.rsplit("\\", 1)[-1].rsplit(cs.SEPARATOR_DOT, 1)[-1]
        if not simple or simple.startswith(cs.PREFIX_ANONYMOUS):
            return
        from .call_resolver import _php_fold

        dotted = f"{namespace}.{simple}" if namespace else simple
        self.php_class_index.setdefault(_php_fold(dotted), set()).add(class_qn)
        self.php_class_module[class_qn] = module_qn

    def _php_classes_of(self, module_qn: str) -> list[tuple[str, str]]:
        """(index key, class qn) for each class `module_qn` registered."""
        return [
            (key, class_qn)
            for key, class_qns in self.php_class_index.items()
            for class_qn in class_qns
            if self.php_class_module.get(class_qn) == module_qn
        ]

    def drop_php_classes_for_module(self, module_qn: str) -> None:
        # Only this module's classes. The qualified names were copied out
        # first: updating a set while iterating it raises RuntimeError, and
        # `parse_imports` turns that into a failed re-parse.
        owned = [
            class_qn
            for class_qn, owner in self.php_class_module.items()
            if owner == module_qn
        ]
        if not owned:
            return
        for class_qn in owned:
            del self.php_class_module[class_qn]
        owned_set = set(owned)
        empty: list[str] = []
        for key, class_qns in self.php_class_index.items():
            class_qns.difference_update(owned_set)
            if not class_qns:
                empty.append(key)
        for key in empty:
            del self.php_class_index[key]

    def _scan_before_imports(
        self, root_node: Node, module_qn: str, language: cs.SupportedLanguage
    ) -> None:
        """What the file's import statements are read against."""
        if language == cs.SupportedLanguage.CSHARP:
            self._csharp_recovered_usings.pop(module_qn, None)
            self._csharp_module_namespaces[module_qn] = self._collect_csharp_namespaces(
                root_node
            )
            self._csharp_module_identifiers[module_qn] = (
                self._collect_csharp_identifiers(root_node)
            )
        elif language == cs.SupportedLanguage.SCALA:
            self._scala_scans[module_qn] = scan_scala_packages(root_node)
        elif language == cs.SupportedLanguage.PYTHON and (
            (exported := _python_dunder_all(root_node)) is not None
        ):
            self.python_module_all[module_qn] = exported

    def _parse_systemverilog_imports(
        self, captures: dict, module_qn: str, root_node: Node, parser: Parser
    ) -> Sequence[DeferredImportEdge]:
        path = self.module_qn_to_file_path.get(module_qn)
        if path is None:
            return ()
        return self.systemverilog.record(
            module_qn,
            cached_relative_path(path, self.repo_path).as_posix(),
            root_node,
            captures.get(cs.CAPTURE_IMPORT, ()),
            parser,
        )

    def _parse_lua_file(self, captures: dict, module_qn: str, root_node: Node) -> None:
        self._parse_lua_imports(captures, module_qn)
        self._record_lua_aliases(root_node, module_qn)
        if parents := lua_utils.table_parents(root_node):
            self.lua_table_parents[module_qn] = parents
        if table := lua_utils.returned_table_name(root_node):
            self.lua_returned_tables[module_qn] = table

    def parse_imports(
        self,
        root_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        pre_captures: dict | None = None,
        *,
        defer_edges: bool = True,
    ) -> None:
        if language not in queries:
            return
        imports_query = queries[language]["imports"]
        if not imports_query:
            return

        lang_config = queries[language]["config"]

        self._clear_module_import_state(module_qn)
        self._clear_module_side_tables(module_qn)
        self._scan_before_imports(root_node, module_qn, language)

        try:
            if pre_captures is not None:
                captures = pre_captures
            else:
                cursor = get_query_cursor(imports_query)
                captures = sorted_captures(cursor, root_node)

            plain_imports: Sequence[DeferredImportEdge] = ()
            match language:
                case cs.SupportedLanguage.PYTHON:
                    plain_imports = self._parse_python_imports(
                        captures, module_qn, root_node
                    )
                case (
                    cs.SupportedLanguage.JS
                    | cs.SupportedLanguage.TS
                    | cs.SupportedLanguage.TSX
                ):
                    self._parse_js_ts_imports(captures, module_qn, root_node)
                    self._parse_js_side_effect_calls(
                        root_node, module_qn, get_js_ts_language_obj(language, queries)
                    )
                case cs.SupportedLanguage.JAVA:
                    self._parse_java_imports(captures, module_qn)
                case cs.SupportedLanguage.RUST:
                    self._parse_rust_imports(
                        captures,
                        module_qn,
                        root_node,
                        Parser(queries[language][cs.QUERY_LANGUAGE]),
                    )
                case cs.SupportedLanguage.GO:
                    self._parse_go_imports(captures, module_qn)
                # C shares the include grammar and the resolver: without its
                # own arm here a `.c` file's `#include "foo.h"` never reached
                # the import map, so it emitted no IMPORTS edge while a `.h`
                # including the same header (parsed as C++) did (issue #1654).
                case cs.SupportedLanguage.CPP | cs.SupportedLanguage.C:
                    self._parse_cpp_imports(captures, module_qn)
                case cs.SupportedLanguage.LUA:
                    self._parse_lua_file(captures, module_qn, root_node)
                case cs.SupportedLanguage.JULIA:
                    self._parse_julia_imports(captures, module_qn)
                case cs.SupportedLanguage.SYSTEMVERILOG:
                    plain_imports = self._parse_systemverilog_imports(
                        captures, module_qn, root_node, queries[language]["parser"]
                    )
                case cs.SupportedLanguage.LEAN:
                    self._parse_lean_imports(captures, module_qn)
                case cs.SupportedLanguage.PHP:
                    if defer_edges:
                        self.php_functions.drop(module_qn)
                    self._parse_php_imports(captures, module_qn, root_node)
                case cs.SupportedLanguage.CSHARP:
                    self._parse_csharp_imports(captures, module_qn)
                case cs.SupportedLanguage.DART:
                    self._parse_dart_imports(captures, module_qn, root_node)
                case cs.SupportedLanguage.SCALA:
                    self._parse_scala_imports(captures, module_qn)
                case _:
                    self._parse_generic_imports(captures, lang_config)

            logger.debug(
                "Parsed {count} imports in {module}",
                count=len(self.import_mapping[module_qn]),
                module=module_qn,
            )

            if self.ingestor and defer_edges:
                self._defer_module_import_edges(module_qn, language, plain_imports)
        except Exception as e:
            logger.warning(
                "Failed to parse imports in {module}: {error}",
                module=module_qn,
                error=e,
            )

    def _retract_import_sites(self, module_qn: str) -> None:
        # A re-parse must not keep the sub-scope site entries the previous
        # parse of this file wrote under other scope keys (issue #1522).
        for scope_qn, name in self._import_site_owners.pop(module_qn, ()):
            if self._import_site_writers.get((scope_qn, name)) != module_qn:
                # Another file wrote the live entry since; it is theirs.
                continue
            self._import_site_writers.pop((scope_qn, name), None)
            scope_sites = self._import_sites.get(scope_qn)
            if scope_sites is None:
                continue
            scope_sites.pop(name, None)
            if not scope_sites:
                del self._import_sites[scope_qn]
        # The file's own scope key may also hold entries an inline module of
        # ANOTHER file wrote (a file-backed `a/b/mod.rs` and an inline `mod b`
        # in `a.rs` share `p.src.a.b`): keep those, drop only this file's.
        own = self._import_sites.get(module_qn, {})
        mine = [
            name
            for name in own
            if self._import_site_writers.get((module_qn, name), module_qn) == module_qn
        ]
        for name in mine:
            del own[name]
            self._import_site_writers.pop((module_qn, name), None)
        self._import_sites[module_qn] = own

    def _record_import_site(
        self,
        scope_qn: str,
        local_name: str,
        node: Node | None,
        imported_name: str | None = None,
        owner_qn: str | None = None,
    ) -> PropertyDict | None:
        """Remember where an import binding was written (issue #1522).

        `node` is the import statement (for a grouped Go block, the spec line)
        whose span the IMPORTS edge will carry. Sentinel keys (`*pkg`
        wildcards, Go `.pkg` dot-imports) bind no name and record no alias.
        `owner_qn` names the FILE module when `scope_qn` is one of its
        sub-scopes, so the file's re-parse retracts the entry.
        """
        if node is None:
            return None
        if owner_qn is not None and owner_qn != scope_qn:
            self._import_site_owners.setdefault(owner_qn, set()).add(
                (scope_qn, local_name)
            )
        # A file-level record is written by the scope's own file.
        self._import_site_writers[(scope_qn, local_name)] = (
            owner_qn if owner_qn is not None else scope_qn
        )
        site = _import_site_props(node, local_name, imported_name)
        self._import_sites.setdefault(scope_qn, {})[local_name] = site
        return site

    @property
    def deferred_import_edges(self) -> list[DeferredImportEdge]:
        """The IMPORTS edges held for the flush, the list itself, which the
        Go engine's gate puts Go's entries into in place of what pass 2
        queued (go_engine.GoFactsGate). The flush starts a new one."""
        return self._deferred_import_edges

    def defer_import_edge(
        self,
        module_qn: str,
        full_name: str,
        language: cs.SupportedLanguage,
        site: PropertyDict | None = None,
    ) -> None:
        # Entry point for import shapes discovered outside parse_imports (the
        # CommonJS destructuring fallback); every IMPORTS edge goes through the same
        # deferred verification.
        if full_name == cs.RUST_UNRESOLVABLE_QN:
            # The sentinel names a module the qn scheme cannot key (an
            # unrepresentable #[path] target): it has no referent, so it must
            # never become a phantom ExternalModule IMPORTS edge (issue #1082).
            return
        self._deferred_import_edges.append(
            DeferredImportEdge(
                module_qn=module_qn, full_name=full_name, language=language, site=site
            )
        )

    _CSHARP_TYPE_DECLARATIONS = (
        cs.TS_CSHARP_CLASS_DECLARATION,
        cs.TS_CSHARP_STRUCT_DECLARATION,
        cs.TS_CSHARP_RECORD_DECLARATION,
        cs.TS_CSHARP_INTERFACE_DECLARATION,
        cs.TS_CSHARP_ENUM_DECLARATION,
        cs.TS_CSHARP_DELEGATE_DECLARATION,
    )

    def _csharp_declared_type_names(self, container: Node) -> set[str]:
        names: set[str] = set()
        for child in container.named_children:
            if child.type not in self._CSHARP_TYPE_DECLARATIONS:
                continue
            name_node = child.child_by_field_name(cs.TS_CSHARP_FIELD_NAME)
            if name_node is not None and (name := safe_decode_with_fallback(name_node)):
                names.add(name)
        return names

    def _walk_csharp_namespaces(
        self, container: Node, prefix: str, found: dict[str, set[str]]
    ) -> None:
        for child in container.named_children:
            if child.type not in (
                cs.TS_CSHARP_NAMESPACE_DECLARATION,
                cs.TS_CSHARP_FILE_SCOPED_NAMESPACE_DECLARATION,
            ):
                continue
            name_node = child.child_by_field_name(cs.TS_CSHARP_FIELD_NAME)
            if name_node is None or not (name := safe_decode_with_fallback(name_node)):
                continue
            full = f"{prefix}{cs.SEPARATOR_DOT}{name}" if prefix else name
            if child.type == cs.TS_CSHARP_FILE_SCOPED_NAMESPACE_DECLARATION:
                found.setdefault(full, set()).update(
                    self._csharp_declared_type_names(container)
                )
                continue
            body = child.child_by_field_name(cs.FIELD_BODY)
            if body is None:
                found.setdefault(full, set())
                continue
            found.setdefault(full, set()).update(self._csharp_declared_type_names(body))
            self._walk_csharp_namespaces(body, full, found)

    def _collect_csharp_namespaces(self, root_node: Node) -> dict[str, set[str]]:
        # Namespaces appear only at the top level and inside namespace bodies,
        # so the walk prunes into nothing else; nesting composes dotted names.
        # Each namespace carries the TYPE NAMES it declares in this file: the
        # name-level evidence that pins a type-only `using` to the module.
        found: dict[str, set[str]] = {}
        self._walk_csharp_namespaces(root_node, "", found)
        return found

    @staticmethod
    def _csharp_field_of(node: Node) -> str | None:
        parent = node.parent
        if parent is None:
            return None
        for index, child in enumerate(parent.children):
            if child.id == node.id:
                return parent.field_name_for_child(index)
        return None

    def _collect_csharp_identifiers(self, root_node: Node) -> frozenset[str]:
        # Three tiers of identifier occurrences: TYPE-POSITION mentions are
        # definitive references (a namesake property, `Widget Widget`, is
        # idiomatic C# and must keep its evidence); NAME-POSITION identifiers
        # declare rather than reference; everything else is a plain mention
        # whose spelling is withdrawn when the file also declares it, because
        # such a mention binds to the local declaration.
        type_positions: set[str] = set()
        mentions: set[str] = set()
        declared: set[str] = set()
        stack = [root_node]
        while stack:
            node = stack.pop()
            stack.extend(node.children)
            if node.type != cs.TS_CSHARP_IDENTIFIER:
                continue
            text = safe_decode_text(node)
            if not text:
                continue
            field = self._csharp_field_of(node)
            parent_type = node.parent.type if node.parent is not None else None
            if field == cs.TS_CSHARP_FIELD_TYPE or parent_type in (
                cs.TS_CSHARP_BASE_LIST,
                cs.TS_CSHARP_TYPE_ARGUMENT_LIST,
            ):
                type_positions.add(text)
            elif field == cs.TS_CSHARP_FIELD_NAME:
                declared.add(text)
            else:
                mentions.add(text)
        return frozenset(type_positions | (mentions - declared))

    def drop_module_import_state(self, module_qn: str) -> None:
        """Retract a deleted module's import state, its keys with it.

        A re-parse empties these and writes them again. A deleted module is
        never parsed again, so whatever its last parse wrote stayed for the
        rest of a reused updater's life (the watcher's, the MCP server's):
        its import map, which the project index writes as an `imports` line
        that a fresh index of the same tree, or the Rust engine reading every
        file again, does not have, and its import sites, its PHP classes and
        its Scala package scan with it (issue #3787).
        """
        self._clear_module_import_state(module_qn)
        self._clear_module_side_tables(module_qn)
        self._restore_julia_scope_key(module_qn)
        # The file's own scope key keeps what an inline module of another file
        # wrote under it (`_retract_import_sites`), and goes when nothing does.
        if not self._import_sites.get(module_qn):
            self._import_sites.pop(module_qn, None)
        self.conditional_imports.pop(module_qn, None)
        self._python_displaced_eager_imports.pop(module_qn, None)
        # A deleted C# file must stop declaring its namespaces and contributing
        # identifier evidence, or the requeue would rebuild edges a clean
        # rebuild of the same tree never emits (issue #1347).
        self._csharp_module_namespaces.pop(module_qn, None)
        self._csharp_module_identifiers.pop(module_qn, None)
        self._csharp_recovered_usings.pop(module_qn, None)
        self._scala_scans.pop(module_qn, None)
        self._scala_resolved_edges = {
            pair for pair in self._scala_resolved_edges if pair[0] != module_qn
        }

    def csharp_declared_namespaces(self, module_qn: str) -> Collection[str] | None:
        """The namespaces a C# file declares its types in (none for the
        global namespace); None when the file was not scanned."""
        declared = self._csharp_module_namespaces.get(module_qn)
        return None if declared is None else declared.keys()

    def drop_cpp_module_import_state(self, module_qn: str) -> None:
        """Retract a deleted C/C++ module and the include maps built over it."""
        self.drop_module_import_state(module_qn)
        self._cpp_module_qn_map = None
        self._cpp_qn_to_rel.clear()
        self._cpp_headers_by_name = None
        self._cpp_angle_headers.clear()

    def requeue_csharp_import_edges(self) -> None:
        """Re-queue every parsed C# module's using entries for a fresh flush.

        A watched edit to a PROVIDER file deletes and recreates its Module
        node, severing edges from unchanged importers, whose deferred entries
        were consumed by an earlier flush. The persistent import mapping still
        holds their using directives, and re-emission is idempotent MERGEs
        (issue #1347).
        """
        for module_qn in self._csharp_module_namespaces:
            for imported_path in self.import_mapping.get(module_qn, {}).values():
                self.defer_import_edge(
                    module_qn, imported_path, cs.SupportedLanguage.CSHARP
                )

    def _csharp_namespace_modules(
        self, known_module_qns: set[str]
    ) -> dict[str, dict[str, set[str]]]:
        # namespace -> {declaring module qn -> type names it declares there}.
        # C# namespaces need not mirror directory names, so path-based
        # guessing cannot answer "is this internal"; the per-file scans can.
        namespace_modules: dict[str, dict[str, set[str]]] = {}
        for module_qn, namespaces in self._csharp_module_namespaces.items():
            if module_qn not in known_module_qns:
                continue
            for namespace, declared_types in namespaces.items():
                namespace_modules.setdefault(namespace, {})[module_qn] = declared_types
        return namespace_modules

    def recover_unparsed_csharp_state(self, known_module_paths: dict[str, str]) -> None:
        """Rebuild the per-file C# scans for modules this run did not parse.

        An incremental run re-parses only CHANGED files, so an unchanged
        file's declared namespaces, identifiers and `global using static`
        directives are recovered here from a targeted parse of its source.
        Run before Pass 3: a global static import in an unchanged file scopes
        the bare calls of every re-parsed one (CodeRabbit, PR #2036).
        """
        self._recover_unparsed_csharp_namespaces(known_module_paths)

    def restore_unparsed_imports(
        self,
        root_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        function_locations: Mapping[FunctionSpanKey, FunctionLocation],
    ) -> None:
        """Rebuild the import state of a module this run did not parse.

        A re-parsed file types `from pkg import Client` by following the
        re-export through `pkg`'s own import map, and an incremental run
        parses only CHANGED files, so an unchanged `pkg` had no map and the
        receiver fell to a name-only guess (issue #2559). The module's IMPORTS
        edges are still in the graph, so none are queued for the flush.
        """
        # `parse_imports` drops the module's PHP classes for the class ingest
        # that follows a re-parse. Only imports are read here, so the classes
        # the run read back from the graph would stay dropped and a re-parsed
        # file's `[Resolver::class, 'm']` would bind nothing (PR #3652 review).
        php_classes = (
            self._php_classes_of(module_qn)
            if language == cs.SupportedLanguage.PHP
            else []
        )
        self.parse_imports(root_node, module_qn, language, queries, defer_edges=False)
        for key, class_qn in php_classes:
            self.php_class_index.setdefault(key, set()).add(class_qn)
            self.php_class_module[class_qn] = module_qn
        if language == cs.SupportedLanguage.RUST:
            # The tail a parsed Rust file gets from the definition pass: body
            # `use`s key on their functions' registered qns, and inline-mod
            # maps wait for the flush-time arbitration like every file's.
            self.finalise_rust_function_scope_uses(module_qn, function_locations)
            self.retract_rust_mod_scope_uses(module_qn)

    def _recover_unparsed_csharp_namespaces(
        self, known_module_paths: dict[str, str]
    ) -> None:
        pending = [
            (module_qn, path)
            for module_qn, path in known_module_paths.items()
            if module_qn not in self._csharp_module_namespaces
            and str(path).endswith(cs.EXT_CS)
        ]
        if not pending:
            return
        from ..parser_loader import load_parsers

        parsers, _queries = load_parsers()
        if cs.SupportedLanguage.CSHARP not in parsers:
            return
        parser = parsers[cs.SupportedLanguage.CSHARP]
        for module_qn, path in pending:
            try:
                source = Path(path).read_bytes()
            except OSError:
                self._csharp_module_namespaces[module_qn] = {}
                self._csharp_module_identifiers[module_qn] = frozenset()
                continue
            # Parsed as the indexer parses it: a UTF-16 file's raw bytes read
            # as no declarations at all (#3153 review).
            tree = parser.parse(
                grammar_bytes(source, cs.SupportedLanguage.CSHARP, Path(path))
            )
            self._csharp_module_namespaces[module_qn] = self._collect_csharp_namespaces(
                tree.root_node
            )
            self._csharp_module_identifiers[module_qn] = (
                self._collect_csharp_identifiers(tree.root_node)
            )
            self._csharp_recovered_usings[module_qn] = self._collect_csharp_usings(
                tree.root_node
            )
            self._collect_csharp_global_static_imports(tree.root_node, module_qn)

    def _collect_csharp_usings(self, root: Node) -> dict[str, str]:
        # Each `using` a file writes, keyed as `_parse_csharp_imports` keys
        # a parsed file's in `import_mapping`: its alias, or its path's last
        # segment.
        usings: dict[str, str] = {}
        pending = [root]
        while pending:
            node = pending.pop()
            if node.type != cs.TS_CSHARP_USING_DIRECTIVE:
                pending.extend(
                    child
                    for child in node.children
                    if child.type == cs.TS_CSHARP_USING_DIRECTIVE
                    or child.type in cs.CSHARP_USING_HOLDERS
                )
                continue
            parsed = self._csharp_using_target(node)
            if parsed is None:
                continue
            imported_path, alias_node = parsed
            local_name = (
                safe_decode_with_fallback(alias_node)
                if alias_node is not None and alias_node.text
                else imported_path.split(cs.SEPARATOR_DOT)[-1]
            )
            usings[local_name] = imported_path
        return usings

    def csharp_usings(self, module_qn: str) -> Mapping[str, str]:
        """A C# file's `using`s by local name: as its parse recorded them,
        or, for a file this run did not parse, as its source writes them."""
        return self.import_mapping.get(module_qn) or self._csharp_recovered_usings.get(
            module_qn, {}
        )

    def _emit_csharp_internal_imports(
        self,
        entry: DeferredImportEdge,
        declaring: dict[str, set[str]],
        known_module_qns: set[str],
    ) -> int:
        """IMPORTS edges for a `using` of a namespace declared in the repo.

        A `using` names a NAMESPACE. When indexed modules declare it, the edge
        lands on the specific modules this file actually uses: either a
        resolved call/reference/inherit crossed into the module, or the file
        mentions a type name the module declares under that namespace. A
        namespace-keyed ExternalModule would be a dead end no edge ever
        connects to the defining files (issue #1347).
        """
        if self.ingestor is None:
            return 0
        inferred = self._inferred_module_imports.get(entry.module_qn, set())
        # Names the importer DECLARES itself are not evidence: an unqualified
        # mention binds to the local type, not the imported namespace's.
        own_types: set[str] = set()
        for own_declared in self._csharp_module_namespaces.get(
            entry.module_qn, {}
        ).values():
            own_types.update(own_declared)
        used = (
            self._csharp_module_identifiers.get(entry.module_qn, frozenset())
            - own_types
        )
        targets = {
            target
            for target, declared_types in declaring.items()
            if target != entry.module_qn
            and (target in inferred or not used.isdisjoint(declared_types))
        }
        emitted = 0
        for target_module_qn in sorted(targets):
            if target_module_qn not in known_module_qns:
                continue
            self._emit_import_edge(entry, cs.NodeLabel.MODULE, target_module_qn)
            emitted += 1
        return emitted

    def _emit_import_edge(
        self, entry: DeferredImportEdge, target_label: str, target_qn: str
    ) -> None:
        if self.ingestor is None:
            return
        from_spec = (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, entry.module_qn)
        to_spec = (target_label, cs.KEY_QUALIFIED_NAME, target_qn)
        if entry.site:
            self.ingestor.ensure_relationship_batch(
                from_spec, cs.RelationshipType.IMPORTS, to_spec, properties=entry.site
            )
        else:
            self.ingestor.ensure_relationship_batch(
                from_spec, cs.RelationshipType.IMPORTS, to_spec
            )
        self._record_emitted_py_runtime_edge(entry, target_label, target_qn)

    def _record_emitted_py_runtime_edge(
        self, entry: DeferredImportEdge, target_label: str, target_qn: str
    ) -> None:
        if (
            self._emitted_py_runtime_edges is None
            or entry.language != cs.SupportedLanguage.PYTHON
            or target_label != cs.NodeLabel.MODULE
        ):
            return
        site = entry.site or {}
        if site.get(cs.KEY_IMPORT_SCOPE) is not None:
            return
        raw_alias = site.get(cs.KEY_ALIAS)
        raw_imported = site.get(cs.KEY_IMPORTED_NAME)
        alias = raw_alias if isinstance(raw_alias, str) and raw_alias else None
        imported = (
            raw_imported if isinstance(raw_imported, str) and raw_imported else None
        )
        self._emitted_py_runtime_edges.setdefault(entry.module_qn, set()).add(
            (target_qn, alias, imported)
        )

    def _emit_python_shadowed_reexports(
        self,
        deferred_py_modules: set[str],
        emitted_edges: Mapping[str, set[tuple[str, str | None, str | None]]],
        known_module_paths: dict[str, str],
        verify_tables: tuple[
            dict[str, list[str]],
            StemSiblingModules,
            tuple[dict[str, list[str]], dict[str, list[tuple[str, list[str]]]]],
        ],
    ) -> None:
        if self.ingestor is None or not deferred_py_modules:
            return
        for module_qn in sorted(deferred_py_modules):
            state = self.python_runtime_export_states.get(module_qn)
            bindings = (
                state.all_target_bindings()
                if state is not None
                else list(self.python_runtime_exports.get(module_qn, {}).items())
            )
            if not bindings:
                continue
            covered = emitted_edges.get(module_qn, set())
            extra = self._uncovered_python_runtime_deps(
                module_qn, bindings, covered, known_module_paths, verify_tables
            )
            if extra:
                self.ingestor.ensure_node_batch(
                    cs.NodeLabel.MODULE,
                    {
                        cs.KEY_QUALIFIED_NAME: module_qn,
                        cs.KEY_PYTHON_RUNTIME_REEXPORTS: sorted(extra),
                    },
                )

    def _uncovered_python_runtime_deps(
        self,
        module_qn: str,
        bindings: Sequence[tuple[str, str]],
        covered: set[tuple[str, str | None, str | None]],
        known_module_paths: dict[str, str],
        verify_tables: tuple[
            dict[str, list[str]],
            StemSiblingModules,
            tuple[dict[str, list[str]], dict[str, list[tuple[str, list[str]]]]],
        ],
    ) -> set[str]:
        extra: set[str] = set()
        for key, target in bindings:
            if not target:
                continue
            for target_mod, alias, imported_name in self._resolve_python_runtime_deps(
                key, target, known_module_paths, verify_tables
            ):
                if (
                    target_mod == module_qn
                    or (target_mod, alias, imported_name) in covered
                ):
                    continue
                extra.add(f"{alias or ''}|{imported_name or ''}|{target_mod}")
        return extra

    def _resolve_python_runtime_deps(
        self,
        key: str,
        target: str,
        known_module_paths: dict[str, str],
        verify_tables: tuple[
            dict[str, list[str]],
            StemSiblingModules,
            tuple[dict[str, list[str]], dict[str, list[tuple[str, list[str]]]]],
        ],
    ) -> list[tuple[str, str | None, str | None]]:
        module_aliases, siblings, suffix_index = verify_tables
        if key.startswith(cs.GLOB_ALL):
            target_mod = self._verify_internal_import_target(
                target,
                known_module_paths,
                module_aliases,
                cs.SupportedLanguage.PYTHON,
                siblings,
                suffix_index,
            )
            return (
                [(target_mod, None, cs.IMPORTED_NAME_WILDCARD)]
                if target_mod is not None
                else []
            )
        deps: list[tuple[str, str | None, str | None]] = []
        if direct := self._verify_internal_import_target(
            target,
            known_module_paths,
            module_aliases,
            cs.SupportedLanguage.PYTHON,
            siblings,
            suffix_index,
        ):
            deps.append((direct, key, None))
        # Even when `pkg.name` verifies as a submodule (`pkg/name.py`),
        # `from .pkg import name` binds `pkg.__init__`'s attribute first, so
        # preserve `(parent_mod, key, member)` as an invalidation dependency too.
        parent, sep, member = target.rpartition(cs.SEPARATOR_DOT)
        if sep and (
            parent_mod := self._verify_internal_import_target(
                parent,
                known_module_paths,
                module_aliases,
                cs.SupportedLanguage.PYTHON,
                siblings,
                suffix_index,
            )
        ):
            deps.append((parent_mod, key, member))
        return deps

    def record_resolved_cross_module_use(
        self, importing_module_qn: str, target_module_qn: str
    ) -> None:
        """Remember that a resolved call/reference/inherit crossed modules.

        A C# `using` names a NAMESPACE, not a file, so the import edge can
        only be pinned to real Module nodes by observing which modules the
        importing file actually resolved entities from (issue #1347).
        """
        if importing_module_qn == target_module_qn:
            return
        self._inferred_module_imports.setdefault(importing_module_qn, set()).add(
            target_module_qn
        )

    def set_java_generated_roots(self, roots: list[tuple[str, ...]]) -> None:
        # The probe closure reads the attribute late-bound, but its lru cache
        # may hold pre-discovery misses; clear so generated imports resolve.
        self.java_generated_roots = tuple(roots)
        self._java_source_root_prefix_cached.cache_clear()

    def _php_import_owner(self, entry: DeferredImportEdge) -> str | None:
        name = entry.full_name.lstrip(cs.SEPARATOR_DOT)
        if entry.php_kind == cs.NodeLabel.FUNCTION:
            return self.php_functions.module(name)
        if entry.php_kind == cs.NodeLabel.CLASS:
            from .php.class_names import ascii_fold

            owners = self.php_class_index.get(ascii_fold(name))
            if owners and len(owners) == 1:
                return self.php_class_module.get(next(iter(owners)))
        return None

    def flush_deferred_import_edges(self, known_module_paths: dict[str, str]) -> int:
        """Emit IMPORTS edges now that every file is parsed.

        An external target gets its ExternalModule node as before. An internal
        target must verify against the real module qns (with their file paths
        for language tie-breaking); a guess that resolves nowhere (a broken
        import, a directory with no index module, a crate path resolved from
        the wrong root) emits no edge, because the phantom endpoint is
        silently dropped by the database anyway.
        """
        # Rust sub-scope maps normally commit earlier (run() finalises
        # before the deferred inheritance pass reads them); flushing
        # drains any pendings a direct caller queued without that pass.
        self.finalise_rust_mod_scope_uses(known_module_paths)
        deferred_py_modules = set(self._python_deferred_modules)
        self._python_deferred_modules.clear()
        deferred = self._deferred_import_edges
        if not deferred or self.ingestor is None:
            return 0
        self._deferred_import_edges = []
        known_module_qns = set(known_module_paths)
        module_aliases = self._module_alias_map(known_module_qns)
        known = _KnownModules(
            known_module_paths,
            known_module_qns,
            module_aliases,
            self.stem_sibling_modules(known_module_paths),
            self._build_module_suffix_index(known_module_qns, module_aliases),
        )
        # namespace -> the indexed modules DECLARING it, from the per-file
        # scan done at parse time: C# namespaces need not mirror directory
        # names, so path-based guessing cannot answer "is this internal". An
        # incremental run only re-parses CHANGED files, so unchanged C#
        # modules recover their namespaces here from a targeted parse of
        # their source, or the internal detection would silently fail in
        # watch mode and resurrect the dead-end ExternalModule.
        self._recover_unparsed_csharp_namespaces(known_module_paths)
        csharp_namespace_modules = self._csharp_namespace_modules(known_module_qns)
        emitted_py_edges: dict[str, set[tuple[str, str | None, str | None]]] = {}
        self._emitted_py_runtime_edges = emitted_py_edges
        emitted = 0
        for entry in deferred:
            own = self._flush_by_language(entry, known, csharp_namespace_modules)
            emitted += (
                own
                if own is not None
                else self._flush_resolved_import(
                    entry, known.paths, known.aliases, known.siblings, known.suffixes
                )
            )
        self._emitted_py_runtime_edges = None
        self._emit_python_shadowed_reexports(
            deferred_py_modules,
            emitted_py_edges,
            known_module_paths,
            (known.aliases, known.siblings, known.suffixes),
        )
        return emitted

    def _flush_by_language(
        self,
        entry: DeferredImportEdge,
        known: _KnownModules,
        csharp_namespace_modules: Mapping[str, dict[str, set[str]]],
    ) -> int | None:
        """Emit an import whose language names its target itself: how many
        edges, or None to leave the entry to the resolver all of them share."""
        match entry.language:
            case cs.SupportedLanguage.PHP:
                return self._flush_php_import(entry, known.qns)
            case cs.SupportedLanguage.PYTHON:
                return self._flush_python_submodule_import(entry, known)
            case cs.SupportedLanguage.JULIA:
                return self._flush_julia_project_import(entry, known)
            case cs.SupportedLanguage.SYSTEMVERILOG:
                return self._flush_systemverilog_import(entry)
            case cs.SupportedLanguage.LEAN:
                return self._flush_lean_import(entry)
            case cs.SupportedLanguage.CSHARP:
                declaring = csharp_namespace_modules.get(entry.full_name)
                return (
                    self._emit_csharp_internal_imports(entry, declaring, known.qns)
                    if declaring
                    else None
                )
        if self._is_rust_project_import(entry):
            return self._flush_rust_project_import(
                entry, known.paths, known.aliases, known.siblings, known.suffixes
            )
        if self._is_scala_project_import(entry):
            return self._flush_scala_project_import(entry, known.qns)
        return None

    def _flush_php_import(
        self, entry: DeferredImportEdge, known_module_qns: set[str]
    ) -> int | None:
        if (owner := self._php_import_owner(entry)) and owner in known_module_qns:
            if owner == entry.module_qn:
                return 0
            self._emit_import_edge(entry, cs.NodeLabel.MODULE, owner)
            return 1
        # A global builtin imported without a namespace (strlen,
        # SplFileInfo) is not a module. Keep the alias for binding.
        is_builtin = (
            entry.php_kind is not None and cs.SEPARATOR_DOT not in entry.full_name
        )
        return 0 if is_builtin else None

    def _flush_python_submodule_import(
        self, entry: DeferredImportEdge, known: _KnownModules
    ) -> int | None:
        # `from pkg.transport import TTransport` is ambiguous in
        # Python: TTransport may be an item OR a submodule. The stdlib
        # extractor strips it as an item, anchoring the edge at the
        # package; when the FULL dotted name verifies as a real module,
        # the submodule is the true target.
        target = self._verify_internal_import_target(
            entry.full_name,
            known.paths,
            known.aliases,
            entry.language,
            known.siblings,
            known.suffixes,
        )
        if not target:
            return None
        self._emit_import_edge(entry, cs.NodeLabel.MODULE, target)
        return 1

    def _flush_julia_project_import(
        self, entry: DeferredImportEdge, known: _KnownModules
    ) -> int | None:
        # A Julia `using`/`import` target resolved to a file-based
        # project qn at parse time: verify it against the real module
        # qns, not the generic resolver (which would externalise the
        # bare project name).
        if not self._is_project_qn(entry.full_name):
            return None
        target = self._julia_project_target(entry, known)
        if target == entry.module_qn:
            # `using .SelfModule` inside the file's own module: a
            # self-import edge is meaningless.
            return 0
        if target is None:
            logger.debug(
                ls.IMP_DROPPED_PHANTOM_TARGET,
                from_module=entry.module_qn,
                to_module=entry.full_name,
            )
            return 0
        self._emit_import_edge(entry, cs.NodeLabel.MODULE, target)
        return 1

    def _julia_project_target(
        self, entry: DeferredImportEdge, known: _KnownModules
    ) -> str | None:
        candidate = entry.full_name
        importer_pkg = self._julia_nested_pkg_root(known.paths.get(entry.module_qn, ""))
        while True:
            target = self._verify_internal_import_target(
                candidate,
                known.paths,
                known.aliases,
                entry.language,
                suffix_index=known.suffixes,
            )
            if target is not None:
                target_pkg = self._julia_nested_pkg_root(known.paths.get(target, ""))
                # A target in ANOTHER nested package is unreachable
                # from here; one in the SAME nested package is a
                # normal sibling import (issue #1882 review).
                if target_pkg is None or target_pkg == importer_pkg:
                    return target
            trimmed = candidate.rsplit(cs.SEPARATOR_DOT, 1)[0]
            if trimmed in (candidate, self.project_name):
                return None
            candidate = trimmed

    def _flush_systemverilog_import(self, entry: DeferredImportEdge) -> int:
        target = self.systemverilog.import_target(entry.module_qn, entry.full_name)
        if target is None:
            return 0
        label, qualified = target
        if label == cs.NodeLabel.EXTERNAL_MODULE:
            self.ensure_external_module_node(qualified)
        self._emit_import_edge(entry, label, qualified)
        return 1

    def _is_scala_project_import(self, entry: DeferredImportEdge) -> bool:
        return (
            entry.language == cs.SupportedLanguage.SCALA
            and (entry.module_qn, entry.full_name) in self._scala_resolved_edges
        )

    def _flush_scala_project_import(
        self, entry: DeferredImportEdge, known_module_qns: set[str]
    ) -> int:
        # A path into the project's own packages lands on the module
        # declaring its member; never on an ExternalModule.
        if entry.full_name not in known_module_qns:
            return 0
        self._emit_import_edge(entry, cs.NodeLabel.MODULE, entry.full_name)
        return 1

    def _is_rust_project_import(self, entry: DeferredImportEdge) -> bool:
        return entry.language == cs.SupportedLanguage.RUST and self._is_project_qn(
            entry.full_name
        )

    def _rust_use_takes_file_slot(
        self,
        module_qn: str,
        name: str,
        resolved: str,
        use_node: Node,
        source_name: str,
    ) -> bool:
        """Settle a second file-level `use` of a bound name (issue #2462).

        Rust rejects two same-namespace imports of one name in one scope
        (E0252), so a second `use` brings in another namespace (thiserror's
        derive macro beside the crate's own `Error` type) or a cfg-exclusive
        twin; both are real imports. The map keeps one binding per name, and
        the module's IMPORTS edges are read from it alone, so the binding
        left out queues its own edge here instead of vanishing.
        """
        held = self.import_mapping.get(module_qn, {}).get(name)
        if held is None or held == resolved:
            return True
        if self._rust_held_use_keeps_slot(module_qn, name, held, resolved):
            self.defer_import_edge(
                module_qn,
                resolved,
                cs.SupportedLanguage.RUST,
                site=_import_site_props(use_node, name, source_name),
            )
            return False
        self.defer_import_edge(
            module_qn,
            held,
            cs.SupportedLanguage.RUST,
            site=self._import_sites.get(module_qn, {}).get(name),
        )
        return True

    def _rust_held_use_keeps_slot(
        self, module_qn: str, name: str, held: str, incoming: str
    ) -> bool:
        if self.rust_self_module_imports.get(module_qn, {}).get(name) == held:
            # A `{self}` module stays reachable through its own map, so it
            # yields the slot as before (issue #1054).
            return False
        # Name resolution only ever binds project items, which an external
        # crate's item (a derive macro) can never be: letting it take the
        # slot would just send the project binding's uses to a name-wide
        # fallback. Two bindings on the same side keep the later one.
        return self._is_project_qn(held) and not self._is_project_qn(incoming)

    def _is_project_qn(self, qn: str) -> bool:
        return qn == self.project_name or qn.startswith(
            f"{self.project_name}{cs.SEPARATOR_DOT}"
        )

    def _flush_rust_project_import(
        self,
        entry: DeferredImportEdge,
        known_module_paths: dict[str, str],
        module_aliases: dict[str, list[str]],
        siblings: StemSiblingModules,
        suffix_index: tuple[
            dict[str, list[str]], dict[str, list[tuple[str, list[str]]]]
        ]
        | None = None,
    ) -> int:
        # A crate::/super::/self:: use path was rewritten to a project
        # qn at parse time. The module target is the longest prefix
        # that verifies: the full path for a module import, minus the
        # item for item imports, further for enum variants and
        # associated items (use crate::color::Color::Red). Never
        # externalise a local path (the phantom ExternalModule would
        # orphan; issue #1007).
        candidate = entry.full_name
        target = None
        while True:
            target = self._verify_internal_import_target(
                candidate,
                known_module_paths,
                module_aliases,
                entry.language,
                siblings,
                suffix_index,
            )
            if target is not None:
                break
            trimmed = candidate.rsplit(cs.SEPARATOR_DOT, 1)[0]
            if trimmed in (candidate, self.project_name):
                break
            candidate = trimmed
        if target == entry.module_qn:
            # `use super::*` in an inline mod resolves to the file's
            # own module; a self-import edge is meaningless.
            return 0
        if target is None:
            logger.debug(
                ls.IMP_DROPPED_PHANTOM_TARGET,
                from_module=entry.module_qn,
                to_module=entry.full_name,
            )
            self.note_unresolved(entry.module_qn, entry.full_name)
            return 0
        self._emit_import_edge(entry, cs.NodeLabel.MODULE, target)
        return 1

    def _flush_resolved_import(
        self,
        entry: DeferredImportEdge,
        known_module_paths: dict[str, str],
        module_aliases: dict[str, list[str]],
        siblings: StemSiblingModules,
        suffix_index: tuple[
            dict[str, list[str]], dict[str, list[tuple[str, list[str]]]]
        ]
        | None = None,
    ) -> int:
        if self._flush_js_whole_package_import(entry):
            return 1
        module_path = self._resolve_module_path(
            entry.full_name, entry.language, known_module_paths, entry.site
        )
        target_label = self._module_label(module_path)
        if target_label == cs.NodeLabel.EXTERNAL_MODULE:
            # An external import target has no file pass to create its
            # node; without one here the IMPORTS edge MERGEs against
            # nothing and is silently dropped (issue #652).
            self.ensure_external_module_node(module_path)
        else:
            verified = self._verify_internal_import_target(
                module_path,
                known_module_paths,
                module_aliases,
                entry.language,
                siblings,
                suffix_index,
            )
            if verified is None and entry.language == cs.SupportedLanguage.PYTHON:
                # A package-anchored guess that names no sibling module is an
                # ABSOLUTE import in Python semantics (`import sys` inside a
                # package); re-resolve it as one.
                if absolute := self._python_absolute_fallback(
                    module_path, entry.module_qn
                ):
                    self.ensure_external_module_node(absolute)
                    target_label = cs.NodeLabel.EXTERNAL_MODULE
                    verified = absolute
            if verified is None:
                logger.debug(
                    ls.IMP_DROPPED_PHANTOM_TARGET,
                    from_module=entry.module_qn,
                    to_module=module_path,
                )
                self.note_unresolved(entry.module_qn, module_path)
                self.note_unresolved(entry.module_qn, entry.full_name)
                return 0
            module_path = verified
        if _is_js_whole_module_import(entry):
            # `export * from "./add"` in `math/index.ts` stores the module
            # `math.add`, which the resolution above reads as the name `add`
            # of the `math` barrel: the barrel itself (issue #2464). A
            # namespace import or whole-module `require` beside a directory's
            # `index.ts` or a same-named file read the same way, so
            # `import * as m from "./utils/math"` imported `utils.index`
            # (issue #2934).
            module_path = (
                self._verify_internal_import_target(
                    entry.full_name,
                    known_module_paths,
                    module_aliases,
                    entry.language,
                    siblings,
                    suffix_index,
                )
                or module_path
            )
        if module_path == entry.module_qn and entry.language in cs.JS_TS_LANGUAGES:
            # A module importing itself is no edge.
            return 0
        self._emit_import_edge(entry, target_label, module_path)
        logger.debug(
            "  Created IMPORTS relationship: {from_module} -> {to_module} (from {full_name})",
            from_module=entry.module_qn,
            to_module=module_path,
            full_name=entry.full_name,
        )
        return 1

    def _flush_js_whole_package_import(self, entry: DeferredImportEdge) -> bool:
        if not (
            _is_js_whole_module_import(entry)
            and self._module_label(entry.full_name) == cs.NodeLabel.EXTERNAL_MODULE
        ):
            return False
        # `import "@scope/pkg"`, `export * from "zone.js"`: the package
        # itself, every segment of its name. The resolution in
        # `_flush_resolved_import` reads the last one as an imported name
        # (`@scope`, `zone`), where `import x from` the same specifier
        # reaches the package.
        self.ensure_external_module_node(entry.full_name)
        self._emit_import_edge(entry, cs.NodeLabel.EXTERNAL_MODULE, entry.full_name)
        return True

    def stem_sibling_modules(
        self, module_paths: Mapping[str, Path | str]
    ) -> StemSiblingModules:
        """Each family's module on a stem whose files carry their extension.

        A module qn that is its path-derived name plus its own extension was
        suffixed by the disambiguator, and importers of its language still
        write the bare name. Where one family has several such files (`util.js`
        and `util.ts` beside `util.py`), the one the in-family rule would have
        named bare is taken: an implementation over a declaration, then the
        first in walk order.
        """
        found: list[tuple[tuple[bool, str], str, LanguageFamily, str]] = []
        for qn, raw_path in module_paths.items():
            if not raw_path:
                continue
            path = Path(raw_path)
            language = get_language_for_extension(path.suffix)
            # Most modules carry no extension segment; skip them before paying
            # for the path arithmetic below.
            if language is None or not qn.endswith(module_extension(path.name)):
                continue
            try:
                rel = path.relative_to(self.repo_path)
            except ValueError:
                continue
            base = base_module_qn(rel, self.project_name)
            if qn == own_extension_module_qn(base, path.name):
                rank = (declaration_extension(path.name) is not None, rel.as_posix())
                found.append((rank, base, language_family(language), qn))
        siblings: StemSiblingModules = {}
        for _rank, base, family, qn in sorted(found, key=lambda item: item[0]):
            siblings.setdefault(base, {}).setdefault(family, qn)
        return siblings

    def _own_language_target(
        self,
        name: str,
        family: LanguageFamily,
        module_paths: Mapping[str, Path | str],
        siblings: StemSiblingModules,
        *,
        names_module: bool = False,
    ) -> str:
        """`name` re-rooted on its stem's module of the importer's family.

        The longest prefix that names a module the importer can reach decides,
        and keeps the name as written: a name under a real submodule
        (`proj.util.sub.f`) therefore stays put. A stem whose module is missing
        or in another family is swapped for the family's own sibling, or for
        its own directory index (`pkg/index.js` beside `pkg.py`). A name that
        only modules of other families hold reaches nothing (issue #2756).

        `names_module` says the name is an import's source, never a member of
        one: `./util/helper` is then the directory, whatever `util.js` exports.
        """
        parts = name.split(cs.SEPARATOR_DOT)
        blocked = False
        through_index: str | None = None
        for end in range(len(parts), 1, -1):
            prefix = cs.SEPARATOR_DOT.join(parts[:end])
            holder = module_paths.get(prefix)
            if holder is not None and self._reachable_module(holder, family):
                # A directory with an index, met on the way here, is the
                # target of an import's source. Any other name may be what
                # this module exports or re-exports: `helper` of `util.js`
                # beside `util/helper/index.js`.
                return (names_module and through_index) or name
            rest = name[len(prefix) :]
            if own := siblings.get(prefix, {}).get(family):
                return f"{own}{rest}"
            # Not final: `util/helper.py` beside a `util.js` that exports
            # `helper` holds the full name, and the shorter prefix reaches.
            blocked = blocked or holder is not None
            # Held back for the same reason: the shorter prefix may be a
            # module that defines this very name.
            if through_index is None and (
                index := self._own_language_index(
                    prefix, family, module_paths, siblings, bare=blocked
                )
            ):
                through_index = f"{index}{rest}"
        if through_index is not None:
            return through_index
        return cs.IMPORT_TARGET_UNREACHABLE if blocked else name

    def _own_language_index(
        self,
        directory_qn: str,
        family: LanguageFamily,
        module_paths: Mapping[str, Path | str],
        siblings: StemSiblingModules,
        *,
        bare: bool,
    ) -> str | None:
        """The index module of the importer's family in `directory_qn`.

        An index whose stem is shared across families carries its extension
        (`pkg/index.js` beside `pkg/index.py`) and no alias names it. A `bare`
        one is only asked for where a module of another family holds the name
        as written; everywhere else the alias map already leads to it.
        """
        for stem in sorted(cs.MODULE_INDEX_FILE_STEMS):
            index = f"{directory_qn}{cs.SEPARATOR_DOT}{stem}"
            own = siblings.get(index, {}).get(family) or (index if bare else None)
            path = module_paths.get(own) if own else None
            if (
                path
                and self._reachable_module(path, family)
                # `pkg/init.js` is no entry point of `pkg`: each language
                # has its own index stem.
                and cs.DIRECTORY_MODULE_STEM_BY_EXT.get(Path(path).suffix, stem) == stem
            ):
                return own
        return None

    @staticmethod
    def _reachable_module(path: Path | str, family: LanguageFamily) -> bool:
        # A module with no file (an inline Rust `mod`, a rehydrated qn) or of
        # an unknown language is given the benefit of the doubt.
        if not path:
            return True
        language = get_language_for_extension(Path(path).suffix)
        return language is None or language in family

    def point_imports_at_own_language_siblings(
        self, module_paths: Mapping[str, Path]
    ) -> None:
        """Re-point imports of a stem shared across languages.

        `util.py` beside `util.js` leaves no `proj.util` module (each carries
        its extension, issue #2586), yet `from util import helper` and
        `require('./util')` both record the bare name. Each import lands on the
        file of its own language family, the only one its import system can
        reach, so CALLS and the edges resolved through the map follow it.
        """
        siblings = self.stem_sibling_modules(module_paths)
        for importer in self.import_mapping:
            self.point_module_imports_at_own_language_siblings(
                importer, module_paths, siblings
            )

    def point_module_imports_at_own_language_siblings(
        self,
        importer: str,
        module_paths: Mapping[str, Path],
        siblings: StemSiblingModules,
    ) -> None:
        """`point_imports_at_own_language_siblings` for one importer's map."""
        mapping = self.import_mapping.get(importer)
        importer_path = module_paths.get(importer)
        if not mapping or importer_path is None:
            return
        language = get_language_for_extension(importer_path.suffix)
        if language is None:
            return
        family = language_family(language)
        sites = self._import_sites.get(importer, {})
        for local_name, full_name in mapping.items():
            target = self._repoint_single_import_target(
                full_name,
                sites.get(local_name),
                language,
                module_paths,
                siblings,
            )
            if target != full_name:
                mapping[local_name] = target
        if language == cs.SupportedLanguage.PYTHON:
            self._repoint_python_runtime_exports(
                importer, family, module_paths, siblings
            )

    def _repoint_single_import_target(
        self,
        full_name: str,
        site: PropertyDict | None,
        language: cs.SupportedLanguage,
        module_paths: Mapping[str, Path],
        siblings: StemSiblingModules,
    ) -> str:
        family = language_family(language)
        source, member = (
            _js_binding_source(full_name, site)
            if language in cs.JS_TS_LANGUAGES
            else (full_name, None)
        )
        if (
            language in cs.JS_TS_LANGUAGES
            and source in self._js_missing_file_modules
            and source not in module_paths
        ):
            return full_name
        if member is None:
            return self._own_language_target(full_name, family, module_paths, siblings)
        # The site says where the source module ends, so a member is
        # never read as a directory, nor a directory as a member.
        target = self._own_language_target(
            source, family, module_paths, siblings, names_module=True
        )
        if target not in (source, cs.IMPORT_TARGET_UNREACHABLE):
            return f"{target}{member}"
        return full_name if target == source else target

    def _repoint_python_runtime_exports(
        self,
        importer: str,
        family: LanguageFamily,
        module_paths: Mapping[str, Path],
        siblings: StemSiblingModules,
    ) -> None:
        if (state := self.python_runtime_export_states.get(importer)) is not None:
            repointed = state.repoint(
                lambda full_name: self._own_language_target(
                    full_name, family, module_paths, siblings
                )
            )
            self.python_runtime_export_states[importer] = repointed
            self.python_runtime_exports[importer] = repointed.flat_bindings()
            return
        runtime = self.python_runtime_exports.get(importer)
        if not runtime:
            return
        for local_name, full_name in runtime.items():
            if not full_name:
                continue
            target = self._own_language_target(
                full_name, family, module_paths, siblings
            )
            if target != full_name:
                runtime[local_name] = target

    def resolve_scala_project_imports(self, known_module_paths: dict[str, str]) -> None:
        """Point Scala imports of the project's own packages at its modules.

        A Scala import names a package path (`shop.Cart`), and the package
        lives wherever a `package shop` clause says, not in a directory: read
        raw, every first-party import became an ExternalModule and the names
        it bound resolved nowhere (issue #2450). Rebuilt from the written
        imports on every run, after every module is known and before the
        inheritance pass reads bases through the map.
        """
        importers = [qn for qn in self._scala_imports if qn in known_module_paths]
        # The edges queued by this run's parse were keyed by name, which two
        # package blocks can share, and left a block's imports out; they are
        # queued again per binding.
        requeue = self._scala_requeue if self.ingestor is not None else set()
        self._scala_requeue = set()
        self._scala_import_members = {}
        if not importers:
            return
        self._recover_unscanned_scala_modules(known_module_paths)
        index = scala_package_index(self._scala_scans, known_module_paths)
        self._scala_package_index = index
        self._deferred_import_edges = [
            entry
            for entry in self._deferred_import_edges
            if entry.module_qn not in requeue
            or entry.language != cs.SupportedLanguage.SCALA
        ]
        self._scala_resolved_edges = {
            pair for pair in self._scala_resolved_edges if pair[0] not in requeue
        }
        for importer in importers:
            self._rewrite_scala_imports(importer, index, importer in requeue)

    def _scala_companion_target(
        self, target: ScalaImportTarget, *, is_wildcard: bool
    ) -> ScalaImportTarget:
        # In Scala, member and wildcard imports (`import app.C.make`,
        # `import app.C.{make => factory}`, `import app.C._`) select from the
        # singleton object, never an instance of the companion class. When a
        # companion pair registers the object under `C$` (#3330), rewrite
        # container segments to their `$` scope (Greptile P1, #4075).
        member_qn = target.member_qn
        registry = self.function_registry
        if member_qn is None or registry is None or not target.declaring:
            return target
        owner_module = next(iter(target.declaring))
        prefix = f"{owner_module}{cs.SEPARATOR_DOT}"
        if not member_qn.startswith(prefix):
            return target
        segments = member_qn[len(prefix) :].split(cs.SEPARATOR_DOT)
        container_count = len(segments) if is_wildcard else len(segments) - 1
        if container_count <= 0:
            return target
        cur = owner_module
        for seg in segments[:container_count]:
            companion = f"{cur}{cs.SEPARATOR_DOT}{seg}{cs.SCALA_COMPANION_SUFFIX}"
            if registry.get(companion) == cs.NodeLabel.CLASS:
                cur = companion
            else:
                cur = f"{cur}{cs.SEPARATOR_DOT}{seg}"
        rewritten = cur if is_wildcard else f"{cur}{cs.SEPARATOR_DOT}{segments[-1]}"
        if rewritten == member_qn:
            return target
        return ScalaImportTarget(member_qn=rewritten, declaring=target.declaring)

    def _rewrite_scala_imports(
        self, importer: str, index: ScalaPackageIndex, requeue: bool
    ) -> None:
        scan = self._scala_scans.get(importer)
        file_mapping: dict[str, str] = {}
        block_mappings: dict[ScalaPackageBlock, dict[str, str]] = {}
        members: dict[str, str] = {}
        for binding in self._scala_imports[importer]:
            target = resolve_scala_import(binding.path, binding.enclosing, index)
            if target is not None and target.member_qn is not None:
                target = self._scala_companion_target(
                    target,
                    is_wildcard=binding.local_name.startswith(cs.SCALA_WILDCARD_PREFIX),
                )
            if binding.block is None:
                mapping = file_mapping
                if target is not None and target.member_qn is not None:
                    members[binding.path] = target.member_qn
            else:
                mapping = block_mappings.setdefault(binding.block, {})
            bind_scala_import(mapping, binding.local_name, binding.path, target)
            if requeue:
                self._requeue_scala_import_edges(importer, binding, target, scan)
        current = self.import_mapping.setdefault(importer, {})
        current.clear()
        current.update(file_mapping)
        self._scala_block_imports[importer] = [
            ScalaBlockImports(block, mapping)
            for block, mapping in block_mappings.items()
        ]
        if members:
            self._scala_import_members[importer] = members

    def _requeue_scala_import_edges(
        self,
        importer: str,
        binding: ScalaImportBinding,
        target: ScalaImportTarget | None,
        scan: ScalaPackageScan | None,
    ) -> None:
        if target is None:
            # Not the project's: the written path takes the external route.
            self._deferred_import_edges.append(
                DeferredImportEdge(
                    importer, binding.path, cs.SupportedLanguage.SCALA, binding.site
                )
            )
            return
        for module_qn in self._scala_edge_modules(importer, target, scan):
            self._scala_resolved_edges.add((importer, module_qn))
            self._deferred_import_edges.append(
                DeferredImportEdge(
                    importer, module_qn, cs.SupportedLanguage.SCALA, binding.site
                )
            )

    def scala_block_import(
        self, module_qn: str, name: str, position: int
    ) -> str | None:
        """What `name` is imported as by the package blocks around `position`.

        The innermost block binding it wins, an explicit import over a
        wildcard; None when no block around the position imports it, so the
        file-level imports answer. A class the importing block, or a block
        inside it, declares in this file binds tighter than the import, so
        that declaration answers instead.
        """
        scan = self._scala_scans.get(module_qn)
        blocks = {
            imports.block: imports.mapping
            for imports in self._scala_block_imports.get(module_qn, ())
        }
        if scan is None or not blocks:
            return None
        declared: str | None = None
        for block in scala_blocks_at(scan.blocks, position):
            declared = declared or self._scala_block_declared(
                module_qn, scan, block, name
            )
            if imported := self._scala_block_mapped(blocks.get(block, {}), name):
                return declared or imported
        return None

    def _scala_block_mapped(self, mapping: dict[str, str], name: str) -> str | None:
        if name in mapping:
            return mapping[name]
        return self._scala_wildcard_member(mapping, name)

    def _scala_block_declared(
        self,
        module_qn: str,
        scan: ScalaPackageScan,
        block: ScalaPackageBlock,
        name: str,
    ) -> str | None:
        # A member the block's own package declares in this file, which the
        # definition pass names under the module: package blocks add nothing.
        own = f"{module_qn}{cs.SEPARATOR_DOT}{name}"
        if (
            block.enclosing
            and name in scan.packages.get(block.enclosing[0], ())
            and self.function_registry is not None
            and own in self.function_registry
        ):
            return own
        return None

    def _scala_wildcard_member(self, mapping: dict[str, str], name: str) -> str | None:
        # The first wildcard import whose package or object declares `name`.
        for key, imported in mapping.items():
            if key.startswith(cs.SCALA_WILDCARD_PREFIX) and self._scala_declares(
                candidate := f"{imported}{cs.SEPARATOR_DOT}{name}"
            ):
                return candidate
        return None

    def _scala_declares(self, qn: str) -> bool:
        # An alias is no definition of its own, so no node has its name.
        return (
            self.function_registry is not None and qn in self.function_registry
        ) or any(self.scala_alias(qn, is_object=value) for value in (True, False))

    def scala_method_result(self, module_qn: str, method_qn: str) -> str | None:
        # Read the return annotation through the declaring package block's
        # imports, even when only the caller is being re-indexed.
        scan = self._scala_scans.get(module_qn)
        path = method_qn.removeprefix(f"{module_qn}{cs.SEPARATOR_DOT}")
        if scan is None or not (record := scan.method_results.get(path)):
            return None
        position, written = record
        return self.scala_type_qn(module_qn, written, position)

    def scala_type_qn(
        self, module_qn: str, written: str, position: int | None = None
    ) -> str | None:
        """The project qn a type name written in a Scala file names, if any.

        Looked up the way the compiler would, and no further: the imports of
        the package blocks around `position`, the file's imports, its own
        definitions, its packages' other files, then wildcard imports. A name
        none of them reaches is not the project's, however many classes
        elsewhere share it.
        """
        head, _, rest = written.partition(cs.SEPARATOR_DOT)
        if position is not None and (
            imported := self.scala_block_import(module_qn, head, position)
        ):
            return f"{imported}{cs.SEPARATOR_DOT}{rest}" if rest else imported
        enclosing = self._scala_enclosing_packages(module_qn, position)
        if rest:
            target = resolve_scala_import(written, enclosing, self._scala_package_index)
            if target is not None and target.member_qn is not None:
                target = self._scala_companion_target(target, is_wildcard=False)
            return target.member_qn if target is not None else None
        return self._scala_simple_type_qn(module_qn, written, enclosing)

    def _scala_enclosing_packages(
        self, module_qn: str, position: int | None
    ) -> tuple[str, ...]:
        # The packages of the innermost package block around `position`, or
        # the file's own when no block holds it.
        scan = self._scala_scans.get(module_qn)
        if scan is None:
            return ()
        if position is not None and (blocks := scala_blocks_at(scan.blocks, position)):
            return blocks[0].enclosing
        return scan.enclosing

    def _scala_simple_type_qn(
        self, module_qn: str, written: str, enclosing: tuple[str, ...]
    ) -> str | None:
        # An undotted name, past the package blocks: the file's imports, its
        # own definitions, its packages' other files, then wildcard imports.
        mapping = self.import_mapping.get(module_qn, {})
        if written in mapping:
            return mapping[written]
        registry = self.function_registry
        own = f"{module_qn}{cs.SEPARATOR_DOT}{written}"
        if registry is not None and own in registry:
            return own
        # A file with no package clause sees the other such files' definitions.
        for package in enclosing or ("",):
            if owner := scala_package_owner(
                package, written, self._scala_package_index
            ):
                return f"{owner}{cs.SEPARATOR_DOT}{written}"
        return self._scala_wildcard_member(mapping, written)

    def scala_alias(self, qn: str, *, is_object: bool) -> ScalaAlias | None:
        """What the member `qn` only gives another name to: `type Cart =
        impl.Cart`, or, for a name that selects an object, `val Cart =
        CartImpl`. The target is read where the alias is written."""
        module_qn = module_qn_for_entity(qn, self._scala_scans)
        if module_qn is None:
            return None
        key = qn[len(module_qn) + len(cs.SEPARATOR_DOT) :]
        if is_object:
            key += cs.SCALA_COMPANION_SUFFIX
        if (alias := self._scala_scans[module_qn].aliases.get(key)) is None:
            return None
        return ScalaAlias(module_qn, *alias)

    def scala_type_paths(
        self, module_qn: str, written: str, position: int | None
    ) -> list[str]:
        """The full names a type written in a Scala file may stand for, in the
        order the compiler tries them.

        For a type that no Scala file declares, whose package only its own
        file can tell. An import of the name's first part decides alone.
        """
        head, _, rest = written.partition(cs.SEPARATOR_DOT)
        scan = self._scala_scans.get(module_qn)
        around = (
            scala_blocks_at(scan.blocks, position)
            if scan is not None and position is not None
            else []
        )
        wildcards: list[str] = []
        for binding in self._scala_imports.get(module_qn, ()):
            if binding.block is not None and binding.block not in around:
                continue
            if binding.local_name == head:
                path = (
                    f"{binding.path}{cs.SEPARATOR_DOT}{rest}" if rest else binding.path
                )
                return scala_import_candidates(path, binding.enclosing)
            if binding.local_name.startswith(cs.SCALA_WILDCARD_PREFIX):
                wildcards += scala_import_candidates(
                    f"{binding.path}{cs.SEPARATOR_DOT}{written}", binding.enclosing
                )
        enclosing = self._scala_enclosing_packages(module_qn, position)
        paths = scala_import_candidates(written, enclosing)
        if enclosing and not rest:
            # A packaged file cannot name a class outside every package.
            paths.pop()
        return paths + wildcards

    def scala_base_qn(
        self, module_qn: str, child_qn: str, parent_qn: str, base_index: int
    ) -> str | None:
        """The project qn a Scala class's base names through its imports.

        The base was bound while the file was parsed, before any package was
        known to be the project's own: to its file-level import's written
        path, or by name alone when only a package block imports it. A base
        a block around the class imports resolves through that block, or to
        the class of that name the block declares in this file.
        """
        prefix = f"{module_qn}{cs.SEPARATOR_DOT}"
        scan = self._scala_scans.get(module_qn)
        site = (
            scan.class_bases.get(child_qn[len(prefix) :])
            if scan is not None and child_qn.startswith(prefix)
            else None
        )
        if site is not None and base_index < len(site.bases):
            written = site.bases[base_index]
            head, _, rest = written.partition(cs.SEPARATOR_DOT)
            last = written.rsplit(cs.SEPARATOR_DOT, 1)[-1]
            if parent_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1] == last and (
                imported := self.scala_block_import(module_qn, head, site.point)
            ):
                return f"{imported}{cs.SEPARATOR_DOT}{rest}" if rest else imported
        return self._scala_import_members.get(module_qn, {}).get(parent_qn)

    def _scala_edge_modules(
        self,
        importer: str,
        target: ScalaImportTarget,
        scan: ScalaPackageScan | None,
    ) -> tuple[str, ...]:
        if target.member_qn is not None:
            return tuple(qn for qn in target.declaring if qn != importer)
        # A package import pins only the modules whose names the file uses,
        # as a C# namespace `using` does (issue #1347); a name the file
        # declares itself binds to its own definition, so it is no evidence.
        used: frozenset[str] = frozenset()
        if scan is not None:
            own = {name for names in scan.packages.values() for name in names}
            used = scan.mentions - own
        return tuple(
            sorted(
                qn
                for qn, names in target.declaring.items()
                if qn != importer and not used.isdisjoint(names)
            )
        )

    def _recover_unscanned_scala_modules(
        self, known_module_paths: dict[str, str]
    ) -> None:
        # An incremental run parses only CHANGED files, and a module it did
        # not parse is known by qn alone: without its package clauses an
        # unchanged provider would turn its importers back into external
        # imports. Its file is found by the walk the indexer itself takes.
        pending = {
            qn: Path(path)
            for qn, path in known_module_paths.items()
            if qn not in self._scala_scans and path.endswith(cs.SCALA_EXTENSIONS)
        }
        pathless = {
            qn
            for qn, path in known_module_paths.items()
            if not path and qn not in self._scala_scans
        }
        if pathless:
            pending.update(self._scala_files_for(pathless))
            for qn in pathless - pending.keys():
                # Not a Scala file: remembered so later runs skip the walk.
                self._scala_scans[qn] = _EMPTY_SCALA_SCAN
        if not pending:
            return
        from ..parser_loader import load_parsers

        parsers, _queries = load_parsers()
        parser = parsers.get(cs.SupportedLanguage.SCALA)
        for qn, path in pending.items():
            try:
                source = path.read_bytes()
            except OSError:
                self._scala_scans[qn] = _EMPTY_SCALA_SCAN
                continue
            self._scala_scans[qn] = (
                scan_scala_packages(parser.parse(source).root_node)
                if parser is not None
                else _EMPTY_SCALA_SCAN
            )

    def _scala_files_for(self, module_qns: set[str]) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for _dirpath, fname, rel in walk_eligible_files(
            self.repo_path, self.exclude_paths, self.unignore_paths
        ):
            if not fname.endswith(cs.SCALA_EXTENSIONS):
                continue
            base = base_module_qn(Path(rel), self.project_name)
            # A stem shared with another file carries its extension.
            for qn in (base, own_extension_module_qn(base, fname)):
                if qn in module_qns:
                    found[qn] = self.repo_path / rel
        return found

    def _module_alias_map(self, known_module_qns: set[str]) -> dict[str, list[str]]:
        # A module reached through its container's name: pkg/__init__.py,
        # shared/index.js, utils/mod.rs. Importers write the container qn; the real
        # Module node lives at the index-file leaf. One directory can hold an
        # index per language (pkg/__init__.py beside pkg/index.js), and each
        # importer takes the one it can reach.
        aliases: dict[str, list[str]] = {}
        for qn in sorted(known_module_qns):
            base, _, leaf = qn.rpartition(cs.SEPARATOR_DOT)
            if base and leaf in cs.MODULE_INDEX_FILE_STEMS:
                aliases.setdefault(base, []).append(qn)
        return aliases

    def _python_absolute_fallback(self, module_path: str, module_qn: str) -> str | None:
        package_qn = module_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        prefix = f"{package_qn}{cs.SEPARATOR_DOT}"
        if not module_path.startswith(prefix):
            return None
        written = module_path[len(prefix) :]
        if not written:
            return None
        absolute = self.stdlib_extractor.extract_module_path(
            written, cs.SupportedLanguage.PYTHON
        )
        project_prefix = f"{self.project_name}{cs.SEPARATOR_DOT}"
        if not absolute or absolute.startswith(project_prefix):
            return None
        return absolute

    @staticmethod
    def _build_module_suffix_index(
        known_module_qns: set[str], module_aliases: dict[str, list[str]]
    ) -> tuple[dict[str, list[str]], dict[str, list[tuple[str, list[str]]]]]:
        # Group modules and aliases by last dot-segment so suffix verification
        # checks only matching tails instead of scanning every module per import
        # (issue #3823).
        known_by_tail: dict[str, list[str]] = {}
        for qn in known_module_qns:
            known_by_tail.setdefault(qn.rsplit(cs.SEPARATOR_DOT, 1)[-1], []).append(qn)
        aliases_by_tail: dict[str, list[tuple[str, list[str]]]] = {}
        for base, aliases in module_aliases.items():
            aliases_by_tail.setdefault(base.rsplit(cs.SEPARATOR_DOT, 1)[-1], []).append(
                (base, aliases)
            )
        return known_by_tail, aliases_by_tail

    def _verify_internal_import_target(
        self,
        module_path: str,
        known_module_paths: dict[str, str],
        module_aliases: dict[str, list[str]],
        language: cs.SupportedLanguage,
        siblings: StemSiblingModules | None = None,
        suffix_index: tuple[
            dict[str, list[str]], dict[str, list[tuple[str, list[str]]]]
        ]
        | None = None,
    ) -> str | None:
        family = language_family(language)

        def reachable(qn: str) -> bool:
            return self._reachable_module(known_module_paths.get(qn, ""), family)

        if (
            language in cs.JS_TS_LANGUAGES
            and module_path in self._js_missing_file_modules
            and module_path not in known_module_paths
        ):
            return None
        module_path = self._own_language_target(
            module_path, family, known_module_paths, siblings or {}, names_module=True
        )
        if module_path in known_module_paths:
            return module_path if reachable(module_path) else None
        if aliases := module_aliases.get(module_path):
            return next(filter(reachable, aliases), None)
        # A path resolved from the wrong root (`use crate::utils` written outside
        # src/) still names a unique real module; a whole-segment suffix match
        # recovers it. Ambiguity means no edge, not a guess.
        prefix = f"{self.project_name}{cs.SEPARATOR_DOT}"
        if not module_path.startswith(prefix):
            return None
        tail = module_path[len(prefix) :]
        if not tail:
            return None
        suffix = f"{cs.SEPARATOR_DOT}{tail}"
        if suffix_index is not None:
            last_seg = tail.rsplit(cs.SEPARATOR_DOT, 1)[-1]
            known_candidates: Iterable[str] = suffix_index[0].get(last_seg, ())
            alias_candidates: Iterable[tuple[str, list[str]]] = suffix_index[1].get(
                last_seg, ()
            )
        else:
            known_candidates = known_module_paths
            alias_candidates = module_aliases.items()
        matches = {
            qn for qn in known_candidates if qn.endswith(suffix) and reachable(qn)
        }
        matches.update(
            real
            for base, aliases in alias_candidates
            if base.endswith(suffix)
            for real in aliases
            if reachable(real)
        )
        if len(matches) > 1:
            # A polyglot repo can hold same-named modules in several
            # languages (thrift: src/protocol/__init__.py vs
            # src/ext/protocol.h); the importing language can only target
            # its own modules, so tie-break by file extension. Inline
            # modules (no file) stay eligible.
            matches = {
                qn
                for qn in matches
                if self._path_matches_language(known_module_paths.get(qn, ""), language)
            }
        if len(matches) == 1:
            return matches.pop()
        return None

    @staticmethod
    def _path_matches_language(path: str, language: cs.SupportedLanguage) -> bool:
        if not path:
            return True
        spec = LANGUAGE_SPECS.get(language)
        if spec is None:
            return True
        return path.endswith(tuple(spec.file_extensions))

    def _parse_python_imports(
        self, captures: dict, module_qn: str, root_node: Node | None = None
    ) -> list[DeferredImportEdge]:
        plain: list[DeferredImportEdge] = []
        all_imports = captures.get(cs.CAPTURE_IMPORT, []) + captures.get(
            cs.CAPTURE_IMPORT_FROM, []
        )
        self._python_displaced_eager_imports.pop(module_qn, None)
        guard_index = (
            _PythonTypingGuardIndex.from_imports(root_node, all_imports)
            if root_node is not None
            else None
        )
        imports_by_start: dict[tuple[int, int], list[tuple[str, str]]] = {}
        for import_node in all_imports:
            plain.extend(
                self._process_python_import_node(
                    import_node, module_qn, imports_by_start, guard_index
                )
            )
        self._set_python_runtime_exports(
            module_qn, root_node, imports_by_start, guard_index
        )
        self._record_python_binding_order(module_qn)
        return plain

    def _process_python_import_node(
        self,
        import_node: Node,
        module_qn: str,
        imports_by_start: dict[tuple[int, int], list[tuple[str, str]]],
        guard_index: _PythonTypingGuardIndex | None = None,
    ) -> list[DeferredImportEdge]:
        before = dict(self.import_mapping[module_qn])
        sites_before = dict(self._import_sites.get(module_qn, {}))
        scope = _python_import_scope(import_node, guard_index)
        plain: list[DeferredImportEdge] = []
        stmt_items: list[tuple[str, str]] = []
        self._active_py_stmt_imports = stmt_items
        try:
            if import_node.type == cs.TS_PY_IMPORT_STATEMENT:
                plain = self._handle_python_import_statement(
                    import_node, module_qn, scope
                )
            elif import_node.type == cs.TS_PY_IMPORT_FROM_STATEMENT:
                self._handle_python_import_from_statement(import_node, module_qn)
        finally:
            self._active_py_stmt_imports = None
        if _is_conditional_import_node(import_node):
            new_names = self.import_mapping[module_qn].keys() - before.keys()
            if new_names:
                self.conditional_imports.setdefault(module_qn, set()).update(new_names)
        if scope is not None:
            self._mark_import_scope(import_node, module_qn, scope)
        if stmt_items:
            start = (import_node.start_point[0] + 1, import_node.start_point[1])
            imports_by_start.setdefault(start, []).extend(stmt_items)
        self._keep_displaced_eager_import(module_qn, before, sites_before)
        self._record_python_rebinds(module_qn, before)
        return plain

    def _set_python_runtime_exports(
        self,
        module_qn: str,
        root_node: Node | None,
        imports_by_start: dict[tuple[int, int], list[tuple[str, str]]],
        guard_index: _PythonTypingGuardIndex | None = None,
    ) -> None:
        if root_node is not None:
            index = guard_index or _PythonTypingGuardIndex(root_node)
            state = eval_python_runtime_exports(
                root_node,
                imports_by_start,
                index.is_type_checking,
                index.is_negated_type_checking,
            )
            self.python_runtime_export_states[module_qn] = state
            self.python_runtime_exports[module_qn] = state.flat_bindings()
            return
        flat = {
            key: target
            for start in sorted(imports_by_start)
            for key, target in imports_by_start[start]
        }
        self.python_runtime_export_states[module_qn] = PythonRuntimeExports.from_flat(
            flat
        )
        self.python_runtime_exports[module_qn] = flat

    def python_runtime_export_targets(self, module_qn: str) -> list[str]:
        """All non-empty target qualified names referenced by `module_qn`'s runtime exports."""
        if (state := self.python_runtime_export_states.get(module_qn)) is not None:
            return [target for _, target in state.all_target_bindings() if target]
        return [
            target
            for target in self.python_runtime_exports.get(module_qn, {}).values()
            if target
        ]

    def _record_python_binding_order(self, module_qn: str) -> None:
        # Each key's import site is the statement that bound it last.
        mapping = self.import_mapping[module_qn]
        sites = self._import_sites.get(module_qn, {})
        order = tuple(sorted(mapping, key=lambda key: _site_start(sites.get(key))))
        if order != tuple(mapping):
            self.python_binding_order[module_qn] = order

    @property
    def python_star_rules(self) -> PythonStarRules:
        return PythonStarRules(self.python_module_all, self.python_binding_order)

    @property
    def python_runtime_star_rules(self) -> PythonStarRules:
        return PythonStarRules(
            self.python_module_all, {}, self.python_runtime_export_states
        )

    def _mark_import_scope(
        self,
        import_node: Node,
        module_qn: str,
        scope: cs.ImportScope,
    ) -> None:
        """Tag the sites this statement recorded with why it does not run at
        import time, so the IMPORTS edges they become say so too."""
        start = (import_node.start_point[0] + 1, import_node.start_point[1])
        for site in self._import_sites.get(module_qn, {}).values():
            if (site.get(cs.KEY_LINE), site.get(cs.KEY_COL)) == start:
                site[cs.KEY_IMPORT_SCOPE] = scope.value

    def _keep_displaced_eager_import(
        self,
        module_qn: str,
        before: dict[str, str],
        sites_before: dict[str, PropertyDict],
    ) -> None:
        # A deferred import (in a function, under TYPE_CHECKING) of a name an
        # import-time import bound takes the name's site, and the module's
        # IMPORTS edge is the final binding's. The import-time statement still
        # runs, so it keeps an edge of its own (bot review on PR #2728), but
        # only when both bind the same symbol: the module's uses of the name
        # resolve to the final binding, so an edge for another symbol's
        # import would let rename rewrite that import and leave its uses.
        sites = self._import_sites.get(module_qn, {})
        mapping = self.import_mapping.get(module_qn, {})
        for name, previous in sites_before.items():
            site = sites.get(name)
            if (
                site is None
                or site is previous
                or name not in before
                or previous.get(cs.KEY_IMPORT_SCOPE) is not None
                or site.get(cs.KEY_IMPORT_SCOPE) is None
            ):
                continue
            if mapping.get(name) == before[name]:
                self._python_displaced_eager_imports.setdefault(module_qn, []).append(
                    (before[name], previous)
                )
            elif _same_module(mapping.get(name), site, before[name], previous):
                # Another symbol of the same module: its edge is the module's
                # only one to that module, and the import-time statement still
                # loads that module, so the edge counts toward a cycle (bot
                # review on PR #2728).
                site.pop(cs.KEY_IMPORT_SCOPE, None)

    def _record_python_rebinds(self, module_qn: str, before: dict[str, str]) -> None:
        mapping = self.import_mapping[module_qn]
        for name, previous in before.items():
            current = mapping.get(name)
            if current is not None and current != previous:
                self.python_import_rebinds.setdefault(module_qn, {}).setdefault(
                    name, {previous}
                ).add(current)

    def _handle_python_import_statement(
        self, import_node: Node, module_qn: str, scope: cs.ImportScope | None = None
    ) -> list[DeferredImportEdge]:
        edges: list[DeferredImportEdge] = []
        for child in import_node.named_children:
            if child.type == cs.TS_ALIASED_IMPORT:
                self._handle_aliased_import(child, module_qn)
                continue
            if child.type != cs.TS_DOTTED_NAME or not (name := safe_decode_text(child)):
                continue
            # `import pkg.a, pkg.b` loads both submodules but binds and
            # re-exports the package. Retain the resolved source root.
            local, dot, tail = name.partition(cs.SEPARATOR_DOT)
            full_name = self._resolve_import_full_name(name, local)
            package = full_name.removesuffix(dot + tail)
            self.import_mapping[module_qn][local] = package
            if self._active_py_stmt_imports is not None:
                self._active_py_stmt_imports.append((local, package))
            site = self._record_import_site(module_qn, local, import_node)
            if site is not None and scope is not None:
                site[cs.KEY_IMPORT_SCOPE] = scope.value
            logger.debug("  Import: {local} -> {full}", local=local, full=full_name)
            edges.append(
                DeferredImportEdge(
                    module_qn, full_name, cs.SupportedLanguage.PYTHON, site
                )
            )
        return edges

    def _handle_aliased_import(self, child: Node, module_qn: str) -> None:
        module_name_node = child.child_by_field_name(cs.FIELD_NAME)
        alias_node = child.child_by_field_name(cs.FIELD_ALIAS)
        if not module_name_node or not alias_node:
            return

        module_name = safe_decode_text(module_name_node)
        alias = safe_decode_text(alias_node)
        if not module_name or not alias:
            return

        top_level = module_name.split(cs.SEPARATOR_DOT)[0]
        full_name = self._resolve_import_full_name(module_name, top_level)
        self.import_mapping[module_qn][alias] = full_name
        if self._active_py_stmt_imports is not None:
            self._active_py_stmt_imports.append((alias, full_name))
        self._record_import_site(module_qn, alias, child.parent)
        logger.debug("  Aliased import: {alias} -> {full}", alias=alias, full=full_name)

    def _resolve_import_full_name(self, module_name: str, top_level: str) -> str:
        if module_name == self.project_name or module_name.startswith(
            self.project_name + cs.SEPARATOR_DOT
        ):
            if self._project_named_package:
                return f"{self.project_name}{cs.SEPARATOR_DOT}{module_name}"
            return self._project_named_source(module_name) or module_name
        if self._is_local_module(top_level):
            return f"{self.project_name}{cs.SEPARATOR_DOT}{module_name}"
        if mapped := self._map_py_source_root(module_name):
            return f"{self.project_name}{cs.SEPARATOR_DOT}{mapped}"
        return module_name

    def _project_named_source(self, module_name: str) -> str | None:
        """The module when a source folder holds the repository's own package.

        `import rtoml` in a clone called `rtoml` means `python/rtoml`, not the
        clone's folder. A name that only the clone's folder has keeps that one.
        """
        if (
            self._repo_is_package
            or (mapped := self._map_py_source_root(module_name)) is None
        ):
            return None
        inside = module_name.split(cs.SEPARATOR_DOT)[1:]
        if (
            inside
            and self._is_local_module(inside[0])
            and not self._is_local_module(mapped.replace(cs.SEPARATOR_DOT, os.sep))
        ):
            return None
        return f"{self.project_name}{cs.SEPARATOR_DOT}{mapped}"

    def _is_local_module(self, module_name: str) -> bool:
        return self._is_local_module_cached(module_name)

    def _is_local_java_import(self, import_path: str) -> bool:
        return self._is_local_java_import_cached(import_path)

    def _resolve_java_import_path(self, import_path: str) -> str:
        prefix = self._java_source_root_prefix_cached(import_path)
        if prefix is not None:
            return f"{self.project_name}{cs.SEPARATOR_DOT}{prefix}{import_path}"
        return import_path

    def _java_owning_module_qn(
        self, full_name: str, known_module_paths: Mapping[str, str] | None
    ) -> str:
        # A static or nested-class import carries symbol segments past the
        # class file (Utility.run, Outer.Inner.CONSTANT). The import map keeps
        # the full path for call resolution, but the IMPORTS edge must land on
        # the owning file-level Module, so truncate to the deepest ancestor
        # whose .java file exists. Package (wildcard) and file-level targets
        # come back unchanged.
        project_prefix = self.project_name + cs.SEPARATOR_DOT
        segments = full_name[len(project_prefix) :].split(cs.SEPARATOR_DOT)
        for end in range(len(segments), 0, -1):
            candidate = segments[:end]
            # Dots in a module directory need not be path separators.
            qualified = project_prefix + cs.SEPARATOR_DOT.join(candidate)
            if known_module_paths and known_module_paths.get(qualified, "").endswith(
                cs.EXT_JAVA
            ):
                return qualified
            # Never raises, for the reason `_java_source_root_prefix_cached`
            # gives (#3750).
            if os.path.isdir(self.repo_path.joinpath(*candidate)):
                break
            if is_regular_file(
                self.repo_path.joinpath(
                    *candidate[:-1], f"{candidate[-1]}{cs.EXT_JAVA}"
                )
            ):
                return qualified
        return full_name

    def _is_local_js_import(self, full_name: str) -> bool:
        return full_name.startswith(self.project_name + cs.SEPARATOR_DOT)

    def _resolve_js_internal_module(
        self,
        full_name: str,
        known_module_paths: Mapping[str, str] | None = None,
        site: PropertyDict | None = None,
    ) -> str:
        for suffix in (cs.IMPORT_DEFAULT_SUFFIX, cs.IMPORT_EXPORT_ASSIGNMENT_SUFFIX):
            if full_name.endswith(suffix):
                return full_name[: -len(suffix)]

        # A namespace import, `export *` or bare `require` binds the module
        # itself, so a real module under the full name is the target. Probing
        # a shorter prefix first would send `* as c from './app.config'` to
        # `app.ts`, since the dotted stem spells `app` plus one more segment.
        known = known_module_paths or {}
        if _is_known_js_module(full_name, known) and _js_binds_whole_module(site):
            return full_name

        parts = full_name.split(cs.SEPARATOR_DOT)
        if len(parts) <= 2:
            return full_name

        potential_module = cs.SEPARATOR_DOT.join(parts[:-1])
        relative_path = cs.SEPARATOR_SLASH.join(parts[1:-1])

        # Where the module ends and the imported symbol begins is decided by
        # asking whether the shorter path names a module ON DISK. That question
        # already has an owner, and this site used to answer it again with a
        # restated `(.js, .ts, .jsx, .tsx)` -- a four-element subset of the ten
        # in `JS_TS_MODULE_EXTENSIONS`. For a module written in any of the
        # other six the probe found nothing, the symbol segment was never
        # stripped, and the unstripped `proj.pkg.go` reached verification,
        # matched no Module node and was dropped: the IMPORTS edge vanished
        # silently. `.d.ts` is how it was found (#1720), but `.mjs`, `.cjs`,
        # `.mts` and `.cts` were broken by the same omission and have nothing
        # to do with declarations.
        #
        # Same shape as the `.mts`/`.cts` gap in `DIRECTORY_MODULE_STEM_BY_EXT`
        # from the #1682 review: a canonical set restated at a second site and
        # drifting from it. Delegating is what stops it recurring here.
        if self._js_module_rel_on_disk(relative_path) is not None:
            return potential_module

        # The slash-join above splits a dotted stem or directory
        # (`users.service.ts`, `v1.2/`) into two path segments, so the disk
        # probe misses it. The registry of real module qns spells it the way
        # the indexer did (issue #2565); a directory is found by its `index`
        # entry point, as the disk probe finds `v1/`.
        if _is_known_js_module(potential_module, known) or _is_known_js_module(
            f"{potential_module}{cs.SEPARATOR_DOT}{cs.JS_INDEX_STEM}", known
        ):
            return potential_module

        return full_name

    def _rust_dir_entries(self, directory: Path) -> frozenset[str]:
        # Exact-case listing: is_file() answers case-insensitively on
        # macOS/Windows, so probing (dir / "Err.rs") would match err.rs and
        # misclassify a root ITEM as a submodule.
        key = str(directory)
        cached = self._rust_dir_listing.get(key)
        if cached is None:
            try:
                cached = frozenset(entry.name for entry in directory.iterdir())
            except OSError:
                cached = frozenset()
            self._rust_dir_listing[key] = cached
        return cached

    def _rust_file_is_indexed(self, rel_parts: Sequence[str]) -> bool:
        """Whether the graph holds this file, per `--exclude` and `.cgrignore`
        and the walk's own rules.

        The redirect sweep already walks with the indexer's predicate (#1088),
        but the per-file declaration reads behind it did not, so a declaration
        in a file the user excluded still decided where an indexed module sits
        (issue #1100). The walk also leaves out anything but a regular file
        with a UTF-8 name (#3721, #3722): a pipe or a folder at
        `src/engine.rs` must not claim `engine` from the `src/engine/mod.rs`
        the graph holds. Only an entry shown to be a folder, pipe, socket or
        device is ruled out here: a file missing for a moment mid-save still
        counts, so its read fails uncached and the next import retries it, as
        before.
        """
        if not rel_parts:
            return False
        if not all(is_utf8_name(part) for part in rel_parts):
            return False
        path = self.repo_path.joinpath(*rel_parts)
        if is_special_file_entry(path) or os.path.isdir(path):
            return False
        return not should_skip_rel_file(
            cs.SEPARATOR_SLASH.join(rel_parts),
            tuple(rel_parts[:-1]),
            exclude_paths=self.exclude_paths,
            unignore_paths=self.unignore_paths,
        )

    def _rust_is_auto_target_dir(self, dir_parts: list[str], stem: str) -> bool:
        # Cargo auto-target locations whose .rs files are their OWN crate
        # roots: src/bin/*.rs, and examples/tests/benches/*.rs plus
        # build.rs at a package root (Cargo.toml beside them). Explicit
        # manifest `path` overrides are checked SEPARATELY and only for
        # the file itself: a non-standard root's modules live in its
        # CONTAINING directory (rustc E0583 on a same-named subdir), so
        # the ancestor walk must never treat a directory as a file crate
        # just because a sibling file is an explicit target.
        if not dir_parts:
            return (
                stem == cs.RS_BUILD_STEM
                and cs.PKG_CARGO_TOML in self._rust_dir_entries(self.repo_path)
                and self._rust_has_auto_build(())
            )
        if len(dir_parts) >= 2 and dir_parts[-1] == cs.RS_BIN_DIR:
            if dir_parts[-2] == cs.LANG_SRC_DIR:
                return self._rust_auto_kind_enabled(
                    tuple(dir_parts[:-2]), cs.RS_MANIFEST_AUTOBINS_KEY
                )
        if dir_parts[-1] in cs.RS_AUTO_TARGET_DIRS:
            return cs.PKG_CARGO_TOML in self._rust_dir_entries(
                self.repo_path.joinpath(*dir_parts[:-1])
            ) and self._rust_auto_kind_enabled(
                tuple(dir_parts[:-1]), cs.RS_AUTO_DIR_KEYS[dir_parts[-1]]
            )
        return False

    def _rust_is_explicit_target(self, dir_parts: list[str], stem: str) -> bool:
        # Whether <dir_parts>/<stem>.rs is an explicit target of its
        # package's manifest (`[[bin]] path = "src/cli.rs"`, or the
        # `[package] build` script override). The package is the NEAREST
        # ancestor directory holding a Cargo.toml.
        for i in range(len(dir_parts), -1, -1):
            pkg_parts = dir_parts[:i]
            if cs.PKG_CARGO_TOML not in self._rust_dir_entries(
                self.repo_path.joinpath(*pkg_parts)
            ):
                continue
            relative = cs.SEPARATOR_SLASH.join([*dir_parts[i:], f"{stem}{cs.EXT_RS}"])
            return relative in self._rust_explicit_target_paths(tuple(pkg_parts))
        return False

    def _rust_importer_within_root_file(
        self, base_parts: list[str], base_qn: str, importer_qn: str
    ) -> bool:
        # Whether the importer's module chain is rooted in base_qn's FILE
        # itself: the file's own scope, or inline mods written inside it.
        # The tell is the first segment below the base: an inline mod has
        # no backing file, while a module-directory child is backed by
        # <base dir>/<seg>.rs or <seg>/mod.rs (cargo resolves those into
        # whichever crate DECLARES the module, not the root file).
        if importer_qn == base_qn:
            return True
        if not importer_qn.startswith(f"{base_qn}{cs.SEPARATOR_DOT}"):
            return False
        first = importer_qn[len(base_qn) + 1 :].split(cs.SEPARATOR_DOT, 1)[0]
        child_entries = self._rust_dir_entries(self.repo_path.joinpath(*base_parts))
        if f"{first}{cs.EXT_RS}" in child_entries:
            return False
        if cs.MOD_RS in self._rust_dir_entries(
            self.repo_path.joinpath(*base_parts, first)
        ):
            return False
        return True

    def _rust_has_auto_build(self, pkg_parts: tuple[str, ...]) -> bool:
        self._rust_explicit_target_paths(pkg_parts)
        return self._rust_auto_build_flags.get(pkg_parts, False)

    def _rust_default_target_path(
        self,
        pkg_parts: tuple[str, ...],
        section: str,
        entry: dict,
        manifest: dict,
    ) -> str | None:
        # Cargo resolves a pathless table by matching the target name
        # against its candidate files (src/main.rs for a package-name bin,
        # <kind dir>/<name>.rs, <kind dir>/<name>/main.rs) and errors on an
        # ambiguous pair, so only a single EXISTING candidate resolves here.
        if section == cs.RS_MANIFEST_LIB_SECTION:
            return "src/lib.rs"
        kind_dir = cs.RS_MANIFEST_KIND_DIRS.get(section)
        name = entry.get(cs.RS_MANIFEST_NAME_KEY)
        if kind_dir is None or not isinstance(name, str) or not name:
            return None
        candidates = []
        if section == "bin":
            package = manifest.get(cs.RS_MANIFEST_PACKAGE_KEY)
            pkg_name = (
                package.get(cs.RS_MANIFEST_NAME_KEY)
                if isinstance(package, dict)
                else None
            )
            if name == pkg_name:
                candidates.append("src/main.rs")
        candidates.append(f"{kind_dir}{cs.SEPARATOR_SLASH}{name}{cs.EXT_RS}")
        candidates.append(
            f"{kind_dir}{cs.SEPARATOR_SLASH}{name}{cs.SEPARATOR_SLASH}{cs.MAIN_RS}"
        )
        existing = [
            candidate
            for candidate in candidates
            if self._rust_pkg_relative_file_exists(pkg_parts, candidate)
        ]
        return existing[0] if len(existing) == 1 else None

    def _rust_pkg_relative_file_exists(
        self, pkg_parts: tuple[str, ...], relative: str
    ) -> bool:
        parts = relative.split(cs.SEPARATOR_SLASH)
        return parts[-1] in self._rust_dir_entries(
            self.repo_path.joinpath(*pkg_parts, *parts[:-1])
        )

    def _rust_src_auto_entry_flags(self, dir_parts: list[str]) -> tuple[bool, bool]:
        # (lib flag, main flag) for lib.rs/main.rs sitting in THIS directory.
        # The opt-outs govern cargo's auto locations: a package's src/
        # (autolib + autobins), and the MULTI-FILE auto target dirs whose
        # main.rs is the kind's target — src/bin/<name>/ (autobins) and
        # <kind>/<name>/ for examples/tests/benches. Elsewhere both stay
        # enabled.
        location = _rust_auto_location(dir_parts)
        if location is None:
            return True, True
        pkg_parts, key, nested = location
        if cs.PKG_CARGO_TOML not in self._rust_dir_entries(
            self.repo_path.joinpath(*pkg_parts)
        ):
            return True, True
        if key is None:
            # A package's src/: lib.rs follows autolib, main.rs autobins.
            return (
                self._rust_auto_kind_enabled(pkg_parts, cs.RS_MANIFEST_AUTOLIB_KEY),
                self._rust_auto_kind_enabled(pkg_parts, cs.RS_MANIFEST_AUTOBINS_KEY),
            )
        enabled = self._rust_auto_kind_enabled(pkg_parts, key)
        # A multi-file target compiles <name>/main.rs; a lib.rs there is never
        # a cargo target, so the lib flag is off in nested dirs. Directly in a
        # kind dir (or src/bin) every .rs is that kind's target, so both entry
        # stems follow the kind's flag.
        return (False, enabled) if nested else (enabled, enabled)

    def _rust_auto_kind_enabled(self, pkg_parts: tuple[str, ...], key: str) -> bool:
        # Cargo's per-kind discovery opt-outs (`autobins = false` and
        # siblings in [package]): a disabled kind's auto-location files are
        # plain non-target files unless an explicit manifest target names
        # them (issue #1030). Only an explicit false disables — unset and
        # true both mean auto-discovery.
        self._rust_explicit_target_paths(pkg_parts)
        return self._rust_auto_discovery_flags.get(pkg_parts, {}).get(key, True)

    def _rust_explicit_entry_files(self, dir_parts: tuple[str, ...]) -> set[str]:
        # File names of explicit manifest targets that sit DIRECTLY in
        # this directory (their declarations join the entry-declaration
        # map beside lib.rs/main.rs, keyed by stem). The package is the
        # nearest ancestor holding a Cargo.toml.
        for i in range(len(dir_parts), -1, -1):
            pkg_parts = dir_parts[:i]
            if cs.PKG_CARGO_TOML not in self._rust_dir_entries(
                self.repo_path.joinpath(*pkg_parts)
            ):
                continue
            names: set[str] = set()
            for rel in self._rust_explicit_target_paths(tuple(pkg_parts)):
                full = [*pkg_parts, *rel.split(cs.SEPARATOR_SLASH)]
                if tuple(full[:-1]) == dir_parts and full[-1].endswith(cs.EXT_RS):
                    names.add(full[-1])
            return names
        return set()

    def _rust_explicit_target_paths(self, pkg_parts: tuple[str, ...]) -> frozenset[str]:
        cached = self._rust_explicit_targets.get(pkg_parts)
        if cached is not None:
            return cached
        paths: set[str] = set()
        manifest = self._rust_read_manifest(self.repo_path.joinpath(*pkg_parts))
        for section in cs.RS_MANIFEST_TARGET_SECTIONS:
            for entry in _rust_manifest_section_tables(manifest, section):
                if isinstance(path := entry.get(cs.RS_MANIFEST_PATH_KEY), str):
                    paths.add(_rust_norm_manifest_path(path))
                elif default := self._rust_default_target_path(
                    pkg_parts, section, entry, manifest
                ):
                    # A PATHLESS table is still an explicit target at its
                    # conventional location ([lib] means src/lib.rs), and an
                    # explicit target must survive its kind's auto-discovery
                    # opt-out (issue #1030 review).
                    paths.add(default)
        package = manifest.get(cs.RS_MANIFEST_PACKAGE_KEY)
        if not isinstance(package, dict):
            package = {}
        # `[package] build = "..."` overrides the build script location;
        # the named file is a crate root like any explicit target.
        build_value = package.get("build")
        if isinstance(build_value, str):
            paths.add(_rust_norm_manifest_path(build_value))
        # Unset AND `build = true` both mean auto-detection
        # (cargo-verified: `build = true` compiles build.rs exactly like
        # unset); a string names the script explicitly, false disables.
        self._rust_auto_build_flags[pkg_parts] = (
            build_value is None or build_value is True
        )
        self._rust_auto_discovery_flags[pkg_parts] = {
            key: False for key in cs.RS_MANIFEST_AUTO_KEYS if package.get(key) is False
        }
        result = frozenset(paths)
        self._rust_explicit_targets[pkg_parts] = result
        return result

    def _rust_read_manifest(self, directory: Path) -> dict:
        manifest = directory / cs.PKG_CARGO_TOML
        # Every manifest is looked up by name, not found by the indexer's
        # walk, so one that is a pipe, or links to one, reaches here; the
        # read below would block on it for good (#3721). It reads as absent.
        if not is_regular_file(manifest):
            return {}
        try:
            return tomllib.loads(
                manifest.read_text(encoding=cs.RS_ENCODING_UTF8, errors="ignore")
            )
        except (OSError, tomllib.TOMLDecodeError):
            return {}

    def _rust_workspace_crate_roots(
        self,
    ) -> dict[str, tuple[tuple[str, ...], tuple[str, ...], str]]:
        """Workspace crate names -> (package dir, lib-root dir, entry stem).

        Cargo resolves a `use` head naming another crate through the
        [dependencies] graph; indexing has no lockfile, so the root
        manifest's workspace members (plus the root package itself, an
        implicit member that integration tests import by name) stand in:
        every member with a lib target is importable by its lib name
        ([package] name unless [lib] name overrides), hyphens spelled as
        underscores in code (issue #1033). The package dir feeds the
        per-importer dependency gate.
        """
        if self._rust_workspace_crates is not None:
            return self._rust_workspace_crates
        mapping: dict[str, tuple[tuple[str, ...], tuple[str, ...], str]] = {}
        for member in self._rust_workspace_member_dirs():
            manifest = self._rust_read_manifest(member)
            package = manifest.get(cs.RS_MANIFEST_PACKAGE_KEY)
            if not isinstance(package, dict):
                continue
            name = package.get(cs.RS_MANIFEST_NAME_KEY)
            # `[lib] name` overrides the import spelling: dependents must
            # write the lib target's name, not the package's.
            lib = manifest.get(cs.RS_MANIFEST_LIB_SECTION)
            if isinstance(lib, dict) and isinstance(
                lib_name := lib.get(cs.RS_MANIFEST_NAME_KEY), str
            ):
                name = lib_name
            if not isinstance(name, str) or not name:
                continue
            try:
                pkg = member.relative_to(self.repo_path).parts
            except ValueError:
                continue
            if (root := self._rust_member_lib_root(member, manifest)) is not None:
                key = name.replace(cs.CHAR_HYPHEN, cs.CHAR_UNDERSCORE)
                mapping[key] = (pkg, *root)
        self._rust_workspace_crates = mapping
        return mapping

    def _rust_workspace_member_dirs(self) -> list[Path]:
        dirs = [self.repo_path]
        workspace = self._rust_read_manifest(self.repo_path).get(
            cs.RS_MANIFEST_WORKSPACE_KEY
        )
        members = workspace.get("members") if isinstance(workspace, dict) else None
        if not isinstance(members, list):
            return dirs
        for pattern in members:
            if not isinstance(pattern, str):
                continue
            # `"."` (or `"./"`) is the root package joining its own
            # workspace, and the root is already listed; Python 3.12's
            # `Path.glob` raises IndexError / AttributeError on those two
            # rather than ValueError (issue #3167).
            pattern = _rust_member_pattern(pattern)
            if not pattern:
                continue
            try:
                matches = sorted(self.repo_path.glob(pattern))
            except Exception as error:
                # One member the manifest spells oddly is one crate left
                # unmapped, never a failed sync.
                logger.debug(
                    "Rust workspace member {pattern!r} could not be expanded, skipped: {error}",
                    pattern=pattern,
                    error=error,
                )
                continue
            # A folder the walk leaves out for its name holds no crate the
            # graph can name: its path would reach the import map, which
            # cannot store it (#3722).
            # `os.path.isdir` never raises: `Path.is_dir` did on Python 3.12
            # and 3.13 for a match in a folder cgr may list but not enter (#3750).
            dirs.extend(
                match
                for match in matches
                if os.path.isdir(match)
                and is_utf8_name(match.relative_to(self.repo_path).as_posix())
            )
        return dirs

    def _rust_member_lib_root(
        self, member: Path, manifest: dict
    ) -> tuple[tuple[str, ...], str] | None:
        # Only a lib target is importable by crate name; a bin-only member
        # cannot appear as a use head in compiling code.
        try:
            rel = member.relative_to(self.repo_path).parts
        except ValueError:
            return None
        lib = manifest.get(cs.RS_MANIFEST_LIB_SECTION)
        if isinstance(lib, dict) and isinstance(
            path := lib.get(cs.RS_MANIFEST_PATH_KEY), str
        ):
            parts = _rust_norm_manifest_path(path).split(cs.SEPARATOR_SLASH)
            if parts[-1].endswith(cs.EXT_RS):
                return (*rel, *parts[:-1]), parts[-1][: -len(cs.EXT_RS)]
        # A pathless [lib] table is still an explicit target at the default
        # src/lib.rs; only a genuinely undeclared library respects the
        # autolib opt-out (issue #1030 review).
        package = manifest.get(cs.RS_MANIFEST_PACKAGE_KEY)
        auto_lib = not (
            isinstance(package, dict)
            and package.get(cs.RS_MANIFEST_AUTOLIB_KEY) is False
        )
        if (auto_lib or isinstance(lib, dict)) and cs.LIB_RS in self._rust_dir_entries(
            member / cs.LANG_SRC_DIR
        ):
            return (*rel, cs.LANG_SRC_DIR), "lib"
        return None

    def _rust_enclosing_package(self, module_qn: str) -> tuple[str, ...] | None:
        # The nearest ancestor directory holding a Cargo.toml, from the
        # module's own directory upward (inline-mod qn segments probe
        # nonexistent dirs harmlessly on the way).
        parts = module_qn.split(cs.SEPARATOR_DOT)[1:]
        for i in range(len(parts), -1, -1):
            if cs.PKG_CARGO_TOML in self._rust_dir_entries(
                self.repo_path.joinpath(*parts[:i])
            ):
                return tuple(parts[:i])
        return None

    def _rust_package_deps(
        self, pkg_parts: tuple[str, ...]
    ) -> dict[str, tuple[str, ...] | None]:
        if (cached := self._rust_pkg_deps.get(pkg_parts)) is not None:
            return cached
        manifest = self._rust_read_manifest(self.repo_path.joinpath(*pkg_parts))
        deps: dict[str, tuple[str, ...] | None] = {}
        for key, value in _rust_manifest_dep_entries(manifest):
            name = key.replace(cs.CHAR_HYPHEN, cs.CHAR_UNDERSCORE)
            resolved = self._rust_dep_target_dir(pkg_parts, key, value)
            # A path target from any section wins over a registry
            # spelling elsewhere (version + path in one entry is the
            # common published-workspace shape).
            if resolved is not None or name not in deps:
                deps[name] = resolved
        self._rust_pkg_deps[pkg_parts] = deps
        return deps

    def _rust_dep_target_dir(
        self, pkg_parts: tuple[str, ...], key: str, value: str | dict[str, object]
    ) -> tuple[str, ...] | None:
        # Repo-relative dir of the package this dependency entry binds
        # to, or None when it resolves outside the repo (registry
        # version, git). A `package =` rename changes the name the entry
        # is spoken by, not where it lives: an entry carrying a path
        # still binds that directory.
        if not isinstance(value, dict):
            return None
        base = self.repo_path.joinpath(*pkg_parts)
        if value.get(cs.RS_MANIFEST_WORKSPACE_KEY) is True:
            entry = self._rust_workspace_dep_entry(key)
            if entry is None:
                return None
            value = entry
            base = self.repo_path
        path = value.get(cs.RS_MANIFEST_PATH_KEY)
        if not isinstance(path, str):
            return None
        try:
            return (
                (base / _rust_norm_manifest_path(path))
                .resolve()
                .relative_to(self.repo_path.resolve())
                .parts
            )
        except (OSError, ValueError):
            return None

    def _rust_member_rewrite_allowed(
        self, member_pkg: tuple[str, ...], module_qn: str
    ) -> bool:
        # Cargo binds a crate-name head only to a dependency the
        # importing package declares, or to the package's OWN lib (its
        # integration tests, benches, and bins import it by name): a
        # same-named registry dependency keeps the head external.
        importer_pkg = self._rust_enclosing_package(module_qn)
        if importer_pkg is None or importer_pkg == member_pkg:
            return True
        # A version-only entry fetches the repo's own member where a root
        # `[patch]` path says so (Tokio's `tokio-test = "0.4.0"`).
        return (
            member_pkg in self._rust_package_deps(importer_pkg).values()
            or member_pkg in self._rust_dep_members_of(importer_pkg).values()
        )

    def rust_head_is_external_dep(self, head: str, module_qn: str) -> bool:
        """Whether the importer's manifest proves this head external.

        A dependency entry that resolves to no repo directory (registry
        version, git, renamed package) speaks for the name, so the call
        resolver can decide a drop instead of leaving the trie to guess
        (issue #1033).
        """
        pkg = self._rust_enclosing_package(module_qn)
        if pkg is None:
            return False
        deps = self._rust_package_deps(pkg)
        return head in deps and deps[head] is None

    def rust_crate_reaches(self, module_qn: str, target_qn: str) -> bool:
        """Whether code in `module_qn` can call into the crate of `target_qn`.

        Cargo lets a crate name items of itself and of the packages its
        manifest depends on, directly or through them, dev- and
        build-dependencies included, and nothing else. A name-based
        candidate in any other crate is impossible, however close its name
        (issue #2622: ripgrep's `globset` "called" into `ignore`, which
        depends on it). A side outside every package manifest proves
        nothing, so it reaches.
        """
        closure = self._rust_dependency_closure(self._rust_package_of(module_qn))
        if closure is None:
            return True
        target = self._rust_package_of(target_qn)
        return (
            target is None
            or target in closure
            or self._rust_dependency_closure(target) is None
        )

    def _rust_package_of(self, qn: str) -> tuple[str, ...] | None:
        if qn in self._rust_qn_packages:
            return self._rust_qn_packages[qn]
        package = self._rust_enclosing_package(qn)
        self._rust_qn_packages[qn] = package
        return package

    def _rust_dependency_closure(
        self, pkg: tuple[str, ...] | None
    ) -> frozenset[tuple[str, ...]] | None:
        if pkg is None:
            return None
        if pkg in self._rust_dep_closures:
            return self._rust_dep_closures[pkg]
        closure: frozenset[tuple[str, ...]] | None = None
        manifest = self._rust_read_manifest(self.repo_path.joinpath(*pkg))
        if isinstance(manifest.get(cs.RS_MANIFEST_PACKAGE_KEY), dict):
            seen = {pkg}
            pending = [pkg]
            while pending:
                for target in self._rust_dep_targets(pending.pop()):
                    if target not in seen:
                        seen.add(target)
                        pending.append(target)
            closure = frozenset(seen)
        self._rust_dep_closures[pkg] = closure
        return closure

    def _rust_dep_targets(self, pkg: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
        # The repo package each dependency of `pkg` fetches: a path entry's
        # dir, or the workspace member a pathless entry names, since a member
        # declared by version alone is still the member the repo holds (the
        # published-workspace shape, #1048).
        members = self._rust_dep_members_of(pkg)
        for name, target in self._rust_package_deps(pkg).items():
            found = target if target is not None else members.get(name)
            if found is not None:
                yield found

    def rust_head_is_member_dep(self, head: str, module_qn: str) -> bool:
        """Whether the importer's manifest fetches this head as a member crate.

        A pathless entry names the PACKAGE it fetches, by its key or by a
        `package =` rename that leaves the key as the name the code writes
        (`base-alias = { version = "1", package = "my-base" }`, then
        `base_alias::Meter`). Naming a workspace member, it binds the crate
        the repo holds, exactly as a version-only entry spelled with the
        member's own name does (issue #1048), though no lib is called
        `base_alias` (PR #2791 review).
        """
        pkg = self._rust_package_of(module_qn)
        return pkg is not None and head in self._rust_dep_members_of(pkg)

    def _rust_dep_members_of(self, pkg: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
        if (cached := self._rust_dep_members.get(pkg)) is not None:
            return cached
        manifest = self._rust_read_manifest(self.repo_path.joinpath(*pkg))
        found: dict[str, tuple[str, ...]] = {}
        for key, value in _rust_manifest_dep_entries(manifest):
            if self._rust_dep_target_dir(pkg, key, value) is not None:
                continue
            member = self._rust_fetched_member(key, value)
            if member is not None:
                found.setdefault(
                    key.replace(cs.CHAR_HYPHEN, cs.CHAR_UNDERSCORE), member
                )
        self._rust_dep_members[pkg] = found
        return found

    def _rust_fetched_member(self, key: str, value: object) -> tuple[str, ...] | None:
        """The repo package a pathless dependency entry builds against.

        A crates.io entry stands for the workspace member of its package
        name, the published-workspace shape (#1048). A git, alternate
        registry or out-of-repo path entry fetches another copy of the
        package, which only a root `[patch.<source>]` path makes a repo
        package (PR #2791 review). A patch of the package decides for its
        source either way, the crates.io name rule included.
        `workspace = true` inherits the root's [workspace.dependencies]
        entry, source, rename and requirement included.
        """
        if isinstance(value, dict) and value.get(cs.RS_MANIFEST_WORKSPACE_KEY) is True:
            value = self._rust_workspace_dep_value(key)
        source = _rust_dep_source(value)
        if source is None:
            return None
        package = _rust_dep_package(key, value)
        if patches := self._rust_patch_entries(source, package):
            return self._rust_patch_target(patches, _rust_dep_requirement(value))
        if source != cs.RS_DEFAULT_REGISTRY:
            return None
        return self._rust_member_package_dirs().get(package)

    def _rust_patch_entries(
        self, source: str, package: str
    ) -> list[tuple[str, dict[str, object]]]:
        # Every entry of the root manifest's `[patch.<source>]` table (a git
        # URL as written, or a registry name) that patches `package`: one
        # table may list it at several versions, under its own name and
        # under other keys that name it through `package =`.
        patch = self._rust_read_manifest(self.repo_path).get("patch")
        entries = patch.get(source) if isinstance(patch, dict) else None
        if not isinstance(entries, dict):
            return []
        return [
            (key, value)
            for key, value in entries.items()
            if isinstance(value, dict) and _rust_dep_package(key, value) == package
        ]

    def _rust_patch_target(
        self, patches: list[tuple[str, dict[str, object]]], requirement: str | None
    ) -> tuple[str, ...] | None:
        """The repo dir a patch puts in place of the dependency, if Cargo uses one.

        Only a path patch lands in the repo, and Cargo applies one only when
        the patched package's version meets the dependency's requirement;
        otherwise it warns "patch was not used" and builds against the
        source's own copy, which no local call reaches (PR #2791 review).
        Among several patched versions it takes the highest that qualifies,
        wherever the table lists it, a git or out-of-repo patch included
        (PR #2791 review). A dependency stating no requirement takes any of
        them; a version that cannot be read or checked never meets a
        requirement, so the dependency stays external.
        """
        local: list[tuple[str | None, tuple[str, ...]]] = []
        foreign: list[str | None] = []
        for key, value in patches:
            target = self._rust_dep_target_dir((), key, value)
            if target is None:
                own = _rust_dep_requirement(value)
                if _rust_patch_may_qualify(own, requirement):
                    foreign.append(own)
                continue
            version = self._rust_package_version(target)
            if requirement is None or (
                version is not None and cargo_semver.satisfies(version, requirement)
            ):
                local.append((version, target))
        return _rust_patch_winner(local, foreign)

    def _rust_package_version(self, pkg: tuple[str, ...]) -> str | None:
        # A package's `[package] version`, or the root `[workspace.package]`
        # one it inherits through `version.workspace = true`.
        package = self._rust_read_manifest(self.repo_path.joinpath(*pkg)).get(
            cs.RS_MANIFEST_PACKAGE_KEY
        )
        version = (
            package.get(cs.RS_MANIFEST_VERSION_KEY)
            if isinstance(package, dict)
            else None
        )
        if (
            isinstance(version, dict)
            and version.get(cs.RS_MANIFEST_WORKSPACE_KEY) is True
        ):
            workspace = self._rust_read_manifest(self.repo_path).get(
                cs.RS_MANIFEST_WORKSPACE_KEY
            )
            inherited = (
                workspace.get(cs.RS_MANIFEST_PACKAGE_KEY)
                if isinstance(workspace, dict)
                else None
            )
            version = (
                inherited.get(cs.RS_MANIFEST_VERSION_KEY)
                if isinstance(inherited, dict)
                else None
            )
        return version if isinstance(version, str) else None

    def _rust_member_package_dirs(self) -> dict[str, tuple[str, ...]]:
        # Workspace members with a lib target, by [package] name
        # (underscore-spelled) -> package dir. A dependency entry names the
        # package, never the lib target, whose `[lib] name` may differ.
        if self._rust_member_packages is not None:
            return self._rust_member_packages
        mapping: dict[str, tuple[str, ...]] = {}
        for member in self._rust_workspace_member_dirs():
            manifest = self._rust_read_manifest(member)
            package = manifest.get(cs.RS_MANIFEST_PACKAGE_KEY)
            name = (
                package.get(cs.RS_MANIFEST_NAME_KEY)
                if isinstance(package, dict)
                else None
            )
            if (
                isinstance(name, str)
                and name
                and self._rust_member_lib_root(member, manifest) is not None
            ):
                mapping.setdefault(
                    name.replace(cs.CHAR_HYPHEN, cs.CHAR_UNDERSCORE),
                    member.relative_to(self.repo_path).parts,
                )
        self._rust_member_packages = mapping
        return mapping

    def _rust_workspace_dep_entry(self, key: str) -> dict | None:
        # The root manifest's [workspace.dependencies] entry a member's
        # `key = { workspace = true }` inherits, when it is a table.
        entry = self._rust_workspace_dep_value(key)
        return entry if isinstance(entry, dict) else None

    def _rust_workspace_dep_value(self, key: str) -> object:
        # That entry as written: a table, a bare version string, or None.
        workspace = self._rust_read_manifest(self.repo_path).get(
            cs.RS_MANIFEST_WORKSPACE_KEY
        )
        deps = (
            workspace.get(cs.RS_MANIFEST_DEP_SECTIONS[0])
            if isinstance(workspace, dict)
            else None
        )
        return deps.get(key) if isinstance(deps, dict) else None

    def rust_crate_is_external(self, crate: str, module_qn: str) -> bool:
        """Whether a use head provably names a crate outside the repo: a
        toolchain crate, or a dependency the importer's manifest fetches from
        outside the repo that no crate of the repo answers to."""
        return crate in cs.RS_STDLIB_CRATES or (
            not self.rust_head_is_repo_crate(crate)
            and not self.rust_head_is_member_dep(crate, module_qn)
            and self.rust_head_is_external_dep(crate, module_qn)
        )

    def rust_head_is_repo_crate(self, head: str) -> bool:
        """Whether this use head names a lib crate the repo itself holds.

        A manifest says how a crate is FETCHED, which is a different
        question from whether the repo indexes it: a workspace sibling may
        be declared by version alone (the published-workspace shape), and
        the entry then resolves to no repo directory even though the
        crate's own sources sit right here (issue #1048).
        """
        return head in self._rust_workspace_crate_roots()

    def _rust_crate_root(self, module_qn: str) -> tuple[str, list[str]] | None:
        """The file's crate root: ("classic", dir parts) or ("file", qn parts).

        Classic roots are lib.rs/main.rs entries found by walking the file's
        ancestor directories (Cargo's default layout puts them under src/,
        but path overrides may place them anywhere: ripgrep roots at
        crates/core/main.rs). File roots are Cargo auto-targets
        (src/bin/tool.rs) that root their own crate; both their items and
        their submodules nest under the entry file's qn.
        """
        qn_parts = module_qn.split(cs.SEPARATOR_DOT)[1:]
        if not qn_parts:
            # A root-level explicit `path = "mod.rs"` target maps to the
            # bare project qn; nothing else roots there (issue #1031).
            if self._rust_is_mod_rs_target([]):
                return "dir_file", []
            return None
        dir_parts, stem = qn_parts[:-1], qn_parts[-1]
        if (own_kind := self._rust_own_target_kind(dir_parts, stem)) is not None:
            return own_kind, qn_parts
        if self._rust_is_mod_rs_target(qn_parts):
            # Cargo compiles src/bin/mod.rs (or an explicit target whose
            # path ends in mod.rs) as a target named `mod` whose crate root
            # is the file itself. The mod.rs spelling maps the module to its
            # DIRECTORY qn, so that qn is the file root and `mod x;` inside
            # it resolves beside it — file-root nesting whose declarations
            # come from mod.rs, not a sibling `<dir>.rs` shadow
            # (issue #1031).
            return "dir_file", qn_parts
        return self._rust_ancestor_crate_root(dir_parts)

    def _rust_own_target_kind(self, dir_parts: list[str], stem: str) -> str | None:
        """ "file"/"entry" when the file `<stem>.rs` is a target of its own.

        An explicit manifest target is a crate root like any entry file:
        its `mod` declarations resolve in the CONTAINING directory (the
        tests/common.rs idiom, cargo-verified), so it attaches classically
        with itself as the definitive entry stem. The same holds for an
        entry-stem FILE that is a target in its own right — by auto
        location (src/bin/main.rs beside src/bin/mod.rs) or by explicit
        manifest path — it keeps its own crate: its qn carries the stem
        only when a sibling claimed the dir qn, and the ancestor mod.rs
        check must not swallow it (issue #1031 review).
        """
        if f"{stem}{cs.EXT_RS}" not in self._rust_dir_entries(
            self.repo_path.joinpath(*dir_parts)
        ):
            return None
        if self._rust_is_auto_target_dir(dir_parts, stem):
            return "file"
        if self._rust_is_explicit_target(dir_parts, stem):
            return "entry"
        return None

    def _rust_ancestor_crate_root(
        self, dir_parts: list[str]
    ) -> tuple[str, list[str]] | None:
        for i in range(len(dir_parts), -1, -1):
            if i >= 1:
                name = dir_parts[i - 1]
                parent = dir_parts[: i - 1]
                if f"{name}{cs.EXT_RS}" in self._rust_dir_entries(
                    self.repo_path.joinpath(*parent)
                ) and self._rust_is_auto_target_dir(parent, name):
                    return "file", dir_parts[:i]
            if self._rust_is_mod_rs_target(dir_parts[:i]):
                # A DESCENDANT module of a mod.rs-backed target (declared
                # from src/bin/mod.rs) roots at that target's directory qn,
                # exactly like the target itself (issue #1031).
                return "dir_file", dir_parts[:i]
            if self._rust_is_crate_root_dir(dir_parts[:i]):
                return "classic", dir_parts[:i]
        return None

    def _rust_is_mod_rs_target(self, dir_parts: list[str]) -> bool:
        mod_stem = cs.MOD_RS[: -len(cs.EXT_RS)]
        return cs.MOD_RS in self._rust_dir_entries(
            self.repo_path.joinpath(*dir_parts)
        ) and (
            self._rust_is_auto_target_dir(dir_parts, mod_stem)
            or self._rust_is_explicit_target(dir_parts, mod_stem)
        )

    def _rust_is_crate_root_dir(self, dir_parts: list[str]) -> bool:
        # A directory is a crate root only when it holds an entry file AND is
        # not itself a MODULE directory of an enclosing tree: src/app/ with
        # an incidental module file main.rs is app.rs's module dir (the
        # sibling app.rs is the tell), not a crate (verified against rustc:
        # self::foo inside app::main is app::main::foo).
        entries = self._rust_dir_entries(self.repo_path.joinpath(*dir_parts))
        explicit_names = self._rust_explicit_entry_files(tuple(dir_parts))
        auto_lib, auto_bins = self._rust_src_auto_entry_flags(dir_parts)
        # A physical lib.rs/main.rs counts only while its kind's discovery
        # opt-out is unset, or when the manifest names it explicitly
        # (issue #1030).
        lib_roots = cs.LIB_RS in entries and (auto_lib or cs.LIB_RS in explicit_names)
        main_roots = cs.MAIN_RS in entries and (
            auto_bins or cs.MAIN_RS in explicit_names
        )
        if (
            not lib_roots
            and not main_roots
            and not any(name in entries for name in explicit_names)
        ):
            # An explicit manifest target is an entry too: a package whose
            # ONLY entry is `[[bin]] path = "src/cli.rs"` still roots its
            # declared submodules here (cargo-verified), with the entry
            # stem chosen by the declaring scan over the explicit stems.
            return False
        if cs.MOD_RS in entries and not self._rust_is_auto_target_dir(
            dir_parts, cs.MOD_RS[: -len(cs.EXT_RS)]
        ):
            # The mod.rs spelling of a module directory — except in a direct
            # auto-target location, where mod.rs is itself a target named
            # `mod` and must not stop its main.rs sibling from rooting the
            # directory (issue #1031).
            return False
        if dir_parts and f"{dir_parts[-1]}{cs.EXT_RS}" in self._rust_dir_entries(
            self.repo_path.joinpath(*dir_parts[:-1])
        ):
            return False
        return True

    def _rust_entry_stem(
        self, dir_parts: list[str], module_qn: str
    ) -> tuple[str, bool]:
        """Entry-file stem (lib/main) of the crate that contains module_qn.

        src/lib.rs + src/main.rs in one package is a standard layout and the
        two are DIFFERENT crates: the file's crate is the entry whose `mod`
        declarations reach the file's top-level module segment. An entry file
        is its own crate; ties prefer lib.rs. The second element is True when
        the choice is definitive (the importer IS an entry, or exactly one
        entry declares it): a definitive crate must never be overridden by
        the item tie-break in _rust_attach, because `crate::` in a module the
        other entry does not declare can never reach that other crate.
        """
        decls = self._rust_entry_decls(dir_parts)
        segments = module_qn.split(cs.SEPARATOR_DOT)[1 + len(dir_parts) :]
        top = segments[0] if segments else ""
        if top in decls and top in ("lib", "main"):
            # Only a real entry stem short-circuits: an explicit target's
            # stem in the map (its declarations feed _rust_attach and the
            # declaring scan below) must not claim the MODULE directory
            # sharing its name, whose files belong to whichever crate
            # declares that module (cargo-verified: src/cli/sub.rs builds
            # into the lib when lib.rs declares `mod cli;`).
            return top, True
        declaring = [stem for stem, entry in decls.items() if top in entry.mods]
        if declaring:
            return declaring[0], len(declaring) == 1
        for stem in ("lib", "main"):
            if stem in decls:
                return stem, False
        if (lone := self._rust_lone_explicit_stem(dir_parts, decls)) is not None:
            return lone, True
        return "lib", False

    def _rust_lone_explicit_stem(
        self, dir_parts: list[str], decls: dict[str, RustEntryDecls]
    ) -> str | None:
        entries = self._rust_dir_entries(self.repo_path.joinpath(*dir_parts))
        if (
            cs.LIB_RS not in entries
            and cs.MAIN_RS not in entries
            and not self._rust_is_auto_target_dir(list(dir_parts), "")
        ):
            # Never in an auto-target location: every .rs sibling there
            # is its own crate root by LOCATION, invisible to both the
            # manifest walk and the declaration map, so a lone explicit
            # stem can never prove itself the directory's only root
            # (tests/common/mod.rs belongs to whichever sibling declares
            # it; an undeclared module keeps the ambiguity phantom).
            build_file = f"{cs.RS_BUILD_STEM}{cs.EXT_RS}"
            build_hole = (
                cs.PKG_CARGO_TOML in entries
                and build_file in entries
                and self._rust_has_auto_build(tuple(dir_parts))
                and cs.RS_BUILD_STEM not in decls
            )
            present = sorted(
                name
                for name in self._rust_explicit_entry_files(tuple(dir_parts))
                if name in entries
            )
            # Stems that declare nothing beyond the universal `fn main`
            # cannot claim any module (a trivial build script), so they
            # do not block the lone target; an unreadable build.rs is a
            # hole exactly like an unreadable lib.rs and does.
            claiming = {
                stem
                for stem, entry in decls.items()
                if entry.mods or (entry.items - {"main"})
            }
            if (
                not build_hole
                and len(present) == 1
                and (stem := present[0][: -len(cs.EXT_RS)]) in decls
                and claiming <= {stem}
            ):
                # A genuinely explicit-only package with a single target
                # whose declarations actually loaded: fall back to that
                # stem, or _rust_attach's entry-declaration and
                # item-tie-break branches silently disable and only the
                # filesystem probe survives, binding sibling decoy
                # files. Every hole keeps the phantom fallback instead:
                # an unreadable lib.rs OR an unreadable second target
                # must not let the survivor claim the package (a
                # dangling phantom revives nothing; a definitive wrong
                # stem suppresses the tie-break too). Multi-target
                # no-declarer stays genuine ambiguity, likewise phantom.
                return stem
        return None

    def _rust_entry_decls(self, dir_parts: list[str]) -> dict[str, RustEntryDecls]:
        """Per entry stem: mod declarations, item names, `#[path]` targets."""
        key = tuple(dir_parts)
        decls = self._rust_entry_mod_decls.setdefault(key, {})
        entries = self._rust_dir_entries(self.repo_path.joinpath(*dir_parts))
        # src/lib.rs and src/main.rs are auto-discovered only while their
        # kind's opt-out is unset; an explicit manifest target re-adds the
        # file below regardless (issue #1030).
        auto_lib, auto_bins = self._rust_src_auto_entry_flags(dir_parts)
        scan = [
            name
            for name, enabled in ((cs.LIB_RS, auto_lib), (cs.MAIN_RS, auto_bins))
            if enabled
        ]
        if cs.PKG_CARGO_TOML in entries and self._rust_has_auto_build(key):
            # build.rs beside the manifest is cargo's fifth auto crate
            # root, but only while [package] build is UNSET (a string
            # names the script explicitly and false disables it; either
            # way cargo never compiles the auto file). Its declarations
            # anchor its modules in the build-script crate, and its stem
            # in the map keeps the explicit-only fallback honest.
            scan.append(f"{cs.RS_BUILD_STEM}{cs.EXT_RS}")
        scan.extend(
            sorted(
                name
                for name in self._rust_explicit_entry_files(key)
                if name not in scan
            )
        )
        for entry in scan:
            if entry not in entries:
                continue
            if not self._rust_file_is_indexed([*dir_parts, entry]):
                # An excluded entry file's `mod` declarations shape crate path
                # and gate resolution for modules the graph does hold.
                continue
            stem = entry.rsplit(cs.SEPARATOR_DOT, 1)[0]
            if stem in decls:
                continue
            path = self.repo_path.joinpath(*dir_parts, entry)
            # The entry is found by this directory's own listing, not the
            # walk, so it can be a pipe, which the read would block on for
            # good (#3721); it is left unfilled like an unreadable entry.
            if not is_regular_file(path):
                continue
            try:
                source = path.read_text(encoding=cs.RS_ENCODING_UTF8, errors="ignore")
            except OSError:
                # The listing says the entry exists but the read failed: a
                # storm's transient absence. Leave the stem unfilled so the
                # next access retries; caching EMPTY declarations here
                # flips definitive crate attributions to the item
                # tie-break's real but wrong answer.
                continue
            top_level = _rs_top_level_only(_rs_strip_comments_and_strings(source))
            decls[stem] = _rs_entry_decls_of(top_level)
        return decls

    def _rust_module_decls(
        self,
        module_parts: list[str],
        dir_backed: bool = False,
        want_mods: bool = False,
    ) -> tuple[RustEntryDecls, list[str]] | None:
        """Declarations of the file backing a module, and its `#[path]` base.

        `src/engine.rs` and `src/engine/mod.rs` both back `src.engine`, and a
        redirect written in either counts from the directory the file sits in.
        Declaring both is a rustc error, so either may be preferred, EXCEPT
        when the caller already knows the module is directory-backed. None
        when no file backs the module: an inline `mod`, or a segment that was
        never a module at all. Only redirects survive the prescan below, so a
        caller reading any other field must ask for the full scan.
        """
        key = (tuple(module_parts), dir_backed, want_mods)
        if key in self._rust_module_mod_decls:
            return self._rust_module_mod_decls[key]
        if not module_parts and not dir_backed:
            # Only a dir-backed root can live at the bare project qn: a
            # root-level explicit `path = "mod.rs"` target (issue #1031).
            return None
        parent = module_parts[:-1]
        # A file the indexer skipped backs nothing: the graph holds no such
        # module, so its declarations must not decide where an indexed one
        # sits. Falling through lets mod.rs back the module when only the
        # sibling .rs was excluded (issue #1100).
        sibling = f"{module_parts[-1]}{cs.EXT_RS}" if module_parts else ""
        if (
            not dir_backed
            and module_parts
            and sibling in self._rust_dir_entries(self.repo_path.joinpath(*parent))
            and self._rust_file_is_indexed([*parent, sibling])
        ):
            path, base = (
                self.repo_path.joinpath(*parent, sibling),
                parent,
            )
        elif cs.MOD_RS in self._rust_dir_entries(
            self.repo_path.joinpath(*module_parts)
        ) and self._rust_file_is_indexed([*module_parts, cs.MOD_RS]):
            path, base = (
                self.repo_path.joinpath(*module_parts, cs.MOD_RS),
                module_parts,
            )
        else:
            self._rust_module_mod_decls[key] = None
            return None
        # Found by a listing of its own, so it can be a pipe, which the read
        # would block on for good (#3721); it is passed over as unreadable.
        if not is_regular_file(path):
            return None
        try:
            source = path.read_text(encoding=cs.RS_ENCODING_UTF8, errors="ignore")
        except OSError:
            # Uncached, so the next access retries: a storm's transient
            # absence must not bake in "this module declares nothing".
            return None
        if not want_mods and _RS_PATH_ATTRIBUTE_PATTERN.search(source) is None:
            # Only redirects are read here, and both the lexer and the
            # declaration scan behind them cost far more than this prescan
            # (the scan is superlinear in file length, so a 30k-line
            # generated module spends tens of seconds proving it declares no
            # redirect). Searching the RAW source overshoots by the
            # commented-out and quoted spellings, which merely fall through
            # to the real scan; nothing it misses can be a redirect.
            found = (RustEntryDecls(set(), set(), {}), list(base))
        else:
            found = (
                _rs_entry_decls_of(
                    _rs_top_level_only(_rs_strip_comments_and_strings(source))
                ),
                list(base),
            )
        self._rust_module_mod_decls[key] = found
        return found

    def _rust_module_is_declared(self, parts: list[str]) -> bool:
        """Whether this module's own physical neighbour declares it.

        A file that is BOTH declared where it sits and named by a `#[path]`
        elsewhere is an ordinary module of the tree its own declaration sits
        in: rustc compiles it into both, and only the neighbour's spelling
        keeps `super::` inside it pointing where the file physically is.
        """
        if not parts:
            return False
        parent, name = parts[:-1], parts[-1]
        found = self._rust_module_decls(parent, want_mods=True)
        if found is not None and name in found[0].mods:
            return True
        return any(
            name in decls.mods for decls in self._rust_entry_decls(parent).values()
        )

    def _rust_redirect_parent_map(self) -> dict[str, str]:
        """Every moved module's qn, mapped to the module declaring it.

        Built by one sweep of the repository's Rust sources: a file cannot say
        who declares it, and the declaration may sit in any file at all. The
        prescan is what keeps that affordable, since a source with no
        `#[path = "..."]` anywhere in it costs one regex search and no more.
        """
        if self._rust_redirect_parents is not None:
            return self._rust_redirect_parents
        parents: dict[str, str] = {}
        # The indexer's own walk, in its sorted order, so the tie-break below
        # is the same on every filesystem: a declaration in a subtree the
        # user excluded must claim nothing, and one in a subtree `.cgrignore`
        # rescued must be read, or `super::` in the target counts from the
        # wrong module (issue #1088). Cargo's src/bin/ carve-out rides along
        # (issue #1085). It yields regular files only, so a pipe named like a
        # source, which the read below would block on for good, is never
        # reached (issue #3721).
        for dirpath, filename, rel_path in walk_eligible_files(
            self.repo_path, self.exclude_paths, self.unignore_paths
        ):
            if not filename.endswith(cs.EXT_RS):
                continue
            here = rel_path.split(cs.SEPARATOR_SLASH)[:-1]
            for key, declarer in self._rust_redirects_in(Path(dirpath, filename), here):
                # Several files may name one target (a helper shared by
                # two binaries), and rustc compiles it into each tree.
                # The graph keys it once, so the walk order decides.
                parents.setdefault(key, declarer)
        self._rust_redirect_parents = parents
        return parents

    def _rust_redirects_in(
        self, path: Path, dir_parts: list[str]
    ) -> list[tuple[str, str]]:
        """Modules one file's `#[path]` attributes move, each with its declarer.

        A target its own physical neighbour also declares is left out: rustc
        compiles such a file into both trees, and the neighbour's spelling is
        the one `super::` inside it counts from.
        """
        try:
            source = path.read_text(encoding=cs.RS_ENCODING_UTF8, errors="ignore")
        except OSError:
            return []
        if _RS_PATH_ATTRIBUTE_PATTERN.search(source) is None:
            return []
        # A mod.rs IS its directory's module, so it contributes no segment of
        # its own; every other file contributes its stem.
        declarer = cs.SEPARATOR_DOT.join(
            [self.project_name, *dir_parts]
            if path.stem == cs.INDEX_MOD
            else [self.project_name, *dir_parts, path.stem]
        )
        decls = _rs_entry_decls_of(
            _rs_top_level_only(_rs_strip_comments_and_strings(source))
        )
        moved = []
        for redirect in decls.redirects.values():
            target = rs_utils.path_attribute_qn_parts(dir_parts, redirect)
            if target is None or self._rust_module_is_declared(target):
                continue
            moved.append(
                (cs.SEPARATOR_DOT.join([self.project_name, *target]), declarer)
            )
        return moved

    def _rust_logical_parent(self, module_qn: str) -> str | None:
        """The module that declares this one, when `#[path]` moved its file.

        The attribute moves the FILE, not the module's place in the tree, so
        `super::` written inside the target means the DECLARING module rather
        than a sibling of the file (issue #1083). An ordinary module answers
        None, as does anything below a moved one: an inline `mod` inside the
        target keeps its own place, and the climb reaches the declarer by
        stepping through the file's module first.
        """
        return self._rust_redirect_parent_map().get(module_qn)

    def _rust_super_base(self, module_qn: str, depth: int) -> str:
        """Climb `depth` module parents from a module.

        Each step asks who DECLARES the module rather than which directory
        holds its file, and the declaring module may itself have been moved
        by a `#[path]` of its own. Where none was, the two are the same.
        """
        parts = module_qn.split(cs.SEPARATOR_DOT)
        for _ in range(depth):
            if (
                logical := self._rust_logical_parent(cs.SEPARATOR_DOT.join(parts))
            ) is not None:
                parts = logical.split(cs.SEPARATOR_DOT)
            elif len(parts) > 1:
                parts = parts[:-1]
        return cs.SEPARATOR_DOT.join(parts)

    def _rust_walk_mods(
        self, parts: list[str], rest: list[str], dir_backed: bool = False
    ) -> list[str] | None:
        """Walk a path tail from a resolved module prefix, honouring `#[path]`.

        Only the crate ENTRY's redirects are read above, and the tail used to
        attach by name straight past a redirect declared in any other file,
        landing on a qn no module owns or on an undeclared shadow file that
        happens to sit where the declared name points (issue #1065).
        """
        out = list(parts)
        for index, segment in enumerate(rest):
            found = self._rust_module_decls(out, dir_backed)
            if found is None:
                # Past the module tree and into items, whose names back no
                # file and so can declare nothing.
                out.extend(rest[index:])
                break
            decls, base = found
            redirect = decls.redirects.get(segment)
            if redirect is None:
                out, dir_backed = [*out, segment], False
                continue
            target = rs_utils.path_attribute_qn_parts(base, redirect)
            if target is None:
                # A #[path] the qn scheme cannot key names a file outside the
                # indexed tree: no module qn is its referent, so decline
                # rather than attach the name-derived sibling shadow (#1082).
                return None
            # A redirect onto a `mod.rs` names the DIRECTORY, and the qn
            # scheme drops the `mod` segment, so the resulting parts are
            # indistinguishable from a plain file module: without this the
            # next hop reads the sibling `<parts>.rs`, an undeclared shadow
            # rustc never compiles into this path.
            out = target
            dir_backed = redirect.rsplit(cs.SEPARATOR_SLASH, 1)[-1] == cs.MOD_RS
        return out

    def _rust_join_mods(
        self, parts: list[str], rest: list[str], dir_backed: bool = False
    ) -> str:
        walked = self._rust_walk_mods(parts, rest, dir_backed)
        if walked is None:
            return cs.RUST_UNRESOLVABLE_QN
        return cs.SEPARATOR_DOT.join([self.project_name, *walked])

    def _rust_attach(
        self, dir_parts: list[str], stem: str, rest: list[str], definitive: bool
    ) -> str:
        # A crate-root-relative path: the first segment names either a
        # submodule FILE/directory beside the entry point (crate::flags ->
        # src.flags) or an item/inline mod declared IN the entry file
        # (crate::Config -> src.main.Config). The entry's OWN declarations
        # outrank the filesystem probe: a sibling file the entry never
        # declares belongs to the other crate, and an inline `mod sys` in
        # lib.rs owns crate::sys even when a bin-crate src/sys.rs exists.
        directory = self.repo_path.joinpath(*dir_parts)
        entries = self._rust_dir_entries(directory)
        chosen = self._rust_entry_decls(dir_parts).get(stem)
        if (
            rest
            and chosen is not None
            and (declared := self._rust_attach_declared(dir_parts, stem, rest, chosen))
            is not None
        ):
            return declared
        if rest and (
            f"{rest[0]}{cs.EXT_RS}" in entries
            # `os.path.isdir`: `Path.is_dir` raised in a directory cgr may
            # list but not enter, on Python 3.12 and 3.13 (#3750).
            or (rest[0] in entries and os.path.isdir(directory / rest[0]))
        ):
            return self._rust_join_mods([*dir_parts, rest[0]], rest[1:])
        if rest and not definitive and chosen is not None:
            # When a file compiles into BOTH crates (lib.rs and main.rs each
            # declare its module), the path can only mean the entry that
            # DECLARES the item; the chosen entry declaring it returned above.
            stem = next(
                (
                    other
                    for other, other_decls in self._rust_entry_decls(dir_parts).items()
                    if other != stem and rest[0] in other_decls.items
                ),
                stem,
            )
        return cs.SEPARATOR_DOT.join([self.project_name, *dir_parts, stem, *rest])

    def _rust_attach_declared(
        self,
        dir_parts: list[str],
        stem: str,
        rest: list[str],
        chosen: RustEntryDecls,
    ) -> str | None:
        """Attach through the chosen entry's own declarations, if any match."""
        if redirect := chosen.redirects.get(rest[0]):
            # The declaration names its backing file outright, and the
            # module keys under that file, so the declared name never
            # appears in the qn at all (issue #1035). A target the qn
            # scheme cannot key names a file outside the indexed tree:
            # decline rather than fall through to the name-derived
            # sibling shadow below (issue #1082).
            target = rs_utils.path_attribute_qn_parts(dir_parts, redirect)
            if target is None:
                return cs.RUST_UNRESOLVABLE_QN
            return self._rust_join_mods(
                target,
                rest[1:],
                redirect.rsplit(cs.SEPARATOR_SLASH, 1)[-1] == cs.MOD_RS,
            )
        if rest[0] in chosen.mods:
            return self._rust_join_mods([*dir_parts, rest[0]], rest[1:])
        if rest[0] in chosen.items:
            return cs.SEPARATOR_DOT.join([self.project_name, *dir_parts, stem, *rest])
        return None

    def _rust_resolve_relative(
        self, base_qn: str, rest: list[str], importer_qn: str
    ) -> str:
        """Attach path segments to a super::/self:: base module.

        The base may be an ordinary file module (children append: src/foo.rs
        -> src.foo.bar), a mod.rs directory (same), the crate root DIRECTORY
        (a super:: chain popped every file segment), or the entry module
        itself (self:: in lib.rs) -- for the last two, children are FILES
        beside the entry point, so route through _rust_attach.
        """
        parts = base_qn.split(cs.SEPARATOR_DOT)[1:]
        if self._rust_is_mod_rs_target(parts):
            # The base qn IS a mod.rs-backed target (src/bin/mod.rs): its
            # self:: — and super:: chains landing on it — attach beside
            # mod.rs, never through a sibling entry stem like src/bin's
            # main.rs (issue #1031).
            return self._rust_join_mods(parts, rest, dir_backed=True)
        if self._rust_is_crate_root_dir(parts):
            stem, definitive = self._rust_entry_stem(parts, importer_qn)
            return self._rust_attach(parts, stem, rest, definitive)
        if (
            parts
            and self._rust_importer_within_root_file(parts, base_qn, importer_qn)
            and parts[-1] not in cs.RS_ENTRY_STEMS
            and f"{parts[-1]}{cs.EXT_RS}"
            in self._rust_dir_entries(self.repo_path.joinpath(*parts[:-1]))
            and self._rust_is_explicit_target(parts[:-1], parts[-1])
        ):
            # In a crate root module `self::` IS `crate::`: an explicit
            # target attaches beside itself, exactly as its crate:: paths
            # do, but only when the asker lives IN the root file (the root
            # itself or an inline mod written inside it, which has no
            # backing file). A file-backed submodule walking super:: up
            # onto this qn means the MODULE of the same name, whose
            # children live in its directory (both cargo-verified).
            # Auto-targets keep their entry-qn nesting.
            return self._rust_attach(parts[:-1], parts[-1], rest, definitive=True)
        if (
            parts
            and parts[-1] in ("lib", "main")
            and f"{parts[-1]}{cs.EXT_RS}"
            in self._rust_dir_entries(self.repo_path.joinpath(*parts[:-1]))
            and self._rust_is_crate_root_dir(parts[:-1])
        ):
            # The base IS a crate entry module (self:: in lib.rs); a module
            # merely NAMED main/lib deeper in the tree attaches normally.
            return self._rust_attach(parts[:-1], parts[-1], rest, definitive=True)
        if not rest:
            return base_qn
        walked = self._rust_walk_mods(parts, rest)
        if walked is None:
            return cs.RUST_UNRESOLVABLE_QN
        if walked == [*parts, *rest]:
            # No redirect fired, so keep base_qn verbatim rather than
            # rebuilding it from project_name, which re-splits differently
            # when the repository directory name itself contains a dot.
            return cs.SEPARATOR_DOT.join([base_qn, *rest])
        return cs.SEPARATOR_DOT.join([self.project_name, *walked])

    def _rewrite_rust_local_use_path(
        self,
        full_path: str,
        module_qn: str,
        local_mods: frozenset[str] = frozenset(),
    ) -> str:
        """Rewrite a crate::/super::/self:: use path to a project qn.

        Stored raw, these paths resolve nowhere: class resolution hands them
        to the deferred-inherit pass, which externalises them into phantom
        ExternalModule nodes (crate.flags.Flag) and the override pass never
        links impl methods to their trait (issue #1007). module_qn must be
        the EFFECTIVE module of the use declaration, including inline `mod`
        blocks. A head naming a workspace member crate rewrites the same
        way, unless a `mod` in the declaring scope (local_mods) claims it:
        rustc binds the local module first (issue #1033). Such a head is the
        2018-edition spelling of `self::` (`pub mod get; pub use get::Get;`),
        so it resolves the same way; kept raw it read as an external crate
        named `get`, and every re-export written like that dead-ended
        outside the project (issue #2542). External paths (std::fmt) pass
        through unchanged.
        """
        parts = full_path.split(cs.SEPARATOR_DOUBLE_COLON)
        head = parts[0]
        if head == cs.RUST_CRATE_KEYWORD:
            return self._rust_rewrite_crate_path(parts[1:], module_qn)
        if head == cs.KEYWORD_SELF:
            return self._rust_resolve_relative(module_qn, parts[1:], module_qn)
        if head == cs.KEYWORD_SUPER:
            depth = 0
            while depth < len(parts) and parts[depth] == cs.KEYWORD_SUPER:
                depth += 1
            base = self._rust_super_base(module_qn, depth)
            return self._rust_resolve_relative(base, parts[depth:], module_qn)
        if head in local_mods:
            return self._rust_resolve_relative(module_qn, parts, module_qn)
        if (
            root := self._rust_workspace_crate_roots().get(head)
        ) is not None and self._rust_member_rewrite_allowed(root[0], module_qn):
            _pkg, dir_parts, stem = root
            return self._rust_attach(list(dir_parts), stem, parts[1:], definitive=True)
        return full_path

    def _rust_rewrite_crate_path(self, rest: list[str], module_qn: str) -> str:
        root = self._rust_crate_root(module_qn)
        if root is None:
            return (
                cs.SEPARATOR_DOT.join([self.project_name, *rest])
                if rest
                else self.project_name
            )
        kind, root_parts = root
        if kind == "file":
            # An auto-target crate (src/bin/tool.rs): items and
            # submodules both nest under the entry file's qn.
            return self._rust_join_mods(root_parts, rest)
        if kind == "dir_file":
            # A mod.rs-backed target (src/bin/mod.rs): same nesting, but
            # the root's declarations live in mod.rs, so the walk must not
            # read a sibling `<dir>.rs` shadow.
            return self._rust_join_mods(root_parts, rest, dir_backed=True)
        if kind == "entry":
            # An explicit manifest target: the root file IS the entry,
            # so submodule files sit beside it and items nest in it.
            return self._rust_attach(
                root_parts[:-1], root_parts[-1], rest, definitive=True
            )
        stem, definitive = self._rust_entry_stem(root_parts, module_qn)
        return self._rust_attach(root_parts, stem, rest, definitive)

    def _module_label(self, module_path: str) -> cs.NodeLabel:
        # #498: import targets outside the project prefix live under the
        # dedicated ExternalModule label (mirroring Package/ExternalPackage).
        if module_path == self.project_name or module_path.startswith(
            self.project_name + cs.SEPARATOR_DOT
        ):
            return cs.NodeLabel.MODULE
        return cs.NodeLabel.EXTERNAL_MODULE

    def ensure_external_module_node(self, module_path: str) -> None:
        # Imports and deferred inheritance share nodes keyed by module.
        # Store that canonical path, not one import's member name: a scoped
        # re-ingest can update these shared nodes in a different order.
        if not self.ingestor or not module_path:
            return
        if cs.SEPARATOR_DOUBLE_COLON in module_path:
            name = module_path.rsplit(cs.SEPARATOR_DOUBLE_COLON, 1)[-1]
        else:
            name = _external_module_name(module_path)
        self.ingestor.ensure_node_batch(
            cs.NodeLabel.EXTERNAL_MODULE,
            {
                cs.KEY_NAME: name,
                cs.KEY_QUALIFIED_NAME: module_path,
                cs.KEY_PATH: module_path,
            },
        )

    def _resolve_rust_import_path(self, import_path: str) -> str:
        # Local (crate::/super::/self::) paths never reach this point: they
        # are rewritten to project qns at parse time and short-circuited in
        # flush_deferred_import_edges. Only external paths (std::fmt) remain.
        parts = import_path.split(cs.SEPARATOR_DOUBLE_COLON)
        module_path = (
            cs.SEPARATOR_DOUBLE_COLON.join(parts[:-1]) if len(parts) > 1 else parts[0]
        )

        self.ensure_external_module_node(module_path)
        return module_path

    def _resolve_module_path(
        self,
        full_name: str,
        language: cs.SupportedLanguage,
        known_module_paths: Mapping[str, str] | None = None,
        site: PropertyDict | None = None,
    ) -> str:
        project_prefix = self.project_name + cs.SEPARATOR_DOT
        match language:
            # Java MODULE semantics: internal imports point to file-level MODULE
            # nodes (project.utils.StringUtils) because Java files are named after
            # their primary class. External imports point to package-level
            # (java.util) because we lack source code for file-level nodes. This
            # asymmetry is intentional.
            case cs.SupportedLanguage.JAVA:
                if full_name.startswith(project_prefix):
                    return self._java_owning_module_qn(full_name, known_module_paths)
            case (
                cs.SupportedLanguage.JS
                | cs.SupportedLanguage.TS
                | cs.SupportedLanguage.TSX
            ):
                if self._is_local_js_import(full_name):
                    return self._resolve_js_internal_module(
                        full_name, known_module_paths, site
                    )
            case cs.SupportedLanguage.RUST:
                return self._resolve_rust_import_path(full_name)

        module_path = self.stdlib_extractor.extract_module_path(full_name, language)
        if not module_path.startswith(project_prefix):
            self.ensure_external_module_node(module_path)
        return module_path

    def _handle_python_import_from_statement(
        self, import_node: Node, module_qn: str
    ) -> None:
        module_name = self._extract_python_from_module_name(import_node, module_qn)
        if not module_name:
            return

        imported_items = self._extract_python_imported_items(import_node)
        is_wildcard = any(
            child.type == cs.TS_WILDCARD_IMPORT for child in import_node.children
        )

        if not imported_items and not is_wildcard:
            return

        self._register_python_from_imports(
            module_qn, module_name, imported_items, is_wildcard, import_node
        )

    def _extract_python_from_module_name(
        self, import_node: Node, module_qn: str
    ) -> str | None:
        module_name_node = import_node.child_by_field_name(cs.FIELD_MODULE_NAME)
        if not module_name_node:
            return None

        if module_name_node.type == cs.TS_DOTTED_NAME:
            # A written absolute path resolves through the same collision-aware
            # mapping as plain imports; a relative import is already project-prefixed
            # by construction and must NOT re-enter it (a second prefixing would
            # double the project segment).
            if written := safe_decode_text(module_name_node):
                return self._resolve_python_base_module(written)
            return None
        if module_name_node.type == cs.TS_RELATIVE_IMPORT:
            return self._resolve_relative_import(module_name_node, module_qn)
        return None

    def _extract_python_imported_items(
        self, import_node: Node
    ) -> list[tuple[str, str]]:
        imported_items: list[tuple[str, str]] = []

        for name_node in import_node.children_by_field_name(cs.FIELD_NAME):
            if item := self._extract_single_python_import(name_node):
                imported_items.append(item)

        return imported_items

    def _extract_single_python_import(self, name_node: Node) -> tuple[str, str] | None:
        if name_node.type == cs.TS_DOTTED_NAME:
            if name := safe_decode_text(name_node):
                return (name, name)
        elif name_node.type == cs.TS_ALIASED_IMPORT:
            original_node = name_node.child_by_field_name(cs.FIELD_NAME)
            alias_node = name_node.child_by_field_name(cs.FIELD_ALIAS)
            if original_node and alias_node:
                original = safe_decode_text(original_node)
                alias = safe_decode_text(alias_node)
                if original and alias:
                    return (alias, original)
        return None

    def _resolve_python_base_module(self, module_name: str) -> str:
        # The old `startswith(project_name)` as-is shortcut is subsumed by
        # _resolve_import_full_name's first branch, which also handles the
        # project-named-package collision.
        top_level = module_name.split(cs.SEPARATOR_DOT, maxsplit=1)[0]
        return self._resolve_import_full_name(module_name, top_level)

    def _register_python_from_imports(
        self,
        module_qn: str,
        base_module: str,
        imported_items: list[tuple[str, str]],
        is_wildcard: bool,
        import_node: Node | None = None,
    ) -> None:
        if is_wildcard:
            wildcard_key = f"*{base_module}"
            self.import_mapping[module_qn][wildcard_key] = base_module
            if self._active_py_stmt_imports is not None:
                self._active_py_stmt_imports.append((wildcard_key, base_module))
            self._record_import_site(
                module_qn, wildcard_key, import_node, cs.IMPORTED_NAME_WILDCARD
            )
            logger.debug("  Wildcard import: * -> {module}", module=base_module)
            return

        for local_name, original_name in imported_items:
            full_name = f"{base_module}{cs.SEPARATOR_DOT}{original_name}"
            self.import_mapping[module_qn][local_name] = full_name
            if self._active_py_stmt_imports is not None:
                self._active_py_stmt_imports.append((local_name, full_name))
            self._record_import_site(module_qn, local_name, import_node, original_name)
            logger.debug(
                "  From import: {local} -> {full}", local=local_name, full=full_name
            )

    def _is_package_qn(self, module_qn: str) -> bool:
        prefix = self.project_name + cs.SEPARATOR_DOT
        if not module_qn.startswith(prefix):
            return False
        rel = module_qn[len(prefix) :].replace(cs.SEPARATOR_DOT, cs.SEPARATOR_SLASH)
        # A stub-only package's `__init__.pyi` names the package too (#2445).
        # `is_regular_file` never raises: `Path.is_file` did on Python 3.12
        # and 3.13 inside a folder cgr may not enter (#3750).
        return any(
            is_regular_file(self.repo_path / rel / init)
            for init in cs.PY_PACKAGE_INIT_FILES
        )

    def _resolve_relative_import(self, relative_node: Node, module_qn: str) -> str:
        # Relative imports are always internal; resolve to the full project-prefixed
        # qn so resolution does not depend on bare-name locality checks (which treat
        # package children as external).
        module_parts = module_qn.split(cs.SEPARATOR_DOT)

        dots = 0
        module_name = ""

        for child in relative_node.children:
            if child.type == "import_prefix":
                if decoded_text := safe_decode_text(child):
                    dots = len(decoded_text)
            elif child.type == cs.TS_DOTTED_NAME:
                if decoded_name := safe_decode_text(child):
                    module_name = decoded_name

        # A package's qn already IS the package, so `from .` inside an __init__.py
        # drops one fewer level than inside a regular module.
        drop = dots - 1 if self._is_package_qn(module_qn) else dots
        keep = max(len(module_parts) - drop, 0)
        target_parts = module_parts[:keep]

        if module_name:
            target_parts.extend(module_name.split(cs.SEPARATOR_DOT))

        # A relative climb that lands at the project root (`from . import x` in a
        # top-level module) leaves no parts; resolve it to the project root so the
        # import is not silently dropped.
        if not target_parts:
            return self.project_name

        return cs.SEPARATOR_DOT.join(target_parts)

    def _record_js_side_effect_import(
        self, module_qn: str, target: str, statement: Node
    ) -> None:
        self._js_unbound_imports.setdefault(module_qn, []).append(
            (target, _import_site_props(statement, cs.IMPORTED_NAME_WILDCARD, None))
        )

    def _parse_js_dynamic_import(self, expression: Node, module_qn: str) -> None:
        targets = self.js_dynamic_imports.setdefault(module_qn, {})
        targets[expression.start_byte] = None
        args = expression.child_by_field_name(cs.FIELD_ARGUMENTS)
        if args is None:
            return
        arg = next((n for n in args.named_children if n.type != cs.TS_COMMENT), None)
        if arg is None or arg.type != cs.TS_STRING:
            return
        specifier = safe_decode_with_fallback(arg).strip("'\"")
        target = self._resolve_js_import_target(specifier, module_qn)
        self._note_unresolved_js_specifier(module_qn, specifier, target)
        if target.module_qn:
            # This binding is local to its declaration or callback. Keep the
            # import site without adding its name to the module's import map.
            targets[expression.start_byte] = target.module_qn
            self._record_js_side_effect_import(module_qn, target.module_qn, expression)

    def _parse_js_side_effect_calls(
        self, root_node: Node, module_qn: str, language_obj: Language | None
    ) -> None:
        # A statement that is only `require("./db")` or `import("./cache")`
        # (awaited or not), at any depth: the call's value is dropped, so it
        # is imported for its side effects (issue #3267). One under
        # `if (flag)` or in a function body loads the module as surely as a
        # bound `require` there, which the imports query already reads.
        # Statements binding the result are `_parse_js_require`'s.
        statements = self._js_call_statements(root_node, module_qn, language_obj)
        bindings: LocalBindings | None = None
        for statement in statements:
            if (call := _js_side_effect_call(statement)) is None:
                continue
            specifier, require = call
            if require is None and language_obj is not None:
                # The expression capture above includes bare import statements.
                continue
            if require is not None:
                # The global loader, or one Node's `createRequire` makes for
                # a file the module names, imports from where it resolves;
                # any other binding of `require` (a parameter, a local
                # helper, a replaced loader) is whatever it holds (Greptile
                # and CodeRabbit, PR #3284).
                bindings = bindings or LocalBindings(root_node)
                if (base := bindings.loader_base(require)) is None:
                    continue
                specifier = _rebased_js_specifier(specifier, base)
            target = self._resolve_js_import_target(
                specifier, module_qn, require is not None
            )
            self._note_unresolved_js_specifier(module_qn, specifier, target)
            if target.module_qn:
                self._record_js_side_effect_import(
                    module_qn, target.module_qn, statement
                )

    def _js_call_statements(
        self, root_node: Node, module_qn: str, language_obj: Language | None
    ) -> list[Node]:
        """The statements that are only a call, once each `import()` of the
        file is recorded."""
        if language_obj is None:
            return root_node.named_children
        captures = sorted_captures(
            get_query_cursor(
                get_cached_query(
                    language_obj,
                    "(expression_statement [(call_expression) (await_expression) (unary_expression)]) @statement"
                    " (call_expression function: (import)) @dynamic_import",
                )
            ),
            root_node,
        )
        for expression in captures.get("dynamic_import", []):
            self._parse_js_dynamic_import(expression, module_qn)
        return captures.get("statement", [])

    def _parse_js_ts_imports(
        self, captures: dict, module_qn: str, root_node: Node
    ) -> None:
        declarations: list[Node] = []
        bindings: LocalBindings | None = None
        for import_node in captures.get(cs.CAPTURE_IMPORT, []):
            if import_node.type == cs.TS_IMPORT_STATEMENT:
                self._parse_js_import_statement(import_node, module_qn)

            elif import_node.type in (
                cs.TS_LEXICAL_DECLARATION,
                cs.TS_VARIABLE_DECLARATION,
            ):
                bindings = self._parse_js_require(
                    import_node, module_qn, root_node, bindings
                )
                declarations.append(import_node)

            elif import_node.type == cs.TS_EXPORT_STATEMENT:
                source_module = self._parse_js_reexport(import_node, module_qn)
                self._record_js_export_bindings(import_node, module_qn, source_module)
        # Once every namespace of the file is bound, wherever it was written.
        for decl_node in declarations:
            self._parse_js_namespace_destructure(decl_node, module_qn)

        self._record_commonjs_export_bindings(root_node, module_qn)

    def _parse_js_namespace_destructure(
        self, decl_node: Node, current_module: str
    ) -> None:
        # `const { pad } = U` with `U` an imported binding reads `pad` out
        # of what `U` names: out of a whole module (`import * as U`,
        # `const U = require(...)`) that is the export, as `import { pad }`
        # would bind it (issue #3252); out of an imported object, its member.
        # Only at module level is `U` sure to be the import: in a function a
        # parameter or local can shadow it (`function run(U) {...}`), and a
        # function's locals would leak into the one map the module keeps.
        if not _js_at_module_level(decl_node):
            return
        bindings = self.import_mapping[current_module]
        for declarator in decl_node.children:
            if declarator.type != cs.TS_VARIABLE_DECLARATOR:
                continue
            name_node = declarator.child_by_field_name(cs.FIELD_NAME)
            value_node = declarator.child_by_field_name(cs.FIELD_VALUE)
            if name_node is None or value_node is None:
                continue
            # A plain name (`const x = U`) or an array pattern destructures
            # no key, and only a bare `U` can be the imported name itself.
            namespace = safe_decode_text(value_node)
            if not namespace or (module := bindings.get(namespace)) is None:
                continue
            is_package = namespace in self.js_ts_package_imports.get(current_module, ())
            is_member = self.binds_js_whole_module(
                current_module, namespace
            ) or self.is_js_member_import(current_module, namespace)
            for local, imported in _js_destructured_names(name_node):
                bindings[local] = f"{module}{cs.SEPARATOR_DOT}{imported}"
                self._record_import_site(current_module, local, decl_node, imported)
                self._note_js_package_import(current_module, local, is_package)
                self._note_js_member_import(current_module, local, is_member)

    def _record_commonjs_export_bindings(self, root_node: Node, module_qn: str) -> None:
        """Record what a CommonJS module publishes as its export table.

        `module.exports = { Svc }` is such a module's whole API, as its export
        statements are an ES module's, so the re-export walk follows only the
        names it publishes, never a binding it keeps to itself (CodeRabbit,
        PR #3355). A module with a value ES export keeps that table alone
        (`is_commonjs_module`).
        """
        if not is_commonjs_module(root_node):
            return
        # A name only a top-level `require` or `import` binds leads straight
        # to what it imports, so a nested declaration of the same name, which
        # registers under the module's qn too, cannot stand in for it. The
        # reader has already dropped a name anything else imports or declares.
        imports = self.import_mapping.get(module_qn, {})
        published: dict[str, JsExport] = {}
        for name, found in commonjs_export_bindings(root_node).items():
            if not found.imported:
                published[name] = JsExport(
                    f"{module_qn}{cs.SEPARATOR_DOT}{found.binding}", local=True
                )
            elif (target := imports.get(found.binding)) is not None:
                export_cls = (
                    JsMemberExport
                    if self.is_js_member_import(module_qn, found.binding)
                    else JsExport
                )
                published[name] = export_cls(target, local=False)
        if published:
            self.js_export_bindings.setdefault(module_qn, {}).update(published)

    def _js_governing_config(self, current_module: str) -> TsconfigRules | None:
        return self.tsconfig_rules.nearest(
            self._js_module_directory_parts(current_module)[1:]
        )

    @staticmethod
    def _strip_js_extension(import_path: str) -> str:
        # An ESM RELATIVE specifier may carry an explicit extension
        # (`./b.js`); the module qn never does, so keeping it poisons the
        # import map AND the IMPORTS edge with a phantom `.js` segment
        # (issue #652). Bare package specifiers are exempt: a package can
        # legitimately be NAMED with the extension (p5.js, highlight.js).
        if import_path.endswith(cs.COMPONENT_EXTENSIONS):
            return import_path
        for ext in cs.JS_TS_ALL_EXTENSIONS:
            if import_path.endswith(ext) and len(import_path) > len(ext):
                return import_path[: -len(ext)]
        return import_path

    @staticmethod
    def _js_base_url_path(import_path: str, base: str | None) -> str | None:
        if base is None:
            return None
        joined = posixpath.normpath(f"{base}{import_path}")
        if joined == cs.PATH_PARENT_DIR or joined.startswith(
            f"{cs.PATH_PARENT_DIR}{cs.SEPARATOR_SLASH}"
        ):
            return None
        return joined

    def _js_module_rel_on_disk(self, normalized: str) -> str | None:
        """The repo-relative module this path names on disk, or None.

        A JS/TS specifier names either the file itself (with any of the module
        extensions) or a directory holding an `index` entry point. Shared by
        the tsconfig-alias resolver and the unresolved-specifier probe so the
        two cannot disagree about what "exists" means.
        """
        # A name that is not UTF-8 is one the walk leaves out (#3722): the
        # module it would name holds a surrogate no hand-off file can write.
        if not is_utf8_name(normalized):
            return None
        # Never raises: `Path.is_file` and `is_dir` did on Python 3.12 and
        # 3.13 inside a folder cgr may not enter, and the import parse lost
        # every import of the file (#3750).
        if normalized.endswith(cs.COMPONENT_EXTENSIONS):
            return normalized if is_regular_file(self.repo_path / normalized) else None
        if any(
            is_regular_file(self.repo_path / f"{normalized}{ext}")
            for ext in cs.JS_TS_MODULE_EXTENSIONS
        ):
            return normalized
        for extension in cs.COMPONENT_EXTENSIONS:
            candidate = f"{normalized}{extension}"
            if is_regular_file(self.repo_path / candidate):
                return candidate
        directory = self.repo_path / normalized
        if os.path.isdir(directory) and any(
            is_regular_file(directory / f"{cs.JS_INDEX_STEM}{ext}")
            for ext in cs.JS_TS_MODULE_EXTENSIONS
        ):
            return f"{normalized}{cs.SEPARATOR_SLASH}{cs.JS_INDEX_STEM}"
        return None

    def note_unresolved(self, module_qn: str, name: str) -> None:
        """Record that `module_qn` referenced `name` and could not resolve it
        (issue #1568). Any pass may call this; the set is cleared when the
        module is parsed again, so it always describes the current source."""
        if name:
            self.unresolved_references.setdefault(module_qn, set()).add(name)

    def _note_unresolved_js_specifier(
        self, module_qn: str, specifier: str, target: JsImportTarget
    ) -> None:
        """Record a specifier that names nothing on disk yet (issue #1714).

        A relative one that resolves nowhere has its edge dropped, so it has
        no persisted row at all. A bare one (`lodash`) is an external package
        and becomes a real IMPORTS edge to an ExternalModule, but under its
        dotted name, which no added file's path spells: a bare one is kept
        when a project rule maps it to a path where no file is yet
        (`JsImportTarget.awaits_file`), so adding that file re-parses the
        importer as a fresh index would resolve it.

        The literal text is stored, not the derived qn: the qn is what the
        dropped edge would have used, while the specifier is what the source
        wrote and what a later-created file must be matched against.
        """
        if not specifier.startswith(cs.PATH_CURRENT_DIR):
            if target.awaits_file:
                self.unresolved_specifiers.setdefault(module_qn, set()).add(specifier)
            return
        parts = self._js_relative_target_parts(specifier, module_qn)
        if len(parts) < 2 or parts[0] != self.project_name:
            # Escapes the project (`../../outside`), so no file this repo can
            # create would ever satisfy it.
            return
        # Joined from the path segments, not re-split from the dotted qn:
        # `users.service` is one file name, not a `users/` directory.
        rel = cs.SEPARATOR_SLASH.join(parts[1:])
        if self._js_module_rel_on_disk(rel) is not None:
            return
        self.unresolved_specifiers.setdefault(module_qn, set()).add(specifier)

    def _js_module_directory_parts(self, module_qn: str) -> list[str]:
        """The project name plus the importer's directory, one part per segment.

        Read from the module's FILE when it is known. A dotted stem keeps its
        dots in the qn (`url.test.ts` is `proj.src.url.test`, as a dotted C#
        stem is under `module_directory_qn`), so dropping the qn's last
        segment lands inside the file name (`proj.src.url`) and every
        relative specifier resolved from there misses (issue #2565). The path
        also keeps a dotted DIRECTORY (`v1.2/`) as the single segment the
        on-disk probe needs.
        """
        file_path = self.module_qn_to_file_path.get(module_qn)
        if file_path is not None:
            try:
                rel_dir = cached_relative_path(file_path, self.repo_path).parent
            except ValueError:
                rel_dir = None
            if rel_dir is not None:
                return [self.project_name, *rel_dir.parts]
        return module_qn.split(cs.SEPARATOR_DOT)[:-1]

    def _js_relative_target_parts(self, import_path: str, module_qn: str) -> list[str]:
        # A relative specifier applied to the importer's directory; the first
        # part is the project name unless `..` climbed out of the project.
        current_parts = self._js_module_directory_parts(module_qn)
        for part in self._strip_js_extension(import_path).split(cs.SEPARATOR_SLASH):
            if part == cs.PATH_CURRENT_DIR:
                continue
            if part == cs.PATH_PARENT_DIR:
                if current_parts:
                    current_parts.pop()
            elif part:
                current_parts.append(part)
        return current_parts

    def _resolve_js_module_path(
        self, import_path: str, current_module: str, require: bool = False
    ) -> str:
        return self._resolve_js_import_target(
            import_path, current_module, require
        ).module_qn

    def _js_workspace_import_in_batch(
        self,
        memo: JsWorkspaceMemo,
        import_path: str,
        require: bool,
        conditions: frozenset[str],
    ) -> str | None:
        # Kept in `memo`, one batch of a reader's requests, never in pass 2's
        # cache: a rows-only sync asks for one package from every importer,
        # and each lookup reads and parses the manifest again (#4003 review).
        key = (import_path, require, conditions)
        if key not in memo:
            memo[key] = resolve_js_workspace_import(
                self.js_workspace_packages,
                import_path,
                self.repo_path,
                require,
                conditions,
            )
        return memo[key]

    def _resolve_js_bare_import_target(
        self,
        import_path: str,
        current_module: str,
        require: bool,
        *,
        cached: bool = True,
        workspace_memo: JsWorkspaceMemo | None = None,
    ) -> JsImportTarget:
        if module_rel := self._js_bare_module_rel(
            import_path,
            current_module,
            require,
            cached=cached,
            workspace_memo=workspace_memo,
        ):
            dotted = module_rel.replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT)
            return JsImportTarget(
                f"{self.project_name}{cs.SEPARATOR_DOT}{dotted}", False
            )
        return JsImportTarget(
            import_path.replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT),
            not _has_aliased_scheme(import_path),
            self._js_rule_names_path(import_path, current_module),
        )

    def _js_bare_module_rel(
        self,
        import_path: str,
        current_module: str,
        require: bool,
        *,
        cached: bool = True,
        workspace_memo: JsWorkspaceMemo | None = None,
    ) -> str | None:
        # The repo-relative module, without extension, a bare specifier names
        # in the project, or None. TypeScript tries `baseUrl` after `paths`
        # and before node_modules, which the workspace mapping stands in for.
        # A reader beside the import pass (the Rust engine's preview) reads
        # files after pass 2 did, so it can meet a specifier pass 2 never
        # looked up; a miss it cached would outlive the file being made, and
        # the next run of a retained updater would bind the name as external
        # (#3990 review). It looks the package up afresh, once per batch of
        # its requests when it hands one in (`workspace_memo`).
        config = self._js_governing_config(current_module)
        for path in self._js_rule_paths(import_path, current_module, config):
            if (module := self._js_module_rel_on_disk(path)) is not None:
                return module
        if cached:
            lookup = self._map_js_workspace_import
        else:
            memo: JsWorkspaceMemo = {} if workspace_memo is None else workspace_memo
            lookup = partial(self._js_workspace_import_in_batch, memo)
        return lookup(
            import_path,
            require,
            frozenset() if config is None else config.custom_conditions,
        )

    def _js_rule_paths(
        self, import_path: str, current_module: str, config: TsconfigRules | None
    ) -> list[str]:
        paths = self._js_config_paths(import_path, config)
        if import_path.startswith(cs.SVELTE_LIB_PREFIX) and (
            current_module.endswith(cs.EXT_SVELTE)
            or import_path.endswith(cs.EXT_SVELTE)
        ):
            parts = self._js_module_directory_parts(current_module)[1:]
            if cs.JS_SOURCE_DIR in parts:
                source = parts[: len(parts) - parts[::-1].index(cs.JS_SOURCE_DIR)]
                base = cs.SEPARATOR_SLASH.join([*source, cs.SVELTE_LIB_DIRECTORY])
                if library := self._js_base_url_path(
                    import_path.removeprefix(cs.SVELTE_LIB_PREFIX), base
                ):
                    paths.append(library)
        return paths

    def _js_config_paths(
        self, import_path: str, config: TsconfigRules | None
    ) -> list[str]:
        if config is None:
            return []
        candidates = sorted(
            tc.ts_alias_candidates(import_path, config.aliases),
            key=lambda c: c[0],
            reverse=True,
        )
        paths = [
            normalized
            for _, raw_path in candidates
            if (normalized := tc.ts_alias_target(raw_path)) is not None
        ]
        if (based := self._js_base_url_path(import_path, config.base_url)) is not None:
            paths.append(based)
        return paths

    def _js_rule_names_path(self, import_path: str, current_module: str) -> bool:
        # Whether a project rule maps the bare specifier to a path in the
        # repository, a file there or not (`JsImportTarget.awaits_file`).
        return bool(
            self._js_rule_paths(
                import_path, current_module, self._js_governing_config(current_module)
            )
        ) or names_js_workspace_package(self.js_workspace_packages, import_path)

    def js_packages_holding(self, modules: Collection[str]) -> list[tuple[str, Path]]:
        """The workspace packages whose folder holds one of `modules`
        (repo-relative, without extension): the only ones a specifier can
        name one of them through, whatever their `exports` say."""
        holding: list[tuple[str, Path]] = []
        for name, directory in self.js_workspace_packages:
            folder = directory.relative_to(self.repo_path).as_posix()
            prefix = (
                "" if folder == cs.PATH_CURRENT_DIR else f"{folder}{cs.SEPARATOR_SLASH}"
            )
            if any(module.startswith(prefix) for module in modules):
                holding.append((name, directory))
        return holding

    def js_bare_specifier_names(
        self,
        specifier: str,
        module_qn: str,
        modules: Collection[str],
        packages: list[tuple[str, Path]],
    ) -> bool:
        """Whether the bare `specifier`, written in `module_qn`, names one of
        `modules` (repo-relative, without extension) now, under either module
        system's `exports` conditions: a recorded specifier does not say
        which it was written for.

        The disk is read only when a rule can reach one of them: a `paths`
        alias or `baseUrl` mapping the specifier to its path, or to the
        folder it is the `index` of, or a package of `packages`
        (`js_packages_holding`) the specifier names. A sync adds a few
        files, and a `baseUrl` records every bare specifier of the files it
        governs, so most are settled by their text.
        """
        reachable = any(
            path in modules
            or any(f"{path}{ext}" in modules for ext in cs.COMPONENT_EXTENSIONS)
            or f"{path}{cs.SEPARATOR_SLASH}{cs.JS_INDEX_STEM}" in modules
            for path in self._js_rule_paths(
                specifier, module_qn, self._js_governing_config(module_qn)
            )
        ) or names_js_workspace_package(packages, specifier)
        return reachable and any(
            self._js_bare_module_rel(specifier, module_qn, require) in modules
            for require in (False, True)
        )

    def _resolve_js_import_target(
        self,
        import_path: str,
        current_module: str,
        require: bool = False,
        *,
        mark_missing: bool = True,
        workspace_memo: JsWorkspaceMemo | None = None,
    ) -> JsImportTarget:
        if target := self.ts_bindings.imported_module(
            current_module, import_path, require
        ):
            return JsImportTarget(*target)
        if not import_path.startswith(cs.PATH_CURRENT_DIR):
            return self._resolve_js_bare_import_target(
                import_path,
                current_module,
                require,
                cached=mark_missing,
                workspace_memo=workspace_memo,
            )
        parts = self._js_relative_target_parts(import_path, current_module)
        # An explicit extension (`./fmt.js`) names a file, never a directory.
        if self._strip_js_extension(import_path) == import_path:
            return JsImportTarget(self._js_directory_index_qn(parts), False)
        module_qn = cs.SEPARATOR_DOT.join(parts)
        if not mark_missing:
            # A reader beside the import pass (the Rust engine's preview)
            # leaves the marks call resolution reads as that pass left them:
            # a file made since would clear one, and a call through the
            # specifier would then reach the directory's index.
            return JsImportTarget(module_qn, False)
        if self._js_names_directory_only(parts):
            self._js_missing_file_modules.add(module_qn)
        else:
            # The file exists now: a watcher run read it again.
            self._js_missing_file_modules.discard(module_qn)
        return JsImportTarget(module_qn, False)

    def _js_names_directory_only(self, parts: list[str]) -> bool:
        # Whether the project path `parts` spells has no module file of its
        # own, only a directory's `index`.
        if len(parts) < 2 or parts[0] != self.project_name:
            return False
        rel = cs.SEPARATOR_SLASH.join(parts[1:])
        on_disk = self._js_module_rel_on_disk(rel)
        return on_disk is not None and on_disk != rel

    def _js_directory_index_qn(self, parts: list[str]) -> str:
        """`./fmt` as Node and TypeScript resolve it: `fmt.ts`/`fmt.js` when
        one exists, else the directory's `fmt/index.*` (issue #3249).

        Without the `index` leaf a named import was recorded under
        `<dir>.fmt.pad`, a qn no definition has, so every call through it
        bound by name while the explicit `./fmt/index` bound exactly.
        """
        module_qn = cs.SEPARATOR_DOT.join(parts)
        if len(parts) < 2 or parts[0] != self.project_name:
            return module_qn
        # Joined from the path segments, not re-split from the dotted qn:
        # `users.service` is one file name, not a `users/` directory.
        rel = cs.SEPARATOR_SLASH.join(parts[1:])
        on_disk = self._js_module_rel_on_disk(rel)
        if on_disk is None or on_disk == rel:
            return module_qn
        dotted = on_disk.replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT)
        return f"{self.project_name}{cs.SEPARATOR_DOT}{dotted}"

    def _record_js_default_import(
        self,
        child: Node,
        clause_node: Node,
        source_module: str,
        current_module: str,
        is_aliased_scheme: bool,
        is_package: bool,
    ) -> None:
        statement = clause_node.parent or clause_node
        imported_name = safe_decode_with_fallback(child)
        is_require = clause_node.type == cs.TS_IMPORT_REQUIRE_CLAUSE
        suffix = (
            cs.IMPORT_EXPORT_ASSIGNMENT_SUFFIX
            if is_require
            else cs.IMPORT_DEFAULT_SUFFIX
        )
        site_name = (
            cs.TS_EXPORT_ASSIGNMENT_TOKEN if is_require else cs.TS_EXPORT_DEFAULT
        )
        self.import_mapping[current_module][imported_name] = f"{source_module}{suffix}"
        self._record_import_site(current_module, imported_name, statement, site_name)
        self._note_js_bare_import(current_module, imported_name, is_aliased_scheme)
        self._note_js_package_import(current_module, imported_name, is_package)
        self._note_js_member_import(current_module, imported_name, False)
        logger.debug(
            "JS default import: {name} -> {module}{suffix}",
            name=imported_name,
            module=source_module,
            suffix=suffix,
        )

    def _parse_js_import_clause(
        self,
        clause_node: Node,
        source_module: str,
        current_module: str,
        is_aliased_scheme: bool = False,
        is_package: bool = False,
    ) -> None:
        # The clause's parent is the import statement whose span the edge
        # records; the clause alone would drop the `from '...'` half.
        statement = clause_node.parent or clause_node
        for child in clause_node.children:
            if child.type == cs.TS_IDENTIFIER:
                self._record_js_default_import(
                    child,
                    clause_node,
                    source_module,
                    current_module,
                    is_aliased_scheme,
                    is_package,
                )

            elif child.type == cs.TS_NAMED_IMPORTS:
                for grandchild in child.children:
                    if grandchild.type == cs.TS_IMPORT_SPECIFIER:
                        self._record_js_named_import(
                            grandchild,
                            source_module,
                            current_module,
                            statement,
                            is_aliased_scheme,
                            is_package,
                        )

            elif child.type == cs.TS_NAMESPACE_IMPORT:
                self._record_js_namespace_import(
                    child, source_module, current_module, statement, is_package
                )

    def _note_js_bare_import(
        self, current_module: str, local_name: str, is_aliased_scheme: bool
    ) -> None:
        if is_aliased_scheme:
            self.js_ts_bare_imports.setdefault(current_module, set()).add(local_name)

    def _note_js_package_import(
        self, current_module: str, local_name: str, is_package: bool
    ) -> None:
        # The last binding of a name wins, as it does in import_mapping: a
        # second `var UI = require("./ui")` makes `UI` the project module's.
        if is_package:
            self.js_ts_package_imports.setdefault(current_module, set()).add(local_name)
        elif names := self.js_ts_package_imports.get(current_module):
            names.discard(local_name)

    def _note_js_member_import(
        self, current_module: str, local_name: str, is_member: bool
    ) -> None:
        if is_member:
            self.js_member_imports.setdefault(current_module, set()).add(local_name)
        elif names := self.js_member_imports.get(current_module):
            names.discard(local_name)

    def is_js_member_import(self, module_qn: str, local_name: str) -> bool:
        """Whether `local_name` in `module_qn` was bound by destructuring a
        property out of a CommonJS `require()` or module object."""
        return local_name in self.js_member_imports.get(module_qn, ())

    def _record_js_named_import(
        self,
        specifier: Node,
        source_module: str,
        current_module: str,
        statement: Node,
        is_aliased_scheme: bool,
        is_package: bool,
    ) -> None:
        name_node = specifier.child_by_field_name(cs.FIELD_NAME)
        if not name_node:
            return
        alias_node = specifier.child_by_field_name(cs.FIELD_ALIAS)
        imported_name = safe_decode_with_fallback(name_node)
        local_name = (
            safe_decode_with_fallback(alias_node) if alias_node else imported_name
        )
        self.import_mapping[current_module][local_name] = (
            f"{source_module}{cs.SEPARATOR_DOT}{imported_name}"
        )
        self._record_import_site(current_module, local_name, statement, imported_name)
        self._note_js_bare_import(current_module, local_name, is_aliased_scheme)
        self._note_js_package_import(current_module, local_name, is_package)
        self._note_js_member_import(current_module, local_name, False)
        logger.debug(
            "JS named import: {local} -> {module}.{name}",
            local=local_name,
            module=source_module,
            name=imported_name,
        )

    def _record_js_namespace_import(
        self,
        namespace_node: Node,
        source_module: str,
        current_module: str,
        statement: Node,
        is_package: bool,
    ) -> None:
        identifier = next(
            (c for c in namespace_node.children if c.type == cs.TS_IDENTIFIER), None
        )
        if identifier is None:
            return
        namespace_name = safe_decode_with_fallback(identifier)
        self.import_mapping[current_module][namespace_name] = source_module
        self._record_import_site(
            current_module,
            namespace_name,
            statement,
            cs.IMPORTED_NAME_WILDCARD,
        )
        self._note_js_package_import(current_module, namespace_name, is_package)
        self._note_js_member_import(current_module, namespace_name, False)
        logger.debug(
            "JS namespace import: {name} -> {module}",
            name=namespace_name,
            module=source_module,
        )

    def _parse_js_require(
        self,
        decl_node: Node,
        current_module: str,
        root_node: Node,
        bindings: LocalBindings | None,
    ) -> LocalBindings | None:
        for declarator in decl_node.children:
            if declarator.type != cs.TS_VARIABLE_DECLARATOR:
                continue
            name_node = declarator.child_by_field_name(cs.FIELD_NAME)
            value_node = declarator.child_by_field_name(cs.FIELD_VALUE)
            if name_node is None or value_node is None:
                continue
            value_node, member = _js_required_member(value_node)
            if member and name_node.type != cs.TS_IDENTIFIER:
                continue
            if (required := _js_required_module(value_node)) is None:
                continue
            loader, specifier = required
            bindings = bindings or LocalBindings(root_node)
            if (base := bindings.loader_base(loader)) is None:
                continue
            specifier = _rebased_js_specifier(specifier, base)
            self._bind_js_require(
                name_node, specifier, decl_node, current_module, member
            )
        return bindings

    def _bind_js_require(
        self,
        name_node: Node,
        require_text: str,
        decl_node: Node,
        current_module: str,
        member: str | None,
    ) -> None:
        # A CommonJS `require()` reads a dual-package exports map from the
        # require side.
        target = self._resolve_js_import_target(require_text, current_module, True)
        resolved_module = target.module_qn
        self._note_unresolved_js_specifier(current_module, require_text, target)
        if name_node.type == cs.TS_IDENTIFIER:
            if member:
                resolved_module = f"{resolved_module}{cs.SEPARATOR_DOT}{member}"
            var_name = safe_decode_with_fallback(name_node)
            self.import_mapping[current_module][var_name] = resolved_module
            self._record_import_site(current_module, var_name, decl_node, member)
            self._note_js_package_import(current_module, var_name, target.is_package)
            self._note_js_member_import(current_module, var_name, member is not None)
            logger.debug(ls.IMP_JS_REQUIRE, var=var_name, module=resolved_module)
        elif name_node.type == cs.TS_OBJECT_PATTERN:
            # `const { writeFileSync } = require('fs')` / `{ x: y }`: bind each
            # local to module.imported, mirroring how ESM named imports resolve.
            for local, imported in _js_destructured_names(name_node):
                full = f"{resolved_module}{cs.SEPARATOR_DOT}{imported}"
                self.import_mapping[current_module][local] = full
                self._record_import_site(current_module, local, decl_node, imported)
                self._note_js_package_import(current_module, local, target.is_package)
                self._note_js_member_import(current_module, local, True)
                logger.debug(ls.IMP_JS_REQUIRE, var=local, module=full)

    def _js_statement_source(
        self, statement: Node, module_qn: str
    ) -> tuple[str, JsImportTarget] | None:
        # The statement's source string (`from './x'`) and what it resolves
        # to; None when the statement names no source at all.
        for child in statement.children:
            require = child.type == cs.TS_IMPORT_REQUIRE_CLAUSE
            literal = child.child_by_field_name(cs.FIELD_SOURCE) if require else child
            if literal is not None and literal.type == cs.TS_STRING:
                source_text = safe_decode_with_fallback(literal).strip("'\"")
                target = self._resolve_js_import_target(source_text, module_qn, require)
                self._note_unresolved_js_specifier(module_qn, source_text, target)
                return source_text, target
        return None

    def _parse_js_import_statement(self, import_node: Node, module_qn: str) -> None:
        source = self._js_statement_source(import_node, module_qn)
        if source is None:
            return
        source_text, target = source
        if not target.module_qn:
            return
        is_aliased_scheme = _has_aliased_scheme(source_text)
        if not any(
            child.type in (cs.TS_IMPORT_CLAUSE, cs.TS_IMPORT_REQUIRE_CLAUSE)
            and _js_clause_binds(child)
            for child in import_node.children
        ):
            # `import "./instrument"` or `import {} from "./instrument"`:
            # still an import of the module.
            self._record_js_side_effect_import(module_qn, target.module_qn, import_node)
            return
        for child in import_node.children:
            if child.type in (cs.TS_IMPORT_CLAUSE, cs.TS_IMPORT_REQUIRE_CLAUSE):
                self._parse_js_import_clause(
                    child,
                    target.module_qn,
                    module_qn,
                    is_aliased_scheme,
                    target.is_package,
                )

    def _parse_js_reexport(self, export_node: Node, current_module: str) -> str | None:
        # Only `export ... from "./x"` names a module, in its `source` field:
        # the string of `export default "./x"` or `export = "./x"` is the
        # value exported, and must not wait on a `./x` file.
        if export_node.child_by_field_name(cs.FIELD_SOURCE) is None:
            return None
        source = self._js_statement_source(export_node, current_module)
        source_module = source[1].module_qn if source is not None else None
        if not source_module:
            return None

        for child in export_node.children:
            if child.type == "*":
                wildcard_key = f"*{source_module}"
                self.import_mapping[current_module][wildcard_key] = source_module
                self._record_import_site(
                    current_module, wildcard_key, export_node, cs.IMPORTED_NAME_WILDCARD
                )
                logger.debug(
                    "JS namespace re-export: * -> {module}", module=source_module
                )
            elif child.type == cs.TS_EXPORT_CLAUSE:
                for grandchild in child.children:
                    if grandchild.type == cs.TS_EXPORT_SPECIFIER:
                        self._record_js_reexport_specifier(
                            grandchild, export_node, current_module, source_module
                        )
            elif child.type == "namespace_export":
                self._record_js_namespace_reexport(
                    child, export_node, current_module, source_module
                )
        return source_module

    def _record_js_namespace_reexport(
        self,
        namespace_export: Node,
        export_node: Node,
        current_module: str,
        source_module: str,
    ) -> None:
        namespace = _js_namespace_export_name(namespace_export)
        if not namespace:
            return
        # `export * as math from "./math"` publishes the whole module
        # as `math`. Only the coincidence of `lib` + `math` spelling
        # the `lib/math` directory made `math.add()` resolve before
        # (issue #3249).
        self.js_export_bindings.setdefault(current_module, {})[namespace] = (
            JsNamespaceExport(source_module, local=False)
        )
        # No local binding. A separate import of `math` in this barrel
        # keeps its target and site whichever statement comes first.
        site = _import_site_props(export_node, namespace, cs.IMPORTED_NAME_WILDCARD)
        self._js_unbound_imports.setdefault(current_module, []).append(
            (source_module, site)
        )

    def js_dynamic_import_targets(self, module_qn: str) -> list[str]:
        """The modules `module_qn` loads with a literal `import(...)`, whose
        names no import table holds: each is local to where it is bound."""
        return [
            target
            for target in self.js_dynamic_imports.get(module_qn, {}).values()
            if target
        ]

    def js_namespace_export_targets(self, module_qn: str) -> list[str]:
        """Target modules named by `export * as ns from ...` in `module_qn`."""
        return [
            export.target
            for export in self.js_export_bindings.get(module_qn, {}).values()
            if isinstance(export, JsNamespaceExport)
        ]

    def _record_js_reexport_specifier(
        self,
        specifier: Node,
        export_node: Node,
        current_module: str,
        source_module: str,
    ) -> None:
        name_node = specifier.child_by_field_name(cs.FIELD_NAME)
        if not name_node:
            return
        alias_node = specifier.child_by_field_name(cs.FIELD_ALIAS)
        original_name = safe_decode_with_fallback(name_node)
        exported_name = (
            safe_decode_with_fallback(alias_node) if alias_node else original_name
        )
        self.import_mapping[current_module][exported_name] = (
            f"{source_module}{cs.SEPARATOR_DOT}{original_name}"
        )
        self._record_import_site(
            current_module,
            exported_name,
            export_node,
            original_name,
        )
        self._note_js_member_import(current_module, exported_name, False)
        logger.debug(
            "JS re-export: {exported} -> {module}.{original}",
            exported=exported_name,
            module=source_module,
            original=original_name,
        )

    def binds_js_whole_module(self, module_qn: str, local_name: str) -> bool:
        """Whether `local_name` in `module_qn` is a JS/TS whole-module binding.

        A bare `require` or a namespace import maps the local to the module's
        own qn, not to an export of the module that qn's prefix names.
        """
        site = self._import_sites.get(module_qn, {}).get(local_name)
        return site is not None and _js_binds_whole_module(site)

    def js_import_site_start(
        self, module_qn: str, local_name: str
    ) -> tuple[int, int] | None:
        """1-based (line, col) where `local_name`'s import declaration begins."""
        site = self._import_sites.get(module_qn, {}).get(local_name)
        if site is None:
            return None
        line, col = _site_start(site)
        return (line, col) if line else None

    @staticmethod
    def names_js_aliased_scheme(qn: str) -> bool:
        """Whether a JS/TS import's target qn is a non-standard scheme's.

        `ext:alias/util.ts` keeps its scheme in the qn it maps to
        (`ext:alias.util.ts`), and names first-party code no file path does.
        """
        return _has_aliased_scheme(qn)

    def follow_js_reexports(
        self,
        qn: str,
        module_paths: Mapping[str, Path],
        function_registry: FunctionRegistryTrieProtocol,
        *,
        member: bool = False,
        require_exported: bool = False,
    ) -> str:
        """Where a JS/TS import of `qn` leads through the barrels re-exporting
        it; see `js_ts.reexports.follow_js_reexports`."""
        return follow_js_reexports(
            qn,
            self.import_mapping,
            self.js_export_bindings,
            module_paths,
            function_registry,
            self._js_missing_file_modules,
            member=member,
            member_imports=self.js_member_imports,
            require_exported=require_exported,
        )

    def js_whole_export(self, module_qn: str) -> str | None:
        """What a `require` of the JS/TS module `module_qn` holds, when one
        value is the whole module: the binding `module.exports = Base` names,
        as the export the re-export walk follows, else the function written
        there. None for a module that publishes names only."""
        if cs.TS_EXPORT_ASSIGNMENT_TOKEN in self.js_export_bindings.get(module_qn, {}):
            return f"{module_qn}{cs.IMPORT_EXPORT_ASSIGNMENT_SUFFIX}"
        return self.commonjs_direct_exports.get(module_qn)

    def follow_js_whole_export(
        self,
        qn: str,
        module_paths: Mapping[str, Path],
        function_registry: FunctionRegistryTrieProtocol,
    ) -> str | None:
        """The definition the JS/TS module `qn` is as a whole, through the
        modules that pass another one on whole; None when it is not one."""
        seen: set[str] = set()
        while (
            module := js_ts_module_qn(qn, module_paths)
        ) is not None and module not in seen:
            seen.add(module)
            whole = self.js_whole_export(module)
            if whole is None:
                return None
            qn = self.follow_js_reexports(whole, module_paths, function_registry)
        return qn if qn in function_registry else None

    def follow_module_reexports(
        self,
        qn: str,
        module_paths: Mapping[str, Path],
        function_registry: FunctionRegistryTrieProtocol,
        *,
        member: bool = False,
    ) -> str:
        """Where `qn` leads through the modules re-exporting it, by the rule
        of the language its module is written in.

        A JS/TS module passes on only what it exports: its own imports are
        not its exports (issue #2464), so a name a barrel only imports must
        not lead anywhere (#2560 follow-up). Every other module is followed
        through its import map.
        """
        module_qn, separator, _name = qn.rpartition(cs.SEPARATOR_DOT)
        if separator and js_ts_module_qn(module_qn, module_paths) is not None:
            return self.follow_js_reexports(
                qn, module_paths, function_registry, member=member
            )
        return follow_reexports(qn, self.import_mapping, function_registry)

    def follow_js_default_import(
        self,
        qn: str,
        module_paths: Mapping[str, Path],
        function_registry: FunctionRegistryTrieProtocol,
        *,
        member: bool = False,
    ) -> str:
        """The definition a default import names, or `qn` unchanged.

        `import Store from "./Store"` maps `Store` to `<module>.default`,
        where only an anonymous `export default class {}` is registered; the
        module's export table says which named class or function is its
        default. Read as `<module>.default`, a default-imported class typed
        nothing and was visible to no fallback (issue #3179).
        """
        if (
            not qn.endswith(
                (cs.IMPORT_DEFAULT_SUFFIX, cs.IMPORT_EXPORT_ASSIGNMENT_SUFFIX)
            )
            or qn in function_registry
        ):
            return qn
        followed = self.follow_js_reexports(
            qn, module_paths, function_registry, member=member
        )
        return followed if followed in function_registry else qn

    def _record_js_export_bindings(
        self, statement: Node, module_qn: str, source_module: str | None
    ) -> None:
        """Record what each name an `export` statement publishes stands for.

        `export { trim as strip }` and `export default upper` publish a local
        binding under a name no definition is registered under, and
        `export { add as plus } from "./add"` another module's export
        (issue #2464). Recording only exports keeps a barrel's private import
        of `foo` from standing in for the `foo` it exports through
        `export *`.
        """
        reexport = statement.child_by_field_name(cs.FIELD_SOURCE) is not None
        exported: dict[str, JsExport] = {}
        if not reexport and any(
            child.type == cs.TS_EXPORT_DEFAULT for child in statement.children
        ):
            if local := _js_default_export_local(statement):
                exported[cs.TS_EXPORT_DEFAULT] = JsExport(
                    f"{module_qn}{cs.SEPARATOR_DOT}{local}", local=True
                )
        if is_object_export_assignment(statement):
            # TypeScript lowers export = { ... } to module.exports. The
            # CommonJS reader records the members and their aliases, so
            # make its table the namespace an import assignment reads
            # under `=` without colliding with a `default` property.
            exported[cs.TS_EXPORT_ASSIGNMENT_TOKEN] = JsNamespaceExport(
                module_qn, local=False
            )
        for local, name in _js_export_specifiers(statement):
            if not reexport:
                exported[name] = JsExport(
                    f"{module_qn}{cs.SEPARATOR_DOT}{local}", local=True
                )
            elif source_module:
                exported[name] = JsExport(
                    f"{source_module}{cs.SEPARATOR_DOT}{local}", local=False
                )
        # An exported declaration is in the table too: `export *` passes on
        # a source's exports, not every function it defines (Greptile, PR
        # #2965).
        for name in _js_declared_export_names(statement):
            exported[name] = JsExport(
                f"{module_qn}{cs.SEPARATOR_DOT}{name}", local=True
            )
        if exported:
            self.js_export_bindings.setdefault(module_qn, {}).update(exported)

    def _parse_java_imports(self, captures: dict, module_qn: str) -> None:
        for import_node in captures.get(cs.CAPTURE_IMPORT, []):
            if import_node.type != cs.TS_IMPORT_DECLARATION:
                continue
            imported_path, is_static, is_wildcard = _java_import_shape(import_node)
            if imported_path:
                self._record_java_import(
                    import_node,
                    module_qn,
                    self._resolve_java_import_path(imported_path),
                    is_static,
                    is_wildcard,
                )

    def _record_java_import(
        self,
        import_node: Node,
        module_qn: str,
        resolved_path: str,
        is_static: bool,
        is_wildcard: bool,
    ) -> None:
        if is_static:
            self._record_java_static_import(module_qn, resolved_path, is_wildcard)
        if is_wildcard:
            logger.debug("Java wildcard import: {path}.*", path=resolved_path)
            self.import_mapping[module_qn][f"*{resolved_path}"] = resolved_path
            self._record_import_site(
                module_qn,
                f"*{resolved_path}",
                import_node,
                cs.IMPORTED_NAME_WILDCARD,
            )
            return
        imported_name = resolved_path.rsplit(cs.SEPARATOR_DOT, maxsplit=1)[-1]
        self.import_mapping[module_qn][imported_name] = resolved_path
        self._record_import_site(module_qn, imported_name, import_node, imported_name)
        logger.debug(
            "Java static import: {name} -> {path}"
            if is_static
            else "Java import: {name} -> {path}",
            name=imported_name,
            path=resolved_path,
        )

    def _record_java_static_import(
        self, module_qn: str, resolved_path: str, is_wildcard: bool
    ) -> None:
        # The on-demand form names the class itself; the single-member form
        # names one member past it.
        if is_wildcard:
            entry = JavaStaticImport(class_path=resolved_path, member=None)
        else:
            class_path, _, member = resolved_path.rpartition(cs.SEPARATOR_DOT)
            if not class_path:
                return
            entry = JavaStaticImport(class_path=class_path, member=member)
        self.java_static_imports.setdefault(module_qn, []).append(entry)

    @staticmethod
    def _csharp_using_target(import_node: Node) -> tuple[str, Node | None] | None:
        # `using Alias = Target;` marks the alias with a `name` field; the
        # imported path is then the OTHER name node. Plain/static/global
        # forms have no `name` field, so the sole name node is the path.
        name_types = (cs.TS_CSHARP_QUALIFIED_NAME, cs.TS_CSHARP_IDENTIFIER)
        alias_node = import_node.child_by_field_name(cs.TS_CSHARP_FIELD_NAME)
        target = None
        for child in import_node.children:
            if child.type in name_types and child != alias_node:
                target = child
        if target is None:
            return None
        imported_path = safe_decode_with_fallback(target)
        if not imported_path:
            return None
        return imported_path, alias_node

    def _record_csharp_static_import(
        self,
        import_node: Node,
        module_qn: str,
        imported_path: str,
        alias_node: Node | None,
        global_only: bool = False,
    ) -> None:
        # `using static` is marked by a literal `static` child; an alias
        # form (`using static X = N.T;`) is not a member import.
        modifiers = {child.type for child in import_node.children}
        if alias_node is not None or cs.TS_CSHARP_STATIC not in modifiers:
            return
        is_global = cs.TS_CSHARP_GLOBAL in modifiers
        if global_only and not is_global:
            return
        if is_global:
            self.csharp_global_static_imports.setdefault(module_qn, set()).add(
                imported_path
            )
        else:
            self.csharp_static_imports.setdefault(module_qn, set()).add(
                (self._csharp_enclosing_namespace(import_node), imported_path)
            )

    @staticmethod
    def _csharp_enclosing_namespace(node: Node) -> str:
        # The dotted name of the `namespace N { ... }` blocks around `node`,
        # outermost first. A file-scoped `namespace N;` covers the whole file,
        # so a directive under it is file-level and is not counted.
        parts: list[str] = []
        parent = node.parent
        while parent is not None:
            if parent.type == cs.TS_CSHARP_NAMESPACE_DECLARATION:
                name = safe_decode_with_fallback(
                    parent.child_by_field_name(cs.TS_CSHARP_FIELD_NAME)
                )
                if name:
                    parts.append(name)
            parent = parent.parent
        return cs.SEPARATOR_DOT.join(reversed(parts))

    def _collect_csharp_global_static_imports(self, root: Node, module_qn: str) -> None:
        # A `global using` must precede every other member of the file, so
        # the directives are direct children of the compilation unit.
        for import_node in root.children:
            if import_node.type != cs.TS_CSHARP_USING_DIRECTIVE:
                continue
            if parsed := self._csharp_using_target(import_node):
                imported_path, alias_node = parsed
                self._record_csharp_static_import(
                    import_node, module_qn, imported_path, alias_node, global_only=True
                )
                self._record_csharp_global_using(
                    import_node, module_qn, imported_path, alias_node
                )

    def _record_csharp_global_using(
        self,
        import_node: Node,
        module_qn: str,
        imported_path: str,
        alias_node: Node | None,
    ) -> None:
        # `global using N;`: a namespace every file of the compilation
        # imports, whose extension methods are in scope everywhere.
        modifiers = {child.type for child in import_node.children}
        if (
            alias_node is None
            and cs.TS_CSHARP_GLOBAL in modifiers
            and cs.TS_CSHARP_STATIC not in modifiers
        ):
            self.csharp_global_usings.setdefault(module_qn, set()).add(imported_path)

    def _parse_csharp_imports(self, captures: dict, module_qn: str) -> None:
        for import_node in captures.get(cs.CAPTURE_IMPORT, []):
            if import_node.type != cs.TS_CSHARP_USING_DIRECTIVE:
                continue
            parsed = self._csharp_using_target(import_node)
            if parsed is None:
                continue
            imported_path, alias_node = parsed
            if alias_node is not None and alias_node.text:
                local_name = safe_decode_with_fallback(alias_node)
            else:
                local_name = imported_path.split(cs.SEPARATOR_DOT)[-1]
            self.import_mapping[module_qn][local_name] = imported_path
            self._record_csharp_static_import(
                import_node, module_qn, imported_path, alias_node
            )
            self._record_csharp_global_using(
                import_node, module_qn, imported_path, alias_node
            )
            self._record_import_site(
                module_qn,
                local_name,
                import_node,
                imported_path.split(cs.SEPARATOR_DOT)[-1],
            )
            logger.debug(
                "C# using: {name} -> {path}", name=local_name, path=imported_path
            )

    def reset_java_path_caches(self, file_keys: Iterable[str] = ()) -> None:
        self._java_source_root_prefix_cached.cache_clear()
        self._java_module_prefixes.clear()
        # The run's eligible paths include unchanged siblings and exclude
        # ignored trees. Prefer main over test, then a stable module order.
        sources = sorted(key for key in file_keys if key.endswith(cs.EXT_JAVA))
        for root in cs.JAVA_MAVEN_SOURCE_ROOTS:
            marker = cs.SEPARATOR_SLASH.join(("", *root, ""))
            for key in sources:
                module, match, target = key.rpartition(marker)
                if not match:
                    continue
                prefix = (module + match).replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT)
                name = target.removesuffix(cs.EXT_JAVA).replace(
                    cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT
                )
                self._java_module_prefixes.setdefault(name, prefix)
                package, dot, _ = name.rpartition(cs.SEPARATOR_DOT)
                if package:
                    wildcard = f"{package}{dot}{cs.IMPORTED_NAME_WILDCARD}"
                    self._java_module_prefixes.setdefault(wildcard, prefix)

    def reset_julia_path_caches(self) -> None:
        # Same contract as reset_rust_path_caches: the stem and declared-
        # module indices are filesystem-derived, so files added or removed
        # between runs must not keep resolving against the old layout.
        self._julia_file_stems = None
        self._julia_declared = None
        self._julia_scope_declared = None

    def reset_systemverilog(self) -> None:
        self.systemverilog = SystemVerilogProject()

    def reset_lean_caches(self) -> None:
        # Same contract as reset_rust_path_caches: the module index and the
        # lakefile checks are read from the files on disk, and the name
        # index from the registry, both as they were when first asked.
        if self._lean_names is not None:
            self._lean_names.reset()

    @property
    def lean_names(self) -> LeanNames:
        """What a Lean name or import refers to, across the project."""
        if self._lean_names is None:
            self._lean_names = LeanNames(
                self.repo_path,
                self.module_qn_to_file_path,
                self.function_registry,
                self.import_mapping,
                self._lean_private_imports,
                self.lean_declaration_modules,
            )
        return self._lean_names

    def _parse_lean_imports(self, captures: dict, module_qn: str) -> None:
        # `import A.B.C` (with `public`, `meta` or `all`) names a module by
        # its dotted path and binds no local name: everything the module
        # declares is visible under its own full name. The path is kept as
        # written; which file it is, if any, is settled once every file is
        # known (_flush_lean_import).
        for statement in captures.get(cs.CAPTURE_IMPORT, []):
            if statement.type != cs.TS_LEAN_IMPORT:
                continue
            path = next(iter(statement.children_by_field_name("module")), None)
            dotted = lean_utils.lean_node_name(path) if path is not None else None
            if not dotted:
                continue
            self.import_mapping.setdefault(module_qn, {})[dotted] = dotted
            self._record_import_site(module_qn, dotted, statement, dotted)
            if lean_utils.lean_import_is_private(statement):
                self._lean_private_imports.setdefault(module_qn, set()).add(dotted)

    def lean_import_targets(self, module_qn: str) -> list[str]:
        """The project modules a Lean module's imports name. Its map keeps
        each path as written (`import B`, not `proj.B`), so the incremental
        import walk, which follows module names, reads them through here."""
        path = self.module_qn_to_file_path.get(module_qn)
        if path is None or path.suffix != cs.EXT_LEAN:
            return []
        targets: list[str] = []
        for dotted in self.import_mapping.get(module_qn, {}).values():
            target = self.lean_names.module_for(dotted, module_qn)
            if target is not None and target != module_qn:
                targets.append(target)
        return targets

    def _flush_lean_import(self, entry: DeferredImportEdge) -> int:
        target = self.lean_names.module_for(entry.full_name, entry.module_qn)
        if target == entry.module_qn:
            return 0
        if target is not None:
            self._emit_import_edge(entry, cs.NodeLabel.MODULE, target)
            return 1
        if self.lean_names.is_ambiguous_import(entry.full_name):
            # The project holds the path under more than one root and
            # nothing says which this file means; neither is guessed, and
            # the import is not a library's either.
            self.note_unresolved(entry.module_qn, entry.full_name)
            return 0
        self.ensure_external_module_node(entry.full_name)
        self._emit_import_edge(entry, cs.NodeLabel.EXTERNAL_MODULE, entry.full_name)
        return 1

    def reset_dart_path_caches(self) -> None:
        # Same contract as reset_rust_path_caches: a pubspec added, removed
        # or renamed since the package map was built must be re-read.
        self._dart_packages = None

    @property
    def tsconfig_rules(self) -> TsconfigIndex:
        """The `paths`, `baseUrl` and `customConditions` of the repository's
        tsconfig and jsconfig files, read on first use."""
        if self._tsconfig_rules is None:
            self._tsconfig_rules = load_tsconfig_index(
                self.repo_path, self._js_workspace
            )
        return self._tsconfig_rules

    def _js_workspace(self) -> JsWorkspace:
        packages = self.js_workspace_packages
        return JsWorkspace(packages, [], self._js_workspace_manifests)

    @property
    def js_tsconfigs(self) -> tuple[TsconfigRules, ...]:
        """Expose the same configuration snapshot to the project index hand-off."""
        return self.tsconfig_rules.configs

    @property
    def js_workspace_packages(self) -> list[tuple[str, Path]]:
        """Every first-party package.json name and its folder, read on first
        use (`discover_js_workspace`)."""
        if self._js_workspace_packages is None:
            workspace = discover_js_workspace(self.repo_path)
            self._js_workspace_packages = workspace.packages
            self._js_workspace_manifests = workspace.manifests
            self._js_workspace_unread = frozenset(
                path.relative_to(self.repo_path).as_posix() for path in workspace.unread
            )
        return self._js_workspace_packages

    def _js_extended_configs(self) -> _ExtendedConfigs:
        # Asked of every edited file of a sync, most of them no config: the
        # chains alone answer it, without the rules read from them.
        if self._tsconfig_rules is not None:
            return self._tsconfig_rules.extended
        if self._tsconfig_extended is None:
            self._tsconfig_extended = _extended_configs(
                _ConfigReader(self.repo_path, self._js_workspace)
            )
        return self._tsconfig_extended

    def js_extended_config_digests(self) -> dict[str, str]:
        """Repo-relative extended tsconfig paths mapped to the content digests
        captured when the rule loader last read them."""
        return dict(self._js_extended_configs().digests)

    def js_observed_config_digests(self) -> dict[str, str]:
        """Non-empty digests of every tsconfig/extended base Pass 2 read."""
        if self._tsconfig_rules is None:
            return {}
        return dict(self._tsconfig_rules.observed_digests)

    def reads_js_resolution_config(self, key: str) -> bool:
        """Whether the rules a JS/TS import resolves by are read from the file
        at the repo-relative `key`, so that adding, deleting or editing it can
        move an import out of a file that did not change."""
        if _is_js_resolution_config(key):
            return True
        extended = self._js_extended_configs()
        # A walk cut at its budget names only part of its chain: any JSON file
        # may be one of the rest, and a refresh too many is safe.
        return key in extended.keys or (
            extended.cut and PurePosixPath(key).suffix == cs.TSCONFIG_EXTENSION
        )

    def unread_js_resolution_configs(self) -> frozenset[str]:
        """The config files, repo-relative, that were there but could not be
        read when the rules in use were read: tsconfig and jsconfig files and
        the found configs whose chains reached one, and package.json files;
        none while none are."""
        tsconfigs = (
            frozenset() if self._tsconfig_rules is None else self._tsconfig_rules.unread
        )
        return tsconfigs | self._js_workspace_unread

    def reset_js_resolution_rules(self) -> None:
        # A file `reads_js_resolution_config` names changed since the rules
        # were read: read them again on next use, and forget every specifier
        # the old ones resolved, which the memo holds.
        self._tsconfig_rules = None
        self._tsconfig_extended = None
        self._js_workspace_packages = None
        self._js_workspace_manifests = {}
        self._js_workspace_unread = frozenset()
        self.reset_js_path_caches()

    def reset_js_path_caches(self) -> None:
        # Same contract as reset_rust_path_caches: the workspace lookup
        # answers by the package entries and `exports` targets on disk, so a
        # held updater re-parsing an importer after one was deleted, added or
        # moved read the layout of the run that asked first. Only that run's
        # specifiers are lost: the next ones are read again once each.
        self._map_js_workspace_import.cache_clear()

    def reset_rust_path_caches(self) -> None:
        # The filesystem may have gained or lost files since the caches
        # were filled; called per run by GraphUpdater._process_files.
        self._rust_dir_listing.clear()
        self._rust_entry_mod_decls.clear()
        self._rust_module_mod_decls.clear()
        self._rust_redirect_parents = None
        self._rust_explicit_targets.clear()
        self._rust_auto_build_flags.clear()
        self._rust_auto_discovery_flags.clear()
        self._rust_workspace_crates = None
        self._rust_pkg_deps.clear()
        self._rust_dep_closures.clear()
        self._rust_qn_packages.clear()
        self._rust_dep_members.clear()
        self._rust_member_packages = None

    def refresh_rust_path_caches_for(self, file_path: Path, created: bool) -> None:
        # The realtime watcher re-parses through process_file without
        # entering _process_files, so each event re-observes exactly what
        # it can have changed: only a CREATE changes the file set (the
        # directory listing), a MODIFY changes at most the touched file's
        # own contents (entry declarations when it is an entry file, the
        # package's explicit targets when it is the manifest). A DELETE
        # deliberately refreshes nothing: an editor's atomic save or a
        # checkout storm deletes and recreates entry files within one
        # debounce window, and a sibling re-parsed mid-storm must not
        # bake the transient absence into its import map (the stale view
        # converges on the file's return or the next full run, exactly
        # as before the watcher refreshed at all).
        directory = file_path.parent
        self._note_rust_listing_delta(file_path, created)
        try:
            dir_parts = directory.relative_to(self.repo_path).parts
        except ValueError:
            return
        if file_path.suffix == cs.EXT_RS:
            self._evict_rust_module_decls(file_path, dir_parts)
        if self._is_rust_entry_file(file_path, dir_parts):
            self._refresh_rust_entry_decls(file_path, dir_parts)
        if file_path.name == cs.PKG_CARGO_TOML:
            self._rebuild_rust_manifest_caches()

    def _note_rust_listing_delta(self, file_path: Path, created: bool) -> None:
        directory = file_path.parent
        if (cached := self._rust_dir_listing.get(str(directory))) is not None and (
            created or (file_path.name not in cached and file_path.is_file())
        ):
            # Apply the event's own delta rather than re-observing: during
            # a storm the filesystem may transiently lack files this event
            # did not touch, and a re-listing would bake that absence. A
            # MODIFY whose file the cached listing lacks is a CREATE the
            # debounce layer coalesced away (dispatch keeps only the
            # latest pending event per path), so it applies the same delta,
            # event-locally like the entry-declaration refresh below: only
            # while the file is observably present, so a MODIFY processed
            # after the file's deletion never bakes in a dead name.
            self._rust_dir_listing[str(directory)] = cached | {file_path.name}

    def _evict_rust_module_decls(
        self, file_path: Path, dir_parts: tuple[str, ...]
    ) -> None:
        # Any .rs file may back a module and declare a redirect, so its
        # own entry is evicted rather than replaced: an unreadable file
        # then re-reads on the next access instead of caching a hole.
        module = (
            dir_parts
            if file_path.stem == cs.INDEX_MOD
            else (*dir_parts, file_path.stem)
        )
        for dir_backed in (False, True):
            for want_mods in (False, True):
                self._rust_module_mod_decls.pop((module, dir_backed, want_mods), None)
        # Whole-map, because the edit may have added or removed a
        # redirect naming any file at all, and a stale declarer keeps
        # `super::` in a file it no longer moves pointing at it.
        self._rust_redirect_parents = None

    def _is_rust_entry_file(self, file_path: Path, dir_parts: tuple[str, ...]) -> bool:
        directory = file_path.parent
        return (
            file_path.name in (cs.LIB_RS, cs.MAIN_RS)
            or file_path.name in self._rust_explicit_entry_files(tuple(dir_parts))
            or (
                file_path.name == f"{cs.RS_BUILD_STEM}{cs.EXT_RS}"
                and cs.PKG_CARGO_TOML in self._rust_dir_entries(directory)
                and self._rust_has_auto_build(tuple(dir_parts))
            )
        )

    def _refresh_rust_entry_decls(
        self, file_path: Path, dir_parts: tuple[str, ...]
    ) -> None:
        # File-scoped like the event itself, and REPLACED only on a
        # successful read: a storm can modify the entry and delete it
        # before a sibling re-parses, and an absent stem would send
        # _rust_entry_stem to its non-definitive fallback, letting the
        # item tie-break flip a definitive crate attribution.
        stems = self._rust_entry_mod_decls.get(tuple(dir_parts))
        # The watcher's own relevance filter only knows the built-in
        # ignores, so an `--exclude`d entry file still reaches here. Its
        # declarations must not enter the cache: `_rust_entry_decls`
        # gates its OWN reads, but returns whatever this path cached
        # before that gate ever runs (issue #1100).
        if stems is not None and self._rust_file_is_indexed(
            [*dir_parts, file_path.name]
        ):
            try:
                source = file_path.read_text(
                    encoding=cs.RS_ENCODING_UTF8, errors="ignore"
                )
            except OSError:
                pass
            else:
                top_level = _rs_top_level_only(_rs_strip_comments_and_strings(source))
                stems[file_path.stem] = _rs_entry_decls_of(top_level)

    def _rebuild_rust_manifest_caches(self) -> None:
        # A manifest edit can add, remove, or repoint explicit targets
        # anywhere in its package, and a CREATED manifest moves the
        # package boundary for every file below it, so the whole
        # target cache rebuilds. The entry-declaration map is DERIVED
        # from the target set: evict exactly the stems the fresh
        # manifests no longer back. lib/main keep their declarations
        # (and their storm protection) only while their kind's
        # discovery opt-out permits them — an edit flipping autolib or
        # autobins to false must leave the map exactly as a clean
        # index would (issue #1030 review).
        self._rust_explicit_targets.clear()
        self._rust_auto_build_flags.clear()
        self._rust_auto_discovery_flags.clear()
        self._rust_workspace_crates = None
        self._rust_pkg_deps.clear()
        self._rust_dep_closures.clear()
        self._rust_qn_packages.clear()
        self._rust_dep_members.clear()
        self._rust_member_packages = None
        for key, stems in self._rust_entry_mod_decls.items():
            allowed = {
                name[: -len(cs.EXT_RS)] for name in self._rust_explicit_entry_files(key)
            }
            auto_lib, auto_bins = self._rust_src_auto_entry_flags(list(key))
            if auto_lib:
                allowed.add(cs.LIB_RS[: -len(cs.EXT_RS)])
            if auto_bins:
                allowed.add(cs.MAIN_RS[: -len(cs.EXT_RS)])
            for stem in list(stems):
                if stem not in allowed:
                    stems.pop(stem, None)

    def drop_rust_module_import_state(self, module_qn: str) -> None:
        # Everything a file's parse contributed to the Rust import maps,
        # dropped so a re-parse rebuilds it or a deletion leaves nothing:
        # shadows (linger only when a parse aborted before its retraction
        # ran), pendings, the file's mod-scope registry entries, and the
        # committed fn-scope and inline-scope keys.
        self.retract_rust_mod_scope_uses(module_qn)
        self._rust_pending_fn_scope_uses.pop(module_qn, None)
        self._rust_pending_mod_scope_uses.pop(module_qn, None)
        self._rust_mod_scope_registry.pop(module_qn, None)
        self.rust_block_scope_imports.pop(module_qn, None)
        for _start, _end, items in self.rust_block_items.pop(module_qn, ()):
            self.rust_block_item_qns.difference_update(items.values())
        self.rust_self_module_imports.pop(module_qn, None)
        for key in self._rust_restricted_use_keys.pop(module_qn, ()):
            self.rust_restricted_use_names.pop(key, None)
        for key in self._rust_restricted_mod_keys.pop(module_qn, ()):
            self.rust_restricted_mod_names.pop(key, None)
        for key in self._rust_fn_scope_keys.pop(module_qn, ()):
            self.rust_fn_scope_imports.pop(key, None)
            self.rust_fn_scope_mod_imports.pop(key, None)
        for key in self._rust_inline_scope_keys.pop(module_qn, ()):
            self.import_mapping.pop(key, None)
        for key in self._rust_impl_self_path_keys.pop(module_qn, ()):
            self.rust_impl_self_paths.pop(key, None)
            self.rust_impl_trait_paths.pop(key, None)
            self.rust_borrowed_trait_args.discard(key)
            self.rust_impl_parameters.pop(key, None)

    def record_rust_impl_self_path(
        self,
        module_qn: str,
        impl_qn: str,
        written_path: str,
        trait: str | None = None,
        *,
        borrowed: bool = False,
        parameters: frozenset[str] = frozenset(),
    ) -> None:
        if borrowed:
            self.rust_borrowed_trait_args.add(impl_qn)
        if parameters:
            self.rust_impl_parameters[impl_qn] = parameters
        if trait:
            self.rust_impl_trait_paths[impl_qn] = trait
        self.rust_impl_self_paths.setdefault(impl_qn, set()).add(written_path)
        self._rust_impl_self_path_keys.setdefault(module_qn, set()).add(impl_qn)

    def record_rust_mod_visibility(
        self, module_qn: str, parent_qn: str, mod_name: str, mod_node: Node
    ) -> None:
        root = self._rust_use_visibility_root(mod_node, parent_qn)
        if root is None:
            if names := self.rust_restricted_mod_names.get(parent_qn):
                names.pop(mod_name, None)
            return
        self.rust_restricted_mod_names.setdefault(parent_qn, {})[mod_name] = root
        self._rust_restricted_mod_keys.setdefault(module_qn, set()).add(parent_qn)

    def _collect_rust_mod_visibilities(
        self, container: Node, module_qn: str, parent_qn: str
    ) -> None:
        for child in container.children:
            if child.type != cs.TS_RS_MOD_ITEM:
                continue
            name_node = child.child_by_field_name(cs.FIELD_NAME)
            mod_name = safe_decode_text(name_node) if name_node is not None else None
            if not mod_name:
                continue
            self.record_rust_mod_visibility(module_qn, parent_qn, mod_name, child)
            if (body := child.child_by_field_name(cs.FIELD_BODY)) is not None:
                self._collect_rust_mod_visibilities(
                    body,
                    module_qn,
                    f"{parent_qn}{cs.SEPARATOR_DOT}{mod_name}",
                )

    def _parse_rust_imports(
        self,
        captures: dict,
        module_qn: str,
        root_node: Node | None = None,
        parser: Parser | None = None,
    ) -> None:
        self.drop_rust_module_import_state(module_qn)
        if root_node is not None:
            self._collect_rust_mod_visibilities(root_node, module_qn, module_qn)
        imports = [
            node
            for node in captures.get(cs.CAPTURE_IMPORT, [])
            if node.type in cs.SPEC_RS_IMPORT_TYPES
        ]
        if (
            root_node is not None
            and parser is not None
            and (wrapped := macro_wrapped_uses(root_node, parser))
        ):
            # Written later wins a name, so keep the order of the file.
            imports = sorted([*imports, *wrapped], key=lambda node: node.start_point)
        for import_node in imports:
            self._parse_rust_use_declaration(import_node, module_qn)

    def _rust_use_targets(
        self, use_node: Node, module_qn: str
    ) -> Iterator[tuple[str, str, str]]:
        """Each name a declaration binds, its path as written and rewritten."""
        # An extern crate declaration explicitly names a dependency.
        # Only a use path can start at a same-named local module.
        extern = use_node.type == cs.TS_RS_EXTERN_CRATE_DECLARATION
        local_mods = frozenset() if extern else rs_utils.enclosing_mod_names(use_node)
        for name, path in rs_utils.extract_use_imports(use_node).items():
            resolved = self._rewrite_rust_local_use_path(path, module_qn, local_mods)
            # Only a workspace crate supplies a module we can follow.
            if not extern or resolved != path:
                yield name, path, resolved

    def _parse_rust_use_declaration(self, use_node: Node, module_qn: str) -> None:
        # super::/self:: are relative to the DECLARING module: a use inside
        # an inline `mod tests` block resolves against the inline-mod chain.
        # Its entries also STORE under the inline module's key: at file scope
        # they would shadow the file's own same-named items and rebind every
        # bare call in the file. A use inside a FUNCTION body shadows module
        # items only within that function, so it stores in the fn-scope map
        # under the function's REGISTERED qn (the caller's scope walk reads
        # it), while crate::/super::/self:: still resolve against the module
        # chain alone.
        # Resolution and storage follow different chains: crate::/super::/
        # self:: resolve against the MODULE chain alone, while the storage
        # key mirrors the registered-qn path (which keeps impl/trait/class
        # segments and skips functions).
        mod_parts = rs_utils.build_module_path(use_node)
        resolve_qn = (
            cs.SEPARATOR_DOT.join([module_qn, *mod_parts]) if mod_parts else module_qn
        )
        scope_node, scope_parts, pure_chain = rs_utils.rust_use_scope(use_node)
        effective_qn = (
            cs.SEPARATOR_DOT.join([module_qn, *scope_parts])
            if scope_parts
            else module_qn
        )
        sub_scope = scope_node is not None or scope_parts != []
        resolved_imports: dict[str, str] = {}
        for imported_name, full_path, resolved in self._rust_use_targets(
            use_node, resolve_qn
        ):
            if imported_name.startswith(cs.RS_SELF_MODULE_PREFIX):
                imported_name = imported_name[len(cs.RS_SELF_MODULE_PREFIX) :]
                # A `{self}` item binds a MODULE, which lives in Rust's type
                # namespace, so it is recorded where qualified `name::item`
                # resolution can find it whatever else claims the name.
                self.rust_self_module_imports.setdefault(effective_qn, {})[
                    imported_name
                ] = resolved
                if imported_name in self.import_mapping.get(effective_qn, {}):
                    # The one slot the shared map has is already taken by a
                    # binding from the other namespace, and evicting it would
                    # send that name's bare calls to the trie (issue #1054).
                    continue
            source_name = full_path.split(cs.SEPARATOR_DOUBLE_COLON)[-1]
            if not sub_scope and not self._rust_use_takes_file_slot(
                module_qn, imported_name, resolved, use_node, source_name
            ):
                continue
            resolved_imports[imported_name] = resolved
            site = self._record_import_site(
                effective_qn,
                imported_name,
                use_node,
                source_name,
                owner_qn=module_qn,
            )
            if sub_scope:
                # The generic deferral loop only reads the file-level map;
                # sub-scope imports still owe the file its IMPORTS edge.
                self.defer_import_edge(
                    module_qn, resolved, cs.SupportedLanguage.RUST, site=site
                )
            logger.debug(
                "Rust import: {name} -> {path}", name=imported_name, path=resolved
            )
        self._store_rust_use_imports(
            use_node,
            module_qn,
            effective_qn,
            scope_node,
            scope_parts,
            pure_chain,
            resolved_imports,
        )

    def _store_rust_use_imports(
        self,
        use_node: Node,
        module_qn: str,
        effective_qn: str,
        scope_node: Node | None,
        scope_parts: list[str] | None,
        pure_chain: bool,
        resolved_imports: dict[str, str],
    ) -> None:
        if scope_node is not None:
            self._record_rust_body_scope_use(scope_node, module_qn, resolved_imports)
            return
        if scope_parts is None:
            # No enclosing block could be attributed (defensive): no qn
            # scope corresponds to the use, and any key would serve a
            # real scope's readers. Keep only the IMPORTS edges.
            return
        self._record_rust_use_visibility(
            use_node, module_qn, effective_qn, resolved_imports
        )
        if not scope_parts:
            self.import_mapping.setdefault(effective_qn, {}).update(resolved_imports)
            return
        self._commit_rust_mod_scope_use(
            use_node, module_qn, effective_qn, pure_chain, resolved_imports
        )

    def _record_rust_use_visibility(
        self,
        use_node: Node,
        module_qn: str,
        effective_qn: str,
        resolved_imports: dict[str, str],
    ) -> None:
        # The map has one slot per name and the last `use` writing it wins,
        # so the slot's visibility follows the same writer.
        root = self._rust_use_visibility_root(use_node, effective_qn)
        if root is None:
            if names := self.rust_restricted_use_names.get(effective_qn):
                for name in resolved_imports:
                    names.pop(name, None)
            return
        self.rust_restricted_use_names.setdefault(effective_qn, {}).update(
            dict.fromkeys(resolved_imports, root)
        )
        self._rust_restricted_use_keys.setdefault(module_qn, set()).add(effective_qn)

    def _rust_use_visibility_root(
        self, use_node: Node, effective_qn: str
    ) -> str | None:
        # The module whose subtree alone sees what a `use` binds; None for a
        # plain `pub`, and for a restriction path that leaves the project,
        # which no glob of it can be outside of.
        path = rs_utils.use_visibility_path(use_node)
        if path is None:
            return None
        return self.rust_visibility_root(path, effective_qn)

    def rust_visibility_root(self, path: str, scope_qn: str) -> str | None:
        """The module whose subtree alone sees an item declared in `scope_qn`
        with its visibility restricted to `path` (`self`, `crate`, `super`,
        an `in` path); None for a path that leaves the project."""
        if path == cs.KEYWORD_SELF:
            return scope_qn
        root = self._rewrite_rust_local_use_path(path, scope_qn)
        project_prefix = f"{self.project_name}{cs.SEPARATOR_DOT}"
        if root == self.project_name or root.startswith(project_prefix):
            return root
        return None

    def _record_rust_body_scope_use(
        self, scope_node: Node, module_qn: str, resolved_imports: dict[str, str]
    ) -> None:
        if scope_node.type == cs.TS_RS_FUNCTION_ITEM:
            self._rust_pending_fn_scope_uses.setdefault(module_qn, []).append(
                (
                    scope_node.start_point[0] + 1,
                    scope_node.start_point[1],
                    resolved_imports,
                    False,
                )
            )
            return
        # A const/static initializer block: no qn scope, so the entry is
        # span-gated and answers only calls written inside the block, with
        # nested mod/fn/item-scope spans recorded so inner scopes' own
        # bindings keep precedence.
        mod_holes, fn_holes, item_scopes = rs_utils.rust_block_scope_holes(scope_node)
        self.rust_block_scope_imports.setdefault(module_qn, []).append(
            (
                scope_node.start_byte,
                scope_node.end_byte,
                resolved_imports,
                mod_holes,
                fn_holes,
                item_scopes,
            )
        )

    def _commit_rust_mod_scope_use(
        self,
        use_node: Node,
        module_qn: str,
        effective_qn: str,
        pure_chain: bool,
        resolved_imports: dict[str, str],
    ) -> None:
        # A sub-scope key may collide with a module the INDEXER registered
        # (a fn-local or cfg-twin Rust module file, or a same-named module
        # of another language, since the qn scheme is language-agnostic):
        # ownership is only knowable once every file is parsed, so the
        # permanent commit defers to finalise_rust_mod_scope_uses. The
        # entries still commit for THIS file's parse window (its own impl
        # ingestion resolves traits through them), shadow-recorded so
        # retract_rust_mod_scope_uses restores the pre-commit state.
        shadows = self._rust_mod_scope_shadows.setdefault(module_qn, [])
        target = self.import_mapping.setdefault(effective_qn, {})
        for name, resolved in resolved_imports.items():
            shadows.append((effective_qn, name, target.get(name)))
            target[name] = resolved
        self._rust_pending_mod_scope_uses.setdefault(module_qn, []).append(
            (effective_qn, pure_chain, resolved_imports)
        )
        # Fan every inline-mod use out to its own functions' spans as weak
        # fn-scope entries, so a function binds through its enclosing mod
        # body even when the shared qn key is corrupted (issue #1017: one
        # qn, two modules). A fn-local mod can lose the shared-key
        # arbitration to a pure twin, and two pure cfg/macro twins merge
        # onto one key and overwrite each other; either way the span-gated
        # fn-scope map answers for each function instead of whatever the key
        # ends up holding. enclosing_mod_fn_spans is empty unless the use
        # sits directly in an inline `mod {}` body, so file-level uses are
        # untouched.
        for line, col in rs_utils.enclosing_mod_fn_spans(use_node):
            self._rust_pending_fn_scope_uses.setdefault(module_qn, []).append(
                (line, col, resolved_imports, True)
            )

    def rust_mod_scope_targets(self, writer_qn: str) -> list[str]:
        """What the inline `mod` uses of the file `writer_qn` name.

        Read before `finalise_rust_mod_scope_uses` decides which of them
        commit: until then a parsed or restored file's inline-scope maps are
        held back, and a walk out from the file has to see them (#2805
        review). This run's entries if it parsed the file, else the last
        finalised ones.
        """
        entries = self._rust_pending_mod_scope_uses.get(writer_qn)
        if entries is None:
            entries = self._rust_mod_scope_registry.get(writer_qn, [])
        return [
            target for _key, _pure, imports in entries for target in imports.values()
        ]

    def retract_rust_mod_scope_uses(self, module_qn: str) -> None:
        # Reverse replay so a key shadowing another file's entries (the
        # collision finalise arbitrates later) gets them back exactly.
        for key, name, old in reversed(self._rust_mod_scope_shadows.pop(module_qn, [])):
            target = self.import_mapping.get(key)
            if target is None:
                continue
            if old is None:
                target.pop(name, None)
                if not target:
                    del self.import_mapping[key]
            else:
                target[name] = old

    def _retract_rust_inline_scope_keys(
        self, known_module_paths: Mapping[str, str]
    ) -> None:
        for keys in self._rust_inline_scope_keys.values():
            for key in keys:
                if known_module_paths.get(key):
                    # The key has since become an indexed file's own module
                    # qn (a watch CREATE of the cfg twin's file form): the
                    # map is that file's parse output now, not this
                    # arbitration's to retract. The owner branch keeps no
                    # inline writers for it, so the claim lapses.
                    continue
                self.import_mapping.pop(key, None)
        self._rust_inline_scope_keys = {}

    def finalise_rust_mod_scope_uses(
        self, known_module_paths: Mapping[str, str]
    ) -> None:
        # Arbitrates every deferred sub-scope map with the indexer's own
        # answer (a file on disk that was ignored, excluded, or written in
        # an unindexed language owns nothing). A key whose module qn is a
        # DIFFERENT file's keeps no writers from this side. On an unowned
        # key, PURE module chains oust fn-local or block-local forgeries
        # whatever file either lives in (issue #1017: no key can serve
        # both), and same-purity entries surviving from multiple files are
        # ambiguous cfg or macro twins, dropped rather than guessed.
        # Arbitration runs over the persistent registry of EVERY file's
        # mod-scope uses, not just the pending ones: the watch path parses
        # one file at a time, and a contest decided from the touched
        # file's entries alone would be won by whoever was touched last.
        # Previous commits retract first so a changed outcome cannot leave
        # a stale key standing.
        pending = self._rust_pending_mod_scope_uses
        self._rust_pending_mod_scope_uses = {}
        for writer_qn, entries in pending.items():
            self._rust_mod_scope_registry[writer_qn] = entries
        self._retract_rust_inline_scope_keys(known_module_paths)
        by_key: dict[str, list[tuple[str, bool, dict[str, str]]]] = {}
        for writer_qn, entries in self._rust_mod_scope_registry.items():
            for key, pure, imports in entries:
                by_key.setdefault(key, []).append((writer_qn, pure, imports))
        for key, writers in by_key.items():
            kept = _kept_mod_scope_writers(
                writers, known_module_paths.get(key), known_module_paths
            )
            for writer_qn, _pure, imports in kept:
                self.import_mapping.setdefault(key, {}).update(imports)
                self._rust_inline_scope_keys.setdefault(writer_qn, set()).add(key)

    def finalise_rust_function_scope_uses(
        self,
        module_qn: str,
        function_locations: Mapping[FunctionSpanKey, FunctionLocation],
    ) -> None:
        # Runs after the file's functions and methods register: the span
        # lookup hands back the exact qn the registry assigned (natural or
        # `natural@<start_line>`), which no source-name derivation can
        # reproduce on collisions. A span with no record means the function
        # was never registered (e.g. an impl whose target has no extractable
        # name): no caller exists to read the key, and a name-derived
        # fallback could collide with a real function's qn, so drop it.
        for (
            start_line,
            start_col,
            imports,
            weak,
        ) in self._rust_pending_fn_scope_uses.pop(module_qn, []):
            location = function_locations.get((module_qn, start_line, start_col))
            if location is None:
                continue
            key = location.qualified_name
            if weak:
                # Fanned out from an enclosing impure mod's use: mod-level
                # precedence, so it lives in the weak map the resolver
                # consults only after the function's own body uses and the
                # scope's local items.
                self.rust_fn_scope_mod_imports.setdefault(key, {}).update(imports)
            else:
                self.rust_fn_scope_imports.setdefault(key, {}).update(imports)
            self._rust_fn_scope_keys.setdefault(module_qn, set()).add(key)

    def record_rust_block_items(
        self,
        module_qn: str,
        root_node: Node,
        function_locations: Mapping[FunctionSpanKey, FunctionLocation],
    ) -> None:
        """Record this file's block-local function items by span and by qn.

        Runs beside finalise_rust_function_scope_uses, once the registry
        has handed out the qns (natural or `natural@<start_line>`) these
        spans have to be spoken of by. An item span with no record was
        never registered, so no call can bind it and the name stays with
        whatever else answers to it.
        """
        scopes: list[tuple[int, int, dict[str, str]]] = []
        for start, end, items in rs_utils.rust_block_item_scopes(root_node):
            resolved = {
                name: location.qualified_name
                for name, span in items.items()
                if (location := function_locations.get((module_qn, *span)))
            }
            if not resolved:
                continue
            scopes.append((start, end, resolved))
            self.rust_block_item_qns.update(resolved.values())
        if scopes:
            self.rust_block_items[module_qn] = scopes

    def _parse_scala_imports(self, captures: dict, module_qn: str) -> None:
        """Scala imports: plain, selector group, rename and wildcard.

        Scala writes the package path as loose `identifier` and `.` children
        of the import_declaration rather than as one scoped node, so the
        prefix is assembled from those children up to the point where a
        selector group or wildcard begins. A parser that grabs the first
        identifier gets `scala` for every `scala.*` import.

        The four forms #1186 lists, all on the same node type:
            import a.b.C            -> C     -> a.b.C
            import a.b.{C, D}       -> C, D  -> a.b.C, a.b.D
            import a.b.{C => Alias} -> Alias -> a.b.C   (C stays unbound)
            import a.b._            -> *a.b  -> a.b
        """
        mapping = self.import_mapping[module_qn]
        bindings: list[ScalaImportBinding] = []
        for import_node in captures.get(cs.CAPTURE_IMPORT, []):
            if import_node.type != cs.TS_SCALA_IMPORT_DECLARATION:
                continue
            # Bound into a map of its own first, so exactly the names THIS
            # declaration binds are known: each resolves from the package the
            # import sits in, once the project's packages are (issue #2450).
            bound: dict[str, str] = {}
            self.import_mapping[module_qn] = bound
            try:
                self._parse_scala_import_declaration(import_node, module_qn)
            finally:
                self.import_mapping[module_qn] = mapping
            block = scala_import_block(import_node)
            if block is None:
                # A package block's imports are visible in that block only.
                mapping.update(bound)
            enclosing = scala_enclosing_packages_at(import_node)
            sites = self._import_sites.get(module_qn, {})
            bindings.extend(
                ScalaImportBinding(name, path, enclosing, block, sites.get(name))
                for name, path in bound.items()
            )
        self._scala_imports[module_qn] = bindings
        self._scala_requeue.add(module_qn)

    def _parse_scala_import_declaration(
        self, import_node: Node, module_qn: str
    ) -> None:
        """One declaration, which may hold SEVERAL comma-separated imports.

        `import a.b.C, d.e.F` is a single import_declaration whose children
        run straight through the comma. Collecting identifiers across the
        whole node merges the two into one prefix, yielding the nonsense path
        `a.b.C.d.e.F` for `F` and losing `C` entirely -- so the children are
        split on `,` and each group parsed independently.
        """
        group: list[Node] = []
        for child in import_node.children:
            if child.type == cs.CHAR_COMMA:
                self._parse_scala_import_group(group, module_qn, import_node)
                group = []
            elif child.type != "import":
                group.append(child)
        self._parse_scala_import_group(group, module_qn, import_node)

    def _parse_scala_import_group(
        self, children: list[Node], module_qn: str, import_node: Node
    ) -> None:
        prefix_parts: list[str] = []
        selectors: Node | None = None
        wildcard: Node | None = None
        renamed: Node | None = None

        for child in children:
            if child.type == "namespace_selectors":
                selectors = child
            elif child.type == cs.TS_SCALA_NAMESPACE_WILDCARD:
                wildcard = child
            elif child.type == cs.TS_SCALA_AS_RENAMED_IDENTIFIER:
                # Scala 3 `import a.b as Alias`: the renamed node sits directly
                # under the declaration rather than inside a selector group, so
                # this path is distinct from the braced `{C as Alias}` form.
                renamed = child
            elif child.type == cs.TS_IDENTIFIER:
                if name := safe_decode_with_fallback(child):
                    prefix_parts.append(name)

        if renamed is not None:
            self._bind_scala_rename(
                renamed, cs.SEPARATOR_DOT.join(prefix_parts), module_qn, import_node
            )
            return

        if not prefix_parts:
            return

        if wildcard is not None:
            # `import a.b._` (Scala 2) and `_root_.a.b.*` (Scala 3) both reach
            # here; the package itself is what comes into scope.
            package = cs.SEPARATOR_DOT.join(prefix_parts)
            key = f"{cs.SCALA_WILDCARD_PREFIX}{package}"
            self.import_mapping[module_qn][key] = package
            self._record_import_site(module_qn, key, import_node)
            return

        if selectors is not None:
            package = cs.SEPARATOR_DOT.join(prefix_parts)
            self._parse_scala_selectors(selectors, package, module_qn, import_node)
            return

        # Plain `import a.b.C`: the last part is the imported name, and
        # everything is also the full path.
        full_path = cs.SEPARATOR_DOT.join(prefix_parts)
        self.import_mapping[module_qn][prefix_parts[-1]] = full_path
        self._record_import_site(
            module_qn, prefix_parts[-1], import_node, prefix_parts[-1]
        )

    def _bind_scala_rename(
        self, node: Node, package: str, module_qn: str, import_node: Node
    ) -> None:
        """Bind `original as/=> alias` to the ALIAS only.

        Binding the original as well would make it resolvable under a name
        this file never introduced, which is precisely what a rename avoids --
        and a presence-only test would not notice.

        `package` is the prefix the rename hangs off: the selector group's
        package for `a.b.{C as X}`, and the leading segments for the top-level
        `a.b as X`, where the renamed node itself carries the last segment.
        """
        names = [
            decoded
            for child in node.children
            if child.type == cs.TS_IDENTIFIER
            and (decoded := safe_decode_with_fallback(child))
        ]
        if len(names) != 2:
            return
        original, alias = names
        full = f"{package}{cs.SEPARATOR_DOT}{original}" if package else original
        self.import_mapping[module_qn][alias] = full
        self._record_import_site(module_qn, alias, import_node, original)

    def _parse_scala_selectors(
        self, selectors: Node, package: str, module_qn: str, import_node: Node
    ) -> None:
        for child in selectors.children:
            if child.type in (
                "arrow_renamed_identifier",
                cs.TS_SCALA_AS_RENAMED_IDENTIFIER,
            ):
                # `{Map => MMap}` (Scala 2) and `{Map as MMap}` (Scala 3) are
                # different node types spelling the same thing.
                self._bind_scala_rename(child, package, module_qn, import_node)
            elif child.type == cs.TS_SCALA_NAMESPACE_WILDCARD:
                # `import a.{b, _}` -- a wildcard alongside explicit names.
                key = f"{cs.SCALA_WILDCARD_PREFIX}{package}"
                self.import_mapping[module_qn][key] = package
                self._record_import_site(module_qn, key, import_node)
            elif child.type == cs.TS_IDENTIFIER:
                if name := safe_decode_with_fallback(child):
                    self.import_mapping[module_qn][name] = (
                        f"{package}{cs.SEPARATOR_DOT}{name}"
                    )
                    self._record_import_site(module_qn, name, import_node, name)

    def _parse_go_imports(self, captures: dict, module_qn: str) -> None:
        for import_node in captures.get(cs.CAPTURE_IMPORT, []):
            if import_node.type == cs.TS_GO_IMPORT_DECLARATION:
                self._parse_go_import_declaration(import_node, module_qn)

    def _parse_go_import_declaration(self, import_node: Node, module_qn: str) -> None:
        for child in import_node.children:
            if child.type == cs.TS_IMPORT_SPEC:
                self._parse_go_import_spec(child, module_qn)
            elif child.type == "import_spec_list":
                for grandchild in child.children:
                    if grandchild.type == cs.TS_IMPORT_SPEC:
                        self._parse_go_import_spec(grandchild, module_qn)

    def _parse_go_import_spec(self, spec_node: Node, module_qn: str) -> None:
        alias_name = None
        import_path = None
        is_dot_import = False

        for child in spec_node.children:
            if child.type == "package_identifier":
                alias_name = safe_decode_with_fallback(child)
            elif child.type == cs.TS_GO_DOT:
                is_dot_import = True
            elif child.type == "interpreted_string_literal":
                import_path = safe_decode_with_fallback(child).strip('"')

        if import_path:
            package_name = alias_name or import_path.split(cs.SEPARATOR_SLASH)[-1]
            # A path under a local go.mod module rewrites to the package dir's
            # project qn ('' remainder = the module root package itself), so both the
            # IMPORTS edge and call resolution bind first-party. External paths stay
            # raw.
            if (mapped := self._map_go_import_path(import_path)) is not None:
                import_path = (
                    f"{self.project_name}{cs.SEPARATOR_DOT}{mapped}"
                    if mapped
                    else self.project_name
                )
            if is_dot_import:
                # `import . "fmt"` binds the package's exported names, not the
                # package identifier; a `.`-prefixed sentinel key (no identifier
                # can contain a dot) lets bare-callee lookups re-qualify.
                dot_key = f"{cs.SEPARATOR_DOT}{package_name}"
                self.import_mapping[module_qn][dot_key] = import_path
                self._record_import_site(module_qn, dot_key, spec_node)
            else:
                self.import_mapping[module_qn][package_name] = import_path
                self._record_import_site(module_qn, package_name, spec_node)
            logger.debug(
                "Go import: {package} -> {path}", package=package_name, path=import_path
            )

    def _parse_cpp_imports(self, captures: dict, module_qn: str) -> None:
        for import_node in captures.get(cs.CAPTURE_IMPORT, []):
            if import_node.type == cs.TS_PREPROC_INCLUDE:
                self._parse_cpp_include(import_node, module_qn)
            elif import_node.type == "template_function":
                self._parse_cpp_module_import(import_node, module_qn)
            elif import_node.type == cs.TS_DECLARATION:
                self._parse_cpp_module_declaration(import_node, module_qn)

    def _cpp_module_qns(self) -> dict[str, str]:
        """The repository's modules by path, read once per run."""
        if self._cpp_module_qn_map is None:
            self._cpp_module_qn_map = build_module_qn_map(
                self.repo_path,
                self.project_name,
                self.exclude_paths,
                self.unignore_paths,
            )
            self._cpp_qn_to_rel = {
                qn: rel for rel, qn in self._cpp_module_qn_map.items()
            }
        return self._cpp_module_qn_map

    def cpp_visible_module(self, module_qn: str, target: str) -> str:
        """The repository header behind a C++ file's `<dir/Name.h>`, else `target`.

        Only the build knows which directory such an include is read from, so
        its IMPORTS edge names an external module. The file still sees what
        the project's own header of that path declares.
        """
        if not target.startswith(cs.IMPORT_STD_PREFIX):
            return target
        module_qns = self._cpp_module_qns()
        includer = self._cpp_qn_to_rel.get(module_qn, "")
        if not includer.endswith(cs.CPP_EXTENSIONS):
            return target
        key = (includer.rpartition(cs.SEPARATOR_SLASH)[0], target)
        if (found := self._cpp_angle_headers.get(key)) is None:
            written = f"{cs.SEPARATOR_DOT}{target.removeprefix(cs.IMPORT_STD_PREFIX)}"
            matches = [
                rel
                for dotted, rel in self._cpp_headers_named(written)
                if dotted.endswith(written)
            ]
            found = (
                module_qns[_nearest_header(matches, includer)] if matches else target
            )
            self._cpp_angle_headers[key] = found
        return found

    def _cpp_headers_named(self, written: str) -> list[tuple[str, str]]:
        if self._cpp_headers_by_name is None:
            self._cpp_headers_by_name = {}
            for rel in self._cpp_module_qns():
                if rel.endswith(cs.CPP_EXTENSIONS):
                    dotted = f"{cs.SEPARATOR_DOT}{_dotted_include_path(rel)}"
                    self._cpp_headers_by_name.setdefault(
                        _file_segments(dotted), []
                    ).append((dotted, rel))
        return self._cpp_headers_by_name.get(_file_segments(written), [])

    def _resolve_cpp_include_target(
        self, include_path: str, module_qn: str
    ) -> str | None:
        """Resolve a quoted #include to the module qn of a real repo file.

        Tries the includer's directory, then the repo root, then a unique
        path-suffix match (covers -I style includes written relative to a
        source root). Returns None for headers outside the repo.
        """
        module_qns = self._cpp_module_qns()
        normalized = os.path.normpath(include_path).replace(os.sep, cs.SEPARATOR_SLASH)

        includer_rel = self._cpp_qn_to_rel.get(module_qn)
        if includer_rel is not None:
            candidate = os.path.normpath(
                str(Path(includer_rel).parent / normalized)
            ).replace(os.sep, cs.SEPARATOR_SLASH)
            if qn := module_qns.get(candidate):
                return qn

        if qn := module_qns.get(normalized):
            return qn

        suffix = f"{cs.SEPARATOR_SLASH}{normalized}"
        matches = sorted(rel for rel in module_qns if rel.endswith(suffix))
        if not matches:
            return None
        if len(matches) > 1 and includer_rel is not None:
            return module_qns[_nearest_header(matches, includer_rel)]
        return module_qns[matches[0]]

    def cpp_included_file(
        self, include_path: str, module_qn: str
    ) -> tuple[str, Path] | None:
        """Resolve a header through the same repository map as IMPORTS."""
        target = self._resolve_cpp_include_target(include_path, module_qn)
        if target is None or (rel := self._cpp_qn_to_rel.get(target)) is None:
            return None
        return target, self.repo_path / rel

    def _parse_cpp_include(self, include_node: Node, module_qn: str) -> None:
        from .cpp.utils import cpp_include_spec

        spec = cpp_include_spec(include_node)
        if spec is None:
            return
        include_path, is_system_include = spec
        local_name = cpp_include_local_name(include_path)
        full_name = self._cpp_include_full_name(
            include_path, is_system_include, module_qn
        )
        # A local name already bound by an earlier include in this file names
        # a DIFFERENT header (`<std>` then `<std.h>`, both binding `std`).
        # The map holds one binding, so remember the loser's target: it is a
        # real include of a real header and must keep its IMPORTS edge (#1758).
        # The same header included again keeps the earlier directive's edge
        # the same way, since the binding records one site.
        displaced = self.import_mapping[module_qn].get(local_name)
        if displaced is not None:
            self._shadow_cpp_include(
                module_qn, local_name, displaced, again=displaced == full_name
            )
        self.import_mapping[module_qn][local_name] = full_name
        self._cpp_include_targets.add((module_qn, full_name))
        self._record_import_site(module_qn, local_name, include_node, include_path)
        logger.debug(
            "C++ include: {local} -> {full} (system: {system})",
            local=local_name,
            full=full_name,
            system=is_system_include,
        )

    def _shadow_cpp_include(
        self, module_qn: str, local_name: str, displaced: str, again: bool = False
    ) -> None:
        # Before the new binding records its own site over the old one. A
        # header included `again` under its own binding is kept only by its
        # earlier directive's site: without one it has its edge already.
        site = self._import_sites.get(module_qn, {}).get(local_name)
        if again and site is None:
            return
        self._cpp_shadowed_include_targets.add((module_qn, displaced))
        if site is not None:
            sites = self._cpp_shadowed_include_sites.setdefault(
                (module_qn, displaced), []
            )
            if site not in sites:
                sites.append(site)

    def _cpp_include_full_name(
        self, include_path: str, is_system_include: bool, module_qn: str
    ) -> str:
        """The module qn an include names: `std.<path>` for a system header or
        an unresolved quoted one, else the repo file the include resolves to."""
        if is_system_include:
            # The token, not the substring: `startswith("std")` took
            # `<stdio.h>`, `<stdlib.h>`, `<stdint.h>` and the rest of that
            # family as already prefixed, so they became ExternalModule
            # `stdio.h` while `<signal.h>` in the same file became
            # `std.signal.h` (issue #1744).
            if include_path == "std" or include_path.startswith(cs.IMPORT_STD_PREFIX):
                return include_path
            # A slashed include path is segmented like any other module path:
            # `<sys/types.h>` is the module `types.h` under `sys`, and leaving
            # the slash in produced the qn `std.sys/types.h`, which no dotted
            # lookup can address (issue #1758).
            #
            # Accepted collision, measured: this maps `<sys/types.h>` and a
            # literal `<sys.types.h>` onto the same qn, which `main` kept
            # distinct by leaving the slash in. C and C++ use `/` as the
            # include separator and a dot only inside the final component, so
            # the colliding spelling is not a form real code takes; and the
            # qn `main` gave the slashed one was unaddressable anyway, so
            # nothing could resolve against it. A conflated pair of headers
            # that both exist is the cheaper error than a target no dotted
            # lookup can name at all. `test_two_spellings_of_one_header_path`
            # pins the behaviour so a later reader sees a decision rather
            # than an oversight (#1758 review).
            return f"{cs.IMPORT_STD_PREFIX}{_dotted_include_path(include_path)}"
        if resolved := self._resolve_cpp_include_target(include_path, module_qn):
            # The include resolves to a real repo file; use that file's
            # actual (collision-disambiguated) module qn. The old
            # project-rooted, extension-stripped guess produced phantom
            # module qns (self-imports for same-stem header/source pairs,
            # wrong roots for -I style includes), which poisoned both the
            # IMPORTS edges and class resolution via the import map
            # (issue #652).
            return resolved
        # A quoted include matching no repo file is a third-party header; a
        # project-rooted qn would be a phantom. Segmented like the system
        # branch above, for the same reason (issue #1758). Recorded for the
        # day the header is added (issue #1568), normalised to the repo path
        # suffix an added file offers: `./include/base.h` and
        # `../include/base.h` both wait on `include/base.h` (bot review).
        self.note_unresolved(module_qn, _include_path_suffix(include_path))
        return f"{cs.IMPORT_STD_PREFIX}{_dotted_include_path(include_path)}"

    def _parse_cpp_module_import(self, import_node: Node, module_qn: str) -> None:
        identifier_child = None
        template_args_child = None

        for child in import_node.children:
            if child.type == cs.TS_IDENTIFIER:
                identifier_child = child
            elif child.type == cs.TS_TEMPLATE_ARGUMENT_LIST:
                template_args_child = child

        if not (
            identifier_child
            and safe_decode_text(identifier_child) == "import"
            and template_args_child
        ):
            return
        if module_name := _cpp_import_module_name(template_args_child):
            local_name = module_name
            full_name = f"{cs.IMPORT_STD_PREFIX}{module_name}"
            self.import_mapping[module_qn][local_name] = full_name
            self._record_import_site(module_qn, local_name, import_node, module_name)
            logger.debug(
                "C++20 module import: {local} -> {full}",
                local=local_name,
                full=full_name,
            )

    def _parse_cpp_module_declaration(self, decl_node: Node, module_qn: str) -> None:
        decoded_text = safe_decode_text(decl_node)
        if not decoded_text:
            return
        decl_text = decoded_text.strip()

        if decl_text.startswith(cs.CPP_MODULE_PREFIX) and not decl_text.startswith(
            cs.CPP_MODULE_PRIVATE_PREFIX
        ):
            parts = decl_text.split()
            if len(parts) >= 2:
                self._register_cpp_module_mapping(
                    parts, 1, module_qn, "C++20 module implementation: {name}"
                )
        elif decl_text.startswith(cs.CPP_EXPORT_MODULE_PREFIX):
            parts = decl_text.split()
            if len(parts) >= 3:
                self._register_cpp_module_mapping(
                    parts, 2, module_qn, "C++20 module interface: {name}"
                )
        elif "import :" in decl_text:
            colon_pos = decl_text.find(cs.CHAR_COLON)
            if colon_pos != -1:
                if partition_part := decl_text[colon_pos + 1 :].split(";")[0].strip():
                    partition_name = f"{'partition_'}{partition_part}"
                    full_name = f"{self.project_name}{cs.SEPARATOR_DOT}{partition_part}"
                    self.import_mapping[module_qn][partition_name] = full_name
                    # A partition lives inside the same named module; no graph node
                    # models it, so never emit an IMPORTS edge.
                    self._cpp_declaration_mappings.add((module_qn, full_name))
                    logger.debug(
                        "C++20 module partition import: {partition} -> {full}",
                        partition=partition_name,
                        full=full_name,
                    )

    def _register_cpp_module_mapping(
        self, parts: list[str], name_index: int, module_qn: str, log_template: str
    ) -> None:
        module_name = parts[name_index].rstrip(";")
        full_name = f"{self.project_name}{cs.SEPARATOR_DOT}{module_name}"
        # A global module fragment puts includes BEFORE the declaration:
        #
        #     module;
        #     #include <foo.h>
        #     export module foo;
        #
        # so the declaration displaces the include's binding, exactly as a
        # later include displaces an earlier one. Record it the same way or
        # the header's IMPORTS edge is lost -- the declaration's own target is
        # then skipped by the deferred loop as a self-import, and nothing is
        # emitted for the include at all (#1758 review).
        displaced = self.import_mapping[module_qn].get(module_name)
        if displaced is not None and displaced != full_name:
            self._shadow_cpp_include(module_qn, module_name, displaced)
        self.import_mapping[module_qn][module_name] = full_name
        # `module X;` / `export module X;` DECLARE this file's module; the mapping
        # exists for name resolution only, never as an IMPORTS edge.
        self._cpp_declaration_mappings.add((module_qn, full_name))
        logger.debug(log_template, name=module_name)

    _PHP_INCLUDE_REQUIRE_TYPES = frozenset(
        {
            cs.TS_PHP_INCLUDE_EXPRESSION,
            cs.TS_PHP_INCLUDE_ONCE_EXPRESSION,
            cs.TS_PHP_REQUIRE_EXPRESSION,
            cs.TS_PHP_REQUIRE_ONCE_EXPRESSION,
        }
    )

    def _record_php_namespace(self, root_node: Node, module_qn: str) -> None:
        """Bind this module to the `namespace` it declares, if any.

        Walked from the root rather than read from the imports query, because
        that query captures `namespace_use_declaration` only -- the `use`
        statements -- and never `namespace_definition`. Widening the query
        would change its capture contract for every consumer; this reads the
        one node it needs.

        A file with SEVERAL top-level namespace blocks records NOTHING. PHP
        permits `namespace A { } namespace B { }` in one file, and this map
        answers "which namespace is this module", which such a file has no
        single answer to. An earlier version recorded the first block and
        called that deliberate; review reproduced the consequence (#1484): with
        `App\\First` recorded and both blocks' functions living in the same
        module qn, an import of `App\\First\\helper` resolved to the `helper`
        defined in `App\\Second` -- a confident wrong binding, which is the
        exact failure this whole change exists to remove.

        Recording nothing sends those files to the trie fallback, which is
        where they were before this feature existed. Strictly no worse than
        the status quo, and unlike a first-block guess it never asserts an
        answer it does not have.
        """
        # `namespace { ... }` -- the explicit GLOBAL namespace -- has no name,
        # and binding it to "" would make every unqualified lookup match it.
        if (declared := declared_namespace(root_node)) is not None:
            self.php_module_namespaces[module_qn] = declared

    def _parse_php_imports(
        self, captures: dict, module_qn: str, root_node: Node | None = None
    ) -> None:
        if root_node is not None:
            self._record_php_namespace(root_node, module_qn)
        all_imports = captures.get(cs.CAPTURE_IMPORT, []) + captures.get(
            cs.CAPTURE_IMPORT_FROM, []
        )
        for import_node in all_imports:
            if import_node.type == cs.TS_PHP_NAMESPACE_USE_DECLARATION:
                self._handle_php_use_declaration(import_node, module_qn)
            elif import_node.type in self._PHP_INCLUDE_REQUIRE_TYPES:
                self._handle_php_include_require(import_node, module_qn)

    def _handle_php_use_declaration(self, use_node: Node, module_qn: str) -> None:
        # `use function A\B\c` / `use const A\B\C` carry the modifier on the
        # declaration (older grammar) or inside each clause (current grammar).
        decl_is_function = any(c.type == cs.TS_PHP_FUNCTION for c in use_node.children)
        decl_is_const = any(c.type == cs.TS_PHP_CONST for c in use_node.children)
        prefix, clauses = _php_use_clauses(use_node)
        for child in clauses:
            self._record_php_use_clause(
                use_node,
                module_qn,
                child,
                prefix,
                decl_is_function
                or any(c.type == cs.TS_PHP_FUNCTION for c in child.children),
                decl_is_const or any(c.type == cs.TS_PHP_CONST for c in child.children),
            )

    def _record_php_use_clause(
        self,
        use_node: Node,
        module_qn: str,
        clause: Node,
        prefix: str,
        is_function: bool,
        is_const: bool,
    ) -> None:
        from .php.class_names import declared_name, global_import

        binding = _php_use_clause_binding(clause, prefix)
        if binding is None:
            binding = global_import(clause)
        if binding is None:
            return
        imported_path, local_name = binding
        imported_path = imported_path.lstrip(cs.SEPARATOR_DOT)
        if cs.SEPARATOR_DOT in imported_path:
            self.import_mapping[module_qn][local_name] = imported_path
        elif is_const:
            self.php_const_imports.setdefault(module_qn, set()).add(local_name)
            return
        site = self._record_import_site(
            module_qn,
            local_name,
            use_node,
            imported_path.split(cs.SEPARATOR_DOT)[-1],
        )
        kind = cs.NodeLabel.FUNCTION if is_function else cs.NodeLabel.CLASS
        if kind is not None:
            self.note_unresolved(
                module_qn, declared_name(tuple(imported_path.split(cs.SEPARATOR_DOT)))
            )
        self._php_edges.setdefault(module_qn, []).append(
            DeferredImportEdge(
                module_qn, imported_path, cs.SupportedLanguage.PHP, site, kind
            )
        )
        # Class aliases are read from the syntax tree, scoped to their
        # namespace block (`php/class_names.py`); only function and constant
        # imports are kept here.
        if is_function:
            self.php_function_imports.setdefault(module_qn, set()).add(local_name)
        elif is_const:
            self.php_const_imports.setdefault(module_qn, set()).add(local_name)

    def _handle_php_include_require(self, node: Node, module_qn: str) -> None:
        for child in node.children:
            if child.type in {"string", "encapsed_string"}:
                raw = safe_decode_with_fallback(child)
                if not raw:
                    continue
                path_str = raw.strip("'\"")
                path_str = path_str.replace("/", cs.SEPARATOR_DOT).replace(
                    "\\", cs.SEPARATOR_DOT
                )
                if path_str.endswith(".php"):
                    path_str = path_str[:-4]
                parts = path_str.split(cs.SEPARATOR_DOT)
                local_name = parts[-1] if parts else path_str
                self.import_mapping[module_qn][local_name] = path_str
                site = self._record_import_site(module_qn, local_name, node, path_str)
                self._php_edges.setdefault(module_qn, []).append(
                    DeferredImportEdge(
                        module_qn, path_str, cs.SupportedLanguage.PHP, site
                    )
                )
                return

    def _parse_generic_imports(self, captures: dict, lang_config: LanguageSpec) -> None:
        for import_node in captures.get(cs.CAPTURE_IMPORT, []):
            logger.debug(
                "Generic import parsing for {language}: {node_type}",
                language=lang_config.language,
                node_type=import_node.type,
            )

    def _parse_dart_imports(
        self, captures: dict, module_qn: str, root_node: Node | None = None
    ) -> None:
        # Dart import/export/part directives carry a URI string. `dart:` and
        # `package:` targets are external (kept verbatim); relative paths and part
        # files resolve to a project-internal module qn. A `part of my.library;`
        # directive names a dotted library, not a file, so it has no URI and is
        # skipped.
        for import_node in captures.get(cs.CAPTURE_IMPORT, []):
            uri = dart_extract_uri(import_node)
            if not uri:
                continue
            if full_name := self.dart_import_target(uri, module_qn):
                local_name = dart_local_name(uri)
                self.import_mapping[module_qn][local_name] = full_name
                self._record_import_site(module_qn, local_name, import_node, uri)
                if dart_exposes_library(import_node):
                    self.dart_exposed_libraries.setdefault(module_qn, []).append(
                        full_name
                    )
                # `import 'lib.dart' as p;` binds the library's names under
                # `p`, and the file-derived key never appears in the source,
                # so a prefixed reference (`p.Box`) resolves only once the
                # PREFIX is a key too (issue #2033). Both keys are kept: the
                # file-derived one still serves an unprefixed import of the
                # same file elsewhere in the module.
                prefix = dart_import_prefix(import_node)
                if prefix:
                    self._bind_dart_import_prefix(
                        module_qn, prefix, full_name, import_node, uri
                    )
                else:
                    self._record_dart_unprefixed(module_qn, import_node, full_name)
        # A local or parameter of the same name SHADOWS the prefix inside its
        # scope, and an UNTYPED one (`var p = 1`) never reaches the resolver's
        # local_var_types, so the type map cannot answer this. The binding is
        # syntactic, so record its span here and let the fold check the call
        # site against it (issue #2033).
        if root_node is not None:
            # Parameters and closures shadow bare function names as well
            # as prefixes. The whole file includes signature/body siblings.
            self.dart_prefix_shadows[module_qn] = dart_binding_spans(root_node)

    def _record_dart_unprefixed(
        self, module_qn: str, directive: Node, full_name: str
    ) -> None:
        # `part of 'shop.dart';` brings nothing in: the file is a piece of
        # that library and writes names in its scope (#3286). The link comes
        # from the library's `part 'shop_model.dart';`, which a `part of
        # shop;` naming no file has too. An `export` hands its target to
        # importers only; a plain `import` or a `part` brings the target's
        # names in bare.
        if directive.type == cs.TS_DART_PART_OF_DIRECTIVE:
            return
        if directive.type == cs.TS_DART_PART_DIRECTIVE:
            self.dart_part_of[full_name] = module_qn
        recorded = DartDirective(full_name, dart_combinators(directive))
        if dart_is_export(directive):
            self.dart_exports.setdefault(module_qn, []).append(recorded)
        else:
            self.dart_bare_imports.setdefault(module_qn, []).append(recorded)

    def dart_import_target(self, uri: str, module_qn: str) -> str:
        # What `uri` resolves to under the package map as it is on disk now;
        # a pubspec change is judged by whether this moved (#3278 review).
        packages = (
            self._dart_package_libs()
            if uri.startswith(cs.DART_SCHEME_PACKAGE)
            else None
        )
        return dart_resolve_import(uri, module_qn, packages)

    def _dart_package_libs(self) -> dict[str, str]:
        # `package:<name>/<path>` with `<name>` a pubspec in this repository
        # names a module of the project, not a dependency (issue #3278).
        if self._dart_packages is None:
            self._dart_packages = {
                name: f"{self.project_name}{cs.SEPARATOR_DOT}{lib}"
                for name, lib in discover_dart_packages(
                    self.repo_path, self.exclude_paths, self.unignore_paths
                ).items()
            }
        return self._dart_packages

    def _bind_dart_import_prefix(
        self,
        module_qn: str,
        prefix: str,
        full_name: str,
        import_node: Node,
        uri: str,
    ) -> None:
        # An explicit `as` prefix is the name the SOURCE uses for
        # this import, so it owns that name outright. Recorded in
        # its own map rather than overwriting import_mapping,
        # whose values carry the IMPORTS edges: writing it there
        # dropped the colliding unprefixed import entirely.
        # Several imports may SHARE a prefix (`import 'a.dart' as
        # p; import 'b.dart' as p;`), so every library is kept and
        # the fold picks the one defining the name (CodeRabbit,
        # PR #2040).
        self.dart_import_aliases.setdefault(module_qn, {}).setdefault(
            prefix, []
        ).append(DartDirective(full_name, dart_combinators(import_node)))
        # An alias must not clobber a key another import already
        # owns: `import 'helper.dart'; import 'other.dart' as helper;`
        # would otherwise drop the first import entirely, since the
        # file-derived key and the alias collide. The prefix is the
        # name the source uses for THIS import, so it is only added
        # where it is free.
        if prefix not in self.import_mapping[module_qn]:
            self.import_mapping[module_qn][prefix] = full_name
            # Its IMPORTS edge carries a span and alias like every
            # other binding (Copilot, PR #2040).
            self._record_import_site(module_qn, prefix, import_node, uri)

    def _record_lua_require(
        self,
        module_qn: str,
        call_node: Node,
        module_path: str,
        assigned_name: str | None,
    ) -> None:
        local_name = (
            assigned_name or module_path.rsplit(cs.SEPARATOR_DOT, maxsplit=1)[-1]
        )
        resolved = self._resolve_lua_module_path(module_path, module_qn)
        self.import_mapping[module_qn][local_name] = resolved
        self._record_import_site(module_qn, local_name, call_node, module_path)

    def _parse_lua_imports(self, captures: dict, module_qn: str) -> None:
        for call_node in captures.get(cs.CAPTURE_IMPORT, []):
            if self._lua_is_require_call(call_node):
                if module_path := self._lua_extract_require_arg(call_node):
                    self._record_lua_require(
                        module_qn,
                        call_node,
                        module_path,
                        self._lua_extract_assignment_lhs(call_node),
                    )
            elif self._lua_is_pcall_require(call_node):
                if module_path := self._lua_extract_pcall_require_arg(call_node):
                    self._record_lua_require(
                        module_qn,
                        call_node,
                        module_path,
                        self._lua_extract_pcall_assignment_lhs(call_node),
                    )

            elif self._lua_is_stdlib_call(call_node):
                if stdlib_module := self._lua_extract_stdlib_module(call_node):
                    self.import_mapping[module_qn][stdlib_module] = stdlib_module
                    self._record_import_site(
                        module_qn, stdlib_module, call_node, stdlib_module
                    )

    def _julia_import_scope_name(self, stmt_node: Node) -> str | None:
        # Dotted chain of every enclosing `module`, outermost first (None
        # at file scope), so `Outer.Inner` matches the caller qn chain.
        node = stmt_node.parent
        names: list[str] = []
        while node is not None:
            if node.type == cs.TS_JULIA_MODULE_DEFINITION:
                name = next(
                    (
                        safe_decode_text(c)
                        for c in node.named_children
                        if c.type == cs.TS_JULIA_IDENTIFIER
                    ),
                    None,
                )
                if name is None:
                    return None
                names.append(name)
            node = node.parent
        return cs.SEPARATOR_DOT.join(reversed(names)) if names else None

    def _parse_julia_imports(self, captures: dict, module_qn: str) -> None:
        # `using A.B` / `using A.B as C` / `import A: b, c as d` / `using .S`:
        # the local name is the alias / selected member / last path segment,
        # the target the dotted path. Relative `.`/`..` stay in the
        # import_path's text; nested-`module` bindings key under that
        # module's qn, the IMPORTS edge on the file module (#652).
        for stmt_node in captures.get(cs.CAPTURE_IMPORT, []):
            scope = self._julia_import_scope_name(stmt_node)
            map_qn = f"{module_qn}{cs.SEPARATOR_DOT}{scope}" if scope else module_qn
            for local_name, dotted, depth in self._julia_import_pairs(stmt_node):
                target = self._julia_resolve_module_path(
                    dotted, depth, module_qn, scope
                )
                if scope:
                    self._julia_scope_bindings.setdefault(module_qn, {}).setdefault(
                        map_qn, {}
                    )[local_name] = target
                else:
                    self.import_mapping.setdefault(map_qn, {})[local_name] = target
                self._record_import_site(module_qn, local_name, stmt_node, dotted)
        # Nested bindings reach the map through the rebuild, not a write: a
        # re-parse of `a.jl` alone must not let its binding of a name `a/B.jl`
        # binds too win, as a fresh index parses `a/B.jl` later. A key named
        # like a file module (`a.jl`'s `module B`, the file `a/B.jl`) is that
        # file's map, which its parse empties in a fresh index; the record
        # takes the key once the file goes (#3787 review).
        self._rebuild_julia_scope_keys(self._julia_scope_bindings.get(module_qn, {}))

    def _julia_import_pairs(self, stmt_node: Node):
        # Yields (local_name, dotted_target, depth) for every binding a
        # using/import statement creates in the current scope.
        for child in stmt_node.children:
            t = child.type
            if t == "selected_import":
                # `A: b, c as d` — head is the module, the rest are members.
                named = child.named_children
                if not named or not named[0].text:
                    continue
                dotted, relative = self._julia_path_dotted(named[0])
                for name_node in named[1:]:
                    if name_node.type == cs.TS_JULIA_IMPORT_ALIAS:
                        alias = (
                            name_node.named_children[-1]
                            if name_node.named_children
                            else None
                        )
                        local = safe_decode_text(alias)
                        if alias is not None and alias.type == (
                            cs.TS_JULIA_MACRO_IDENTIFIER
                        ):
                            # `using .M: @foo as @bar`: strip the `@` like
                            # julia_call_name does for the invocation.
                            local = (local or "").lstrip("@")
                    elif name_node.type == cs.TS_JULIA_IDENTIFIER:
                        local = safe_decode_text(name_node)
                    elif name_node.type == cs.TS_JULIA_MACRO_IDENTIFIER:
                        # `using .M: @foo`: strip the `@` to match julia_call_name.
                        local = (safe_decode_text(name_node) or "").lstrip("@")
                    else:
                        continue
                    if local:
                        yield local, dotted, relative
            elif t == cs.TS_JULIA_IMPORT_ALIAS:
                # `using A.B as C` — local is the `as` side.
                named = child.named_children
                if len(named) < 2:
                    continue
                if named[0].type == cs.TS_JULIA_MACRO_IDENTIFIER:
                    dotted, relative = (
                        (safe_decode_text(named[0]) or "").lstrip("@"),
                        0,
                    )
                else:
                    dotted, relative = self._julia_path_dotted(named[0])
                local = safe_decode_text(named[-1])
                if named[-1].type == cs.TS_JULIA_MACRO_IDENTIFIER:
                    # `import Base: @view as @v`: the alias side may itself
                    # be a macro name; strip the `@` to match julia_call_name.
                    local = (local or "").lstrip("@")
                if local:
                    yield local, dotted, relative
            elif t in (
                "import_path",
                cs.TS_JULIA_IDENTIFIER,
                cs.TS_JULIA_SCOPED_IDENTIFIER,
            ):
                # `using A.B` (and the `using A.B.*` recovery, whose
                # scoped_identifier is a direct child) — local is the last
                # path segment.
                dotted, relative = self._julia_path_dotted(child)
                if dotted:
                    yield dotted.split(cs.SEPARATOR_DOT)[-1], dotted, relative

    @staticmethod
    def _julia_path_dotted(node: Node) -> tuple[str, int]:
        # (dotted path, depth). depth is the count of leading dots: `Sibling`
        # -> 0 (project-relative), `.Sibling` -> 1 (the current module),
        # `..Sibling` -> 2 (the parent's children), and so on.
        raw = safe_decode_text(node) or ""
        depth = 0
        for ch in raw:
            if ch != cs.PATH_CURRENT_DIR:
                break
            depth += 1
        dotted = raw[depth:].replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT)
        return dotted, depth

    def _julia_dir_parts(self, module_qn: str) -> list[str]:
        # The module qn is rooted at the FULL project name, which may itself
        # be dotted (a Julia repo dir is conventionally `Pkg.jl`): strip the
        # project's N segments, not just the first.
        prefix = len(self.project_name.split(cs.SEPARATOR_DOT))
        parts = module_qn.split(cs.SEPARATOR_DOT)
        return parts[prefix:-1]

    @staticmethod
    def _julia_dir_prefix_score(base: list[str], rel_file: str) -> int:
        """How many of the importer's dir segments a candidate file shares.

        A same-named module in several files resolves to the one closest to
        the IMPORTER (the nearest file is the one the import most plausibly
        means); zero shared segments means no preference, not a guess.
        """
        parts = rel_file.split(cs.SEPARATOR_SLASH)[:-1]
        score = 0
        for a, b in zip(base, parts):
            if a != b:
                break
            score += 1
        return score

    @classmethod
    def _julia_tree_sitter_parser(cls) -> Parser | None:
        """A lazy tree-sitter Parser for Julia, or None without the grammar.

        The declared-module fallback re-parses files the main pipeline
        already parsed, but the import processor owns no parser, so it loads
        one on demand. tree-sitter-julia ships with the treesitter-full
        extra; without it the fallback degrades to the path/stem lookups.
        """
        # One per thread: py-tree-sitter 0.27 refuses a second parse on a
        # parser already in use, and re-ingests run on MCP worker threads.
        if not _JULIA_PARSER.loaded:
            parser: Parser | None = None
            try:
                import importlib

                from tree_sitter import Language

                grammar = importlib.import_module(
                    f"{cs.TREE_SITTER_MODULE_PREFIX}julia"
                )
                parser = Parser(Language(grammar.language()))
            except Exception:
                parser = None
            _JULIA_PARSER.parser = parser
            _JULIA_PARSER.loaded = True
        return _JULIA_PARSER.parser

    def _julia_nested_pkg_root(self, path: str) -> str | None:
        # The nearest enclosing directory with its own Project.toml (the
        # nested package root), or None if the path is in the main package.
        if not path:
            return None
        p = Path(path)
        if p.is_absolute():
            try:
                p = p.relative_to(self.repo_path)
            except ValueError:
                return None
        parts = p.as_posix().split(cs.SEPARATOR_SLASH)
        for i in range(1, len(parts) + 1):
            if (self.repo_path.joinpath(*parts[:i]) / "Project.toml").is_file():
                return cs.SEPARATOR_SLASH.join(parts[:i])
        return None

    def _julia_declared_modules(self) -> dict[str, set[str]]:
        """Declared module name -> the files that declare it.

        A submodule need not be named after its file, so the declared name
        is often the only link to it. Nested packages are indexed too; the
        package-root boundary is enforced at lookup time.
        """
        if (cached := getattr(self, "_julia_declared", None)) is not None:
            return cached
        index: dict[str, set[str]] = {}
        parser = self._julia_tree_sitter_parser()
        if parser is not None:
            try:
                for path in sorted(rglob_files(self.repo_path, "*" + cs.EXT_JL)):
                    if not path.is_file():
                        continue
                    try:
                        tree = parser.parse(path.read_bytes())
                    except OSError:
                        continue
                    rel = path.relative_to(self.repo_path).as_posix()
                    if self._julia_candidate_excluded(rel):
                        continue
                    stack = [tree.root_node]
                    while stack:
                        node = stack.pop()
                        if node.type == cs.TS_JULIA_MODULE_DEFINITION:
                            for child in node.named_children:
                                if child.type == cs.TS_JULIA_IDENTIFIER:
                                    name = safe_decode_text(child)
                                    if name:
                                        index.setdefault(name, set()).add(rel)
                        stack.extend(node.children)
            except OSError:
                pass
        self._julia_declared = index
        return index

    def _julia_scope_declared_index(
        self,
    ) -> dict[tuple[str, str], dict[str, str]]:
        # (file, dotted enclosing-module chain) -> {module name: qn suffix
        # relative to the file module}; the scope form of the declared index.
        if (cached := getattr(self, "_julia_scope_declared", None)) is not None:
            return cached
        index: dict[tuple[str, str], dict[str, str]] = {}
        parser = self._julia_tree_sitter_parser()
        if parser is not None:
            try:
                for path in sorted(rglob_files(self.repo_path, "*" + cs.EXT_JL)):
                    if not path.is_file():
                        continue
                    rel = path.relative_to(self.repo_path).as_posix()
                    if self._julia_candidate_excluded(rel):
                        continue
                    try:
                        tree = parser.parse(path.read_bytes())
                    except OSError:
                        continue
                    stack: list[tuple[Node, list[str]]] = [(tree.root_node, [])]
                    while stack:
                        node, chain = stack.pop()
                        child_chain = chain
                        if node.type == cs.TS_JULIA_MODULE_DEFINITION:
                            name = next(
                                (
                                    safe_decode_text(child)
                                    for child in node.named_children
                                    if child.type == cs.TS_JULIA_IDENTIFIER
                                ),
                                None,
                            )
                            if name:
                                index.setdefault(
                                    (rel, cs.SEPARATOR_DOT.join(chain)), {}
                                )[name] = cs.SEPARATOR_DOT.join(chain + [name])
                                child_chain = chain + [name]
                        stack.extend((child, child_chain) for child in node.children)
            except OSError:
                pass
        self._julia_scope_declared = index
        return index

    def _julia_find_in_scope(
        self, segs: list[str], module_qn: str, scope: str
    ) -> str | None:
        # `using .X` in `module S` names a submodule of S declared in this
        # same file; the leading path segments extend the scope chain.
        if not segs:
            return None
        chain = cs.SEPARATOR_DOT.join([scope, *segs[:-1]])
        suffix = (
            self._julia_scope_declared_index()
            .get((self._julia_module_rel_file(module_qn), chain), {})
            .get(segs[-1])
        )
        return cs.SEPARATOR_DOT.join([module_qn, suffix]) if suffix else None

    def julia_member_qn_candidates(self, module_qn: str, name: str) -> list[str]:
        # A Julia function qn carries the file's DECLARED module segment
        # (`api.jl` declaring `module api` registers `proj.api.api.alpha`).
        candidates = [f"{module_qn}{cs.SEPARATOR_DOT}{name}"]
        rel_file = self._julia_module_rel_file(module_qn)
        for declared, files in self._julia_declared_modules().items():
            if rel_file in files:
                candidates.append(
                    f"{module_qn}{cs.SEPARATOR_DOT}{declared}{cs.SEPARATOR_DOT}{name}"
                )
        return candidates

    def _julia_module_rel_file(self, module_qn: str) -> str:
        dir_parts = self._julia_dir_parts(module_qn)
        stem = module_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        return cs.SEPARATOR_SLASH.join([*dir_parts, stem + cs.EXT_JL])

    def _julia_find_by_declared_module(
        self, name: str, module_qn: str, importer_root: str | None = None
    ) -> str | None:
        if not name:
            return None
        hits = self._julia_declared_modules().get(name)
        if hits and importer_root is not None:
            hits = {
                hit for hit in hits if self._julia_nested_pkg_root(hit) == importer_root
            }
        if not hits:
            return None
        if len(hits) == 1:
            return next(iter(hits))
        base = self._julia_dir_parts(module_qn)
        best = max(sorted(hits), key=lambda f: self._julia_dir_prefix_score(base, f))
        if self._julia_dir_prefix_score(base, best) > 0:
            return best
        return None

    def _julia_find_by_path(
        self, dotted: str, depth: int, module_qn: str, importer_root: str | None = None
    ) -> str | None:
        segs = dotted.split(cs.SEPARATOR_DOT)
        if not segs or not segs[0]:
            return None
        if depth > 0:
            # `.S` resolves from the importer's dir; each `..` climbs one.
            # Climbing above the project root names no file in this repo.
            dir_parts = self._julia_dir_parts(module_qn)
            climb = depth - 1
            if climb > len(dir_parts):
                return None
            bases = (dir_parts[: len(dir_parts) - climb],)
        else:
            bases = ((), ("src",))
        candidates: set[str] = set()
        for base in bases:
            variants = [segs, [s.lower() for s in segs]]
            if len(segs) > 1:
                variants.append(segs[:-1] + [segs[-1].lower()])
            for variant in variants:
                candidates.add("/".join(list(base) + variant) + cs.EXT_JL)
        found = sorted(
            c
            for c in candidates
            # `is_regular_file` never raises: `Path.is_file` did on Python
            # 3.12 and 3.13 inside a folder cgr may not enter (#3750).
            if is_regular_file(self.repo_path / c)
            and not self._julia_candidate_excluded(c)
            and (
                importer_root is None or self._julia_nested_pkg_root(c) == importer_root
            )
        )
        return found[0] if found else None

    def _julia_candidate_excluded(self, rel_file: str) -> bool:
        # The same exclude/unignore predicate the indexer walks with, so an
        # excluded generated module cannot win import resolution. Its name
        # rule too: these indexes are filled by `rglob_files`, and a file or folder
        # whose name is not UTF-8 would carry it into the import map (#3722).
        if not is_utf8_name(rel_file):
            return True
        parts = rel_file.split(cs.SEPARATOR_SLASH)
        return should_skip_rel_file(
            rel_file,
            tuple(parts[:-1]),
            exclude_paths=self.exclude_paths,
            unignore_paths=self.unignore_paths,
        )

    def _julia_find_by_name(
        self, name: str, module_qn: str | None = None, importer_root: str | None = None
    ) -> str | None:
        if not name:
            return None
        index = self._julia_file_stem_index()
        base = self._julia_dir_parts(module_qn) if module_qn else ()

        for key in dict.fromkeys((name, name.lower(), _julia_snake_case(name))):
            hits = index.get(key)
            if hits and importer_root is not None:
                hits = {
                    hit
                    for hit in hits
                    if self._julia_nested_pkg_root(hit) == importer_root
                }
            if not hits:
                continue
            if len(hits) == 1:
                return next(iter(hits))
            if base:
                best = max(
                    sorted(hits),
                    key=lambda f: self._julia_dir_prefix_score(base, f),
                )
                if self._julia_dir_prefix_score(base, best) > 0:
                    return best
        return None

    def _julia_file_stem_index(self) -> dict[str, set[str]]:
        if (cached := getattr(self, "_julia_file_stems", None)) is not None:
            return cached
        index: dict[str, set[str]] = {}
        try:
            for path in rglob_files(self.repo_path, "*" + cs.EXT_JL):
                if not path.is_file():
                    continue
                rel = path.relative_to(self.repo_path).as_posix()
                if self._julia_candidate_excluded(rel):
                    continue
                stem = path.stem
                for key in dict.fromkeys((stem, stem.lower(), _julia_snake_case(stem))):
                    index.setdefault(key, set()).add(rel)
        except OSError:
            pass
        self._julia_file_stems = index
        return index

    def _julia_resolve_module_path(
        self,
        dotted: str,
        depth: int,
        module_qn: str,
        scope: str | None = None,
    ) -> str:
        # Module qns are rooted at the FULL project name (a dotted repo dir
        # like `Symbolics.jl` keeps both segments).
        project_root = self.project_name
        # `using .First` in `module Outer` names a submodule of `Outer`,
        # not a sibling file (in-file submodules have no path of their own).
        if depth > 0 and scope is not None:
            segs = dotted.split(cs.SEPARATOR_DOT)
            if target_qn := self._julia_find_in_scope(segs, module_qn, scope):
                return target_qn
        # Relative imports stay inside the importer's package root.
        importer_root = (
            self._julia_nested_pkg_root(
                cs.SEPARATOR_SLASH.join(self._julia_dir_parts(module_qn))
            )
            if depth > 0
            else None
        )
        # Climbing above the project root names no file in this repo.
        over_climb = depth > 1 and depth - 1 > len(self._julia_dir_parts(module_qn))
        # An absolute dotted import names an external package unless it
        # starts with this project's own name (a self-reference).
        self_ref = cs.SEPARATOR_DOT in dotted and self._julia_current_package_prefix(
            dotted
        )
        # The exact-path lookup is a first-party link only: an absolute
        # dotted import names an external package unless it starts with
        # this project's own name (issue #1882 review).
        rel_file = (
            self._julia_find_by_path(dotted, depth, module_qn, importer_root)
            if depth > 0 or self_ref
            else None
        )
        if rel_file is None and not over_climb and (depth > 0 or self_ref):
            rel_file = self._julia_find_by_name(
                dotted.rsplit(cs.SEPARATOR_DOT, maxsplit=1)[-1],
                module_qn,
                importer_root,
            )
        if (
            rel_file is None
            and not over_climb
            and (depth > 0 or cs.SEPARATOR_DOT not in dotted or self_ref)
        ):
            # The declared name may match neither the file path nor the
            # file stem: the declared-module index is the last first-party
            # link before externalising.
            rel_file = self._julia_find_by_declared_module(
                dotted.rsplit(cs.SEPARATOR_DOT, maxsplit=1)[-1],
                module_qn,
                importer_root,
            )
        if rel_file is not None:
            rel_module = rel_file[: -len(cs.EXT_JL)].replace(
                cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT
            )
            return f"{project_root}{cs.SEPARATOR_DOT}{rel_module}"
        if depth > 0 and not over_climb:
            # No file matched: build the qn the relative path points at,
            # climbing the importer's dir tree by the path's depth.
            dir_parts = self._julia_dir_parts(module_qn)
            climb = depth - 1
            base = dir_parts[: len(dir_parts) - climb]
            parts = base + dotted.split(cs.SEPARATOR_DOT)
            return f"{project_root}{cs.SEPARATOR_DOT}{cs.SEPARATOR_DOT.join(parts)}"
        return dotted  # external (stdlib / package)

    def _julia_current_package_prefix(self, dotted: str) -> bool:
        # An absolute dotted import starts with this package's own name: the
        # project name, or the checkout directory's (conventionally `Pkg.jl`,
        # the `.jl` optional). A dotted directory no longer shares its name
        # with the project, which gets a derived one instead (#2412).
        names = {self.project_name.lower(), self.repo_path.name.lower()} - {""}
        suffix = cs.EXT_JL.lower()
        prefixes = {p for name in names for p in (name, name.removesuffix(suffix))}
        dotted_l = dotted.lower()
        return any(
            dotted_l == prefix or dotted_l.startswith(prefix + cs.SEPARATOR_DOT)
            for prefix in prefixes
        )

    def _update_lua_tables(
        self,
        imports: dict[str, str | None],
        name: str,
        value: Node | None,
        module_qn: str,
    ) -> None:
        """Note the module a chunk name holds, or None when a call made its
        value: what that call returns is not known."""
        if value and (required := self.lua_require_module(value, module_qn)):
            imports[name] = required
        elif lua_utils.is_unknown_result(value):
            imports[name] = None
        else:
            imports.pop(name, None)

    def _record_lua_aliases(self, root: Node, module_qn: str) -> None:
        # The other module may sort later. Keep the source name and look
        # up the table it returns only after all files have been scanned.
        aliases: dict[str, LuaMemberAlias] = {}
        # The fields that hold a function written at that field.
        declared: set[str] = set()
        # A require inside a function never redirects a chunk-level copy.
        imports: dict[str, str | None] = {}
        writes = lua_utils.chunk_writes(root)
        pending = next(writes, None)
        for members in lua_utils.member_statements(root):
            while pending and pending[0] <= members[0][1].start_byte:
                self._update_lua_tables(imports, pending[1], pending[2], module_qn)
                pending = next(writes, None)
            # Every value is read before any field of the statement is written.
            targets = [
                self._stored_lua_alias(
                    self._lua_alias_target(value, module_qn, imports), aliases, declared
                )
                for _, value in members
            ]
            for (key, value), target in zip(members, targets, strict=True):
                aliases.pop(key, None)
                declared.discard(key)
                if target:
                    aliases[key] = target
                elif value.type in cs.SPEC_LUA_FUNCTION_TYPES:
                    declared.add(key)
        if aliases:
            self.lua_member_aliases[module_qn] = aliases

    @staticmethod
    def _stored_lua_alias(
        target: LuaMemberAlias | None,
        aliases: Mapping[str, LuaMemberAlias],
        declared: Collection[str],
    ) -> LuaMemberAlias | None:
        """What a copied field holds now: field assignment copies the function
        currently stored there, not the name it was read by."""
        if target is None or target.imported:
            return target
        return aliases.get(
            target.name, target._replace(declared=target.name in declared)
        )

    def _lua_alias_target(
        self, value: Node, module_qn: str, imports: Mapping[str, str | None]
    ) -> LuaMemberAlias | None:
        if value.type == cs.TS_LUA_IDENTIFIER and (name := safe_decode_text(value)):
            return LuaMemberAlias(module_qn, name, False)
        if value.type != cs.TS_DOT_INDEX_EXPRESSION:
            return None
        table = value.child_by_field_name(cs.TS_LUA_FIELD_TABLE)
        member = safe_decode_text(value.child_by_field_name(cs.FIELD_FIELD))
        if table is None or not member:
            return None
        if table.type == cs.TS_LUA_IDENTIFIER and (owner := safe_decode_text(table)):
            if owner in imports:
                imported = imports[owner]
                return LuaMemberAlias(imported, member, True) if imported else None
            return LuaMemberAlias(
                module_qn, f"{owner}{cs.SEPARATOR_DOT}{member}", False
            )
        if required := self.lua_require_module(table, module_qn):
            return LuaMemberAlias(required, member, True)
        return None

    def lua_require_module(self, value: Node, module_qn: str) -> str | None:
        if (
            value.type == cs.TS_LUA_FUNCTION_CALL
            and self._lua_is_require_call(value)
            and (path := self._lua_extract_require_arg(value))
        ):
            return self._resolve_lua_module_path(path, module_qn)
        return None

    def _lua_is_require_call(self, call_node: Node) -> bool:
        first_child = call_node.children[0] if call_node.children else None
        if first_child and first_child.type == cs.TS_IDENTIFIER:
            return safe_decode_text(first_child) == cs.IMPORT_REQUIRE
        return False

    def _lua_is_pcall_require(self, call_node: Node) -> bool:
        first_child = call_node.children[0] if call_node.children else None
        if not (
            first_child
            and first_child.type == cs.TS_IDENTIFIER
            and safe_decode_text(first_child) == "pcall"
        ):
            return False

        args = call_node.child_by_field_name(cs.FIELD_ARGUMENTS)
        if not args:
            return False

        first_arg_node = next(
            (
                child
                for child in args.children
                if child.type not in cs.PUNCTUATION_TYPES
            ),
            None,
        )

        return (
            first_arg_node is not None
            and first_arg_node.type == cs.TS_IDENTIFIER
            and safe_decode_text(first_arg_node) == cs.IMPORT_REQUIRE
        )

    def _lua_extract_require_arg(self, call_node: Node) -> str | None:
        args = call_node.child_by_field_name(cs.FIELD_ARGUMENTS)
        candidates = args.children if args else call_node.children
        for node in candidates:
            if node.type in cs.LUA_STRING_TYPES:
                if decoded := safe_decode_text(node):
                    return decoded.strip("'\"")
        return None

    def _lua_extract_pcall_require_arg(self, call_node: Node) -> str | None:
        args = call_node.child_by_field_name(cs.FIELD_ARGUMENTS)
        if not args:
            return None
        found_require = False
        for child in args.children:
            if found_require and child.type in cs.LUA_STRING_TYPES:
                if decoded := safe_decode_text(child):
                    return decoded.strip("'\"")
            if (
                child.type == cs.TS_IDENTIFIER
                and safe_decode_text(child) == cs.IMPORT_REQUIRE
            ):
                found_require = True
        return None

    def _lua_extract_assignment_lhs(self, call_node: Node) -> str | None:
        return lua_utils.extract_assigned_name(
            call_node, accepted_var_types=(cs.TS_IDENTIFIER,)
        )

    def _lua_extract_pcall_assignment_lhs(self, call_node: Node) -> str | None:
        return lua_utils.extract_pcall_second_identifier(call_node)

    def _resolve_lua_module_path(self, import_path: str, current_module: str) -> str:
        if import_path.startswith(("./", "../")):
            return _lua_relative_module(import_path, current_module)
        dotted = import_path.replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT)

        relative = dotted.replace(cs.SEPARATOR_DOT, cs.SEPARATOR_SLASH)
        try:
            if target := self._lua_module_at(self.repo_path, relative, dotted):
                return f"{self.project_name}.{target}"

            # Without a package.path, don't guess between competing roots.
            matches = [
                f"{self.project_name}.{root}.{target}"
                for root in cs.LUA_MODULE_ROOTS
                if (
                    target := self._lua_module_at(
                        self.repo_path / root, relative, dotted
                    )
                )
            ]
            if len(matches) == 1:
                return matches[0]
        except OSError:
            pass
        return dotted

    @staticmethod
    def _lua_module_at(root: Path, relative: str, dotted: str) -> str | None:
        if (root / f"{relative}{cs.EXT_LUA}").is_file() or (
            relative != dotted and (root / f"{dotted}{cs.EXT_LUA}").is_file()
        ):
            return dotted
        if (root / relative / f"{cs.INDEX_LUA_INIT}{cs.EXT_LUA}").is_file():
            return f"{dotted}.{cs.INDEX_LUA_INIT}"
        return None

    def _lua_is_stdlib_call(self, call_node: Node) -> bool:
        if not call_node.children:
            return False

        first_child = call_node.children[0]
        if first_child.type == cs.TS_DOT_INDEX_EXPRESSION and (
            first_child.children and first_child.children[0].type == cs.TS_IDENTIFIER
        ):
            module_name = safe_decode_text(first_child.children[0])
            return module_name in cs.LUA_STDLIB_MODULES

        return False

    def _lua_extract_stdlib_module(self, call_node: Node) -> str | None:
        if not call_node.children:
            return None

        first_child = call_node.children[0]
        if first_child.type == cs.TS_DOT_INDEX_EXPRESSION and (
            first_child.children and first_child.children[0].type == cs.TS_IDENTIFIER
        ):
            return safe_decode_text(first_child.children[0])

        return None
