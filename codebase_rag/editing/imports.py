"""Import statement rewriting for rename and move (issue #1530).

`rename` and `move` must update the statements that import a symbol, not
only the sites that use it. The `IMPORTS` edges know every statement
(issue #1522: file, span, bound alias, imported symbol), so a rewrite is a
span replacement per statement, applied through the span-preserving
patcher (issue #1529) so nothing around the statement changes.

Each language handler takes the statement text at the site and returns its
replacement:

- retarget a symbol to a new module (the move), keeping the alias and,
  when the statement imported several names, splitting off the moved one;
- rename the imported symbol, keeping the alias so use sites stay valid;
- retarget a whole-module import when the module itself moved.

Re-export chains: a barrel (`export { x } from './a'`, `from a import x` in
an `__init__`) is an importer like any other and is retargeted at the leaf;
its own re-export of the name is left intact, so files importing through the
barrel keep working. `__all__` entries are string literals and are rewritten
on a rename through the same span mechanism.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from ..language_spec import get_language_for_extension
from ..parser_loader import load_parsers
from .patcher import Patcher


class ImportSite(NamedTuple):
    """One IMPORTS edge: where a statement binds a name from a module."""

    path: str
    line: int
    col: int
    end_line: int
    end_col: int
    alias: str | None
    imported_name: str | None


class SymbolMove(NamedTuple):
    """A symbol leaving `old_module` for `new_module`, optionally renamed.

    Module names are language-native import paths (`pkg.util`, `./util`,
    `crate::util`, `a.b`, `mod/pkg`), the form the statements spell them in;
    `new_module_path` is the moved file's repo-relative path, needed for the
    relative specifiers JS/TS write.
    """

    symbol: str
    old_module: str
    new_module: str
    new_name: str | None = None
    new_module_path: str | None = None
    # A rename that also rebinds: a bare `import x` becomes `import y` (the
    # use sites are renamed with it); an aliased entry keeps its alias.
    rebind: bool = False


ANY_MODULE = "*"


class RewriteError(ValueError):
    """The statement at a site could not be rewritten as asked."""


class Rewrite(NamedTuple):
    path: str
    line: int
    col: int
    before: str
    after: str


# --- helpers ------------------------------------------------------------------


def _indent_of(text: str) -> str:
    return text[: len(text) - len(text.lstrip())]


def _span_bytes(source: bytes, site: ImportSite) -> tuple[int, int]:
    from .patcher import line_col_to_byte

    start = line_col_to_byte(source, site.line, site.col)
    end = line_col_to_byte(source, site.end_line, site.end_col)
    return start, end


def _split_on_as(entry: str) -> list[str]:
    # `a as b as c` -> ["a", "b", "c"] without a regex: scanning a
    # whitespace-delimited pattern over a long run is super-linear (S8786),
    # a single whitespace tokenisation is not.
    tokens = entry.split()
    parts: list[str] = []
    current: list[str] = []
    for index, token in enumerate(tokens):
        if token == "as" and current and index < len(tokens) - 1:
            parts.append(" ".join(current))
            current = []
        else:
            current.append(token)
    parts.append(" ".join(current))
    return parts


def _local_name(entry: str) -> str:
    # `a as b` -> b, `a` -> a (Python/TS/Rust forms alike).
    return _split_on_as(entry)[-1]


def _imported(entry: str) -> str:
    return _split_on_as(entry)[0]


def _rewrite_entry(entry: str, new_name: str | None, keep_local: bool) -> str:
    """`a as b` with the symbol renamed to `new_name`, keeping the local name.

    A bare `a` renamed to `c` binds `c` unless `keep_local` asks to keep the
    old local name through an alias (`c as a`).
    """
    imported = _imported(entry)
    local = _local_name(entry)
    target = new_name or imported
    if local != imported:
        return f"{target} as {local}"
    if keep_local and target != local:
        return f"{target} as {local}"
    return target


def _module_matches(spelled: str, move: SymbolMove) -> bool:
    return move.old_module in (ANY_MODULE, spelled)


def _target_module(spelled: str, move: SymbolMove) -> str:
    return spelled if move.old_module == ANY_MODULE else move.new_module


def _relative_specifier(importer_path: str, target_path: str) -> str:
    importer_dir = Path(importer_path).parent
    target = Path(target_path)
    rel = Path(*[".."] * 0)
    try:
        rel = target.relative_to(importer_dir)
        spec = f"./{rel.as_posix()}"
    except ValueError:
        ups = []
        current = importer_dir
        while True:
            try:
                rel = target.relative_to(current)
                break
            except ValueError:
                ups.append("..")
                if current == Path():
                    raise
                current = current.parent
        spec = "/".join([*ups, rel.as_posix()])
    spec = re.sub(r"\.(ts|tsx|js|jsx|mjs|cjs)$", "", spec)
    return spec[:-6] if spec.endswith("/index") else spec


# --- Python -------------------------------------------------------------------

# `from module import names` is matched in three anchored steps: each
# sub-pattern is unambiguous at its own start position, so matching stays
# linear where one statement-wide regex is super-linear (S8786), and the
# names run to the end of the statement by construction.
_PY_FROM_LEAD = re.compile(r"\s*from\s+")
_PY_FROM_MODULE = re.compile(r"[\w.]+")
_PY_FROM_MID = re.compile(r"\s+import\s+")


def _match_py_from(statement: str) -> tuple[str, str, str, str] | None:
    lead = _PY_FROM_LEAD.match(statement)
    if lead is None:
        return None
    module = _PY_FROM_MODULE.match(statement, lead.end())
    if module is None:
        return None
    mid = _PY_FROM_MID.match(statement, module.end())
    if mid is None:
        return None
    names = statement[mid.end() :]
    if not names:
        return None
    return lead.group(0), module.group(0), mid.group(0), names


_PY_IMPORT = re.compile(
    r"^(?P<lead>\s*import\s+)(?P<module>[\w.]+)(?P<rest>(?:\s+as\s+\w+)?\s*)$", re.S
)


def _split_names(names: str) -> tuple[list[str], str, str]:
    # Returns the entries, the opening decoration (`(` + whitespace) and the
    # closing one, so a parenthesised list keeps its shape.
    stripped = names.strip()
    open_deco = close_deco = ""
    if stripped.startswith("("):
        inner = stripped[1:-1]
        open_deco = "(" + inner[: len(inner) - len(inner.lstrip())]
        close_deco = inner[len(inner.rstrip()) :] + ")"
        stripped = inner.strip().rstrip(",")
    entries = [e.strip() for e in stripped.split(",") if e.strip()]
    return entries, open_deco, close_deco


_PY_NAME_SEPARATORS = frozenset("(),")


def _comment_end(names: str, position: int) -> int:
    """Where the `#` comment at `position` ends: its newline, or the end."""
    newline = names.find("\n", position)
    return len(names) if newline == -1 else newline


def _py_entry_spans(names: str) -> list[tuple[int, int]]:
    """Where each imported entry (`a`, `a as b`) sits in a names list.

    Separators, parentheses, line continuations and `#` comments are skipped,
    so an entry is its own text and nothing else. Splitting on commas carried
    the line breaks and a previous line's comment into the next entry, which
    then read as `#` and never matched (issue #2875).
    """
    spans: list[tuple[int, int]] = []
    start = end = -1
    position = 0
    while position < len(names):
        char = names[position]
        if char == "#":
            position = _comment_end(names, position)
            continue
        if char in _PY_NAME_SEPARATORS:
            if start >= 0:
                spans.append((start, end))
                start = -1
        elif not (char.isspace() or char == "\\"):
            if start < 0:
                start = position
            end = position + 1
        position += 1
    if start >= 0:
        spans.append((start, end))
    return spans


def _replace_entries(
    names: str, spans: list[tuple[int, int]], replacements: dict[str, str]
) -> str:
    """`names` with each entry in `replacements` swapped for its new text;
    everything between the entries stays byte for byte (issue #2875)."""
    rewritten = names
    for start, end in reversed(spans):
        entry = names[start:end]
        if entry in replacements:
            rewritten = rewritten[:start] + replacements[entry] + rewritten[end:]
    return rewritten


def _py_rewrite_entry(entry: str, move: SymbolMove) -> str:
    parts = _split_on_as(entry)
    if move.rebind and move.new_name and parts == [move.symbol, move.symbol]:
        stripped = entry.strip()
        width = len(move.symbol)
        if (
            len(stripped) > 2 * width
            and stripped.startswith(move.symbol)
            and stripped.endswith(move.symbol)
        ):
            lead = entry[: len(entry) - len(entry.lstrip())]
            tail = entry[len(entry.rstrip()) :]
            middle = stripped[width : len(stripped) - width]
            return f"{lead}{move.new_name}{middle}{move.new_name}{tail}"
    return _rewrite_entry(entry, move.new_name, keep_local=not move.rebind)


def _py_rewrite(statement: str, move: SymbolMove) -> str | None:
    if parsed := _match_py_from(statement):
        lead, module, mid, raw_names = parsed
        # main's token parser (linear time) with rename-op's module test, so
        # ANY_MODULE still widens the match to every module (issue #1530).
        if not _module_matches(module, move):
            return None
        names = raw_names.rstrip()
        tail = raw_names[len(names) :]
        _, open_deco, close_deco = _split_names(names)
        spans = _py_entry_spans(raw_names)
        entries = [raw_names[start:end] for start, end in spans]
        moved = [e for e in entries if _imported(e) == move.symbol]
        if not moved:
            return None
        kept = [e for e in entries if _imported(e) != move.symbol]
        # Every entry binding the symbol moves: `helper, helper as h` binds it
        # twice, and keeping only the first would drop the `h` binding. The
        # local name is kept unless the move rebinds it, in which case the use
        # sites follow the new binding. Keep explicit self-aliases: Python
        # type checkers use `from .util import name as name` as a public export.
        moved_entries = [_py_rewrite_entry(entry, move) for entry in moved]
        new_module = _target_module(module, move)
        if new_module == module:
            # Same module (a rename): only the renamed entries' own text
            # changes. Line breaks, trailing commas, comments and alignment
            # elsewhere in the statement stay byte for byte (issue #2875).
            by_entry = dict(zip(moved, moved_entries, strict=True))
            rewritten = _replace_entries(raw_names, spans, by_entry)
            return f"{lead}{module}{mid}{rewritten}"
        moved_stmt = f"{lead}{new_module}{mid}{', '.join(moved_entries)}"
        if not kept:
            return f"{moved_stmt}{tail}"
        kept_stmt = f"{lead}{module}{mid}{open_deco}{', '.join(kept)}{close_deco}"
        indent = _indent_of(statement.splitlines()[0])
        return f"{kept_stmt}\n{indent}{moved_stmt.lstrip()}{tail}"
    if (
        (m := _PY_IMPORT.match(statement))
        and m.group("module") == move.old_module
        and move.symbol == move.old_module
    ):
        return f"{m.group('lead')}{move.new_module}{m.group('rest')}"
    return None


# --- JavaScript / TypeScript ---------------------------------------------------

_JS_SPEC = re.compile(r"""(?P<q>['"])(?P<spec>[^'"]+)(?P=q)""")
_JS_NAMED = re.compile(r"\{(?P<names>[^}]*)\}")
# The leading keyword and any type-only modifier ("import ", "export type "),
# so a default clause after it can be separated from the moved statement.
# `type` must be absorbed here: left as residue it reads as a default binding,
# and `import type from './util'` is VALID TypeScript (a default import named
# `type`), so the patcher's parse gate would pass corrupt output through.
_JS_KEYWORD = re.compile(r"\s*(?:import|export)\s+(?:type\s+)?")


# `const { pad, pad: p } = U` (or `= require("./u")`): a destructure that
# reads exports by key (issue #3252).
_JS_DECLARATIONS = frozenset({cs.TS_LEXICAL_DECLARATION, cs.TS_VARIABLE_DECLARATION})


def _js_destructured_keys(pattern: Node) -> Iterator[tuple[Node, Node, bool]]:
    """Each key an object pattern reads, with the local it binds and whether
    it is a shorthand, in the shapes the index binds: `{ pad }`, `{ pad: p }`
    and either with a default (`{ pad = d }`, `{ pad: p = d }`). A shorthand's
    key is its local."""
    for entry in pattern.named_children:
        node = (
            entry.child_by_field_name(cs.FIELD_LEFT)
            if entry.type == cs.TS_OBJECT_ASSIGNMENT_PATTERN
            else entry
        )
        if node is None:
            continue
        if node.type == cs.TS_SHORTHAND_PROPERTY_IDENTIFIER_PATTERN:
            yield node, node, True
        elif node.type == cs.TS_PAIR_PATTERN and (pair := _js_pair_key(node)):
            key, local = pair
            yield key, local, False


def _js_pair_key(pair: Node) -> tuple[Node, Node] | None:
    """The key of `{ pad: p }` or `{ pad: p = d }` and the local `p` it binds;
    any other value shape (a nested pattern) binds no local the index tracks."""
    key = pair.child_by_field_name(cs.FIELD_KEY)
    value = pair.child_by_field_name(cs.FIELD_VALUE)
    if value is not None and value.type == cs.TS_ASSIGNMENT_PATTERN:
        value = value.child_by_field_name(cs.FIELD_LEFT)
    if key is None or value is None or value.type != cs.TS_IDENTIFIER:
        return None
    return key, value


def _node_text(node: Node) -> str:
    return (node.text or b"").decode(cs.ENCODING_UTF8)


def _js_object_patterns(source: bytes, importer_path: str) -> list[Node]:
    """The object patterns a `const`/`let`/`var` statement destructures into;
    none for any other statement or an importer no parser reads."""
    language = get_language_for_extension(Path(importer_path).suffix)
    parser = (
        load_parsers()[0].get(language)
        if isinstance(language, cs.SupportedLanguage)
        else None
    )
    if parser is None:
        return []
    declaration = next(iter(parser.parse(source).root_node.named_children), None)
    if declaration is None or declaration.type not in _JS_DECLARATIONS:
        return []
    return [
        pattern
        for declarator in declaration.named_children
        if declarator.type == cs.TS_VARIABLE_DECLARATOR
        and (pattern := declarator.child_by_field_name(cs.FIELD_NAME)) is not None
        and pattern.type == cs.TS_OBJECT_PATTERN
    ]


def _js_destructure_rewrite(
    statement: str,
    move: SymbolMove,
    importer_path: str,
    bound: frozenset[str] | None,
) -> str | None:
    """The destructure with the renamed symbol's key renamed (issue #3252).

    `{ pad: p }` keeps its local `p`; a shorthand `{ pad }` rebinds with
    its uses, as a bare `import { pad }` does, or keeps its local by
    spelling the key out (`{ padLeft: pad }`). `{ pad: pad }` binds the
    symbol's own name too, so a rebinding rename renames that local with
    the uses it has just renamed. Only the entries binding a
    local of `bound` are the import's: one declaration can destructure
    another object too (`const { pad: p } = other, { pad: q } = U`). The
    statement is parsed, so a comment or a default beside a key is kept. A
    move cannot retarget a namespace the statement does not name, so only a
    rename is rewritten.
    """
    if move.old_module != ANY_MODULE or move.new_name is None:
        return None
    source = statement.encode(cs.ENCODING_UTF8)
    patterns = _js_object_patterns(source, importer_path)
    if not patterns:
        return None
    edits = [
        edit
        for pattern in patterns
        for key, local, shorthand in _js_destructured_keys(pattern)
        for edit in _js_destructure_key_edits(
            key, local, shorthand, move, move.new_name, bound
        )
    ]
    return _splice(source, edits).decode(cs.ENCODING_UTF8)


def _js_destructure_key_edits(
    key: Node,
    local: Node,
    shorthand: bool,
    move: SymbolMove,
    new_name: str,
    bound: frozenset[str] | None,
) -> list[tuple[Node, str]]:
    """The edits one destructured entry takes, or none when it is not the
    renamed symbol's or binds a local outside `bound`."""
    local_name = _node_text(local)
    if _node_text(key) != move.symbol or (
        bound is not None and local_name not in bound
    ):
        return []
    if shorthand:
        # `{ pad }` rebinds with its uses, or keeps its local by spelling the
        # key out (`{ padLeft: pad }`).
        if move.rebind:
            return [(key, new_name)]
        return [(key, new_name + cs.PATCH_SHORTHAND_KEY_SEPARATOR + move.symbol)]
    edits = [(key, new_name)]
    if move.rebind and local_name == move.symbol:
        edits.append((local, new_name))
    return edits


def _splice(source: bytes, edits: list[tuple[Node, str]]) -> bytes:
    """`source` with each edit's node replaced by its text, back to front so
    the earlier offsets stay valid."""
    for node, text in sorted(edits, key=lambda e: e[0].start_byte, reverse=True):
        source = (
            source[: node.start_byte]
            + text.encode(cs.ENCODING_UTF8)
            + source[node.end_byte :]
        )
    return source


def _with_entries(statement: str, named: re.Match[str], new: dict[str, str]) -> str:
    """The import with entries of its braces replaced, their spacing kept."""
    names = ",".join(
        entry.replace(entry.strip(), new.get(entry.strip(), entry.strip()), 1)
        for entry in named.group("names").split(",")
    )
    return statement[: named.start("names")] + names + statement[named.end("names") :]


def _js_rewrite(
    statement: str,
    move: SymbolMove,
    importer_path: str,
    bound: frozenset[str] | None = None,
) -> str | None:
    if (
        destructured := _js_destructure_rewrite(statement, move, importer_path, bound)
    ) is not None:
        return destructured
    spec_match = _JS_SPEC.search(statement)
    if spec_match is None or not _module_matches(spec_match.group("spec"), move):
        return None
    if move.old_module == ANY_MODULE:
        new_spec = spec_match.group("spec")
    elif move.new_module_path is not None:
        new_spec = _relative_specifier(importer_path, move.new_module_path)
    else:
        new_spec = move.new_module
    named = _JS_NAMED.search(statement)
    if named is None:
        # Namespace, default or require of the whole module: retarget only
        # when the module itself moved.
        if move.symbol == move.old_module:
            return (
                statement[: spec_match.start("spec")]
                + new_spec
                + statement[spec_match.end("spec") :]
            )
        return None
    entries = [e.strip() for e in named.group("names").split(",") if e.strip()]
    moved = [e for e in entries if _imported(e) == move.symbol]
    if not moved:
        return None
    kept = [e for e in entries if _imported(e) != move.symbol]
    rewritten_moved = [
        _rewrite_entry(entry, move.new_name, keep_local=not move.rebind)
        for entry in moved
    ]
    moved_entries = ", ".join(rewritten_moved)
    head = statement[: named.start()]
    between = statement[named.end() : spec_match.start("spec")]
    tail = statement[spec_match.end("spec") :]
    if new_spec == spec_match.group("spec"):
        # Same specifier (a rename): one statement, entries rewritten in place.
        by_entry = dict(zip(moved, rewritten_moved, strict=True))
        return _with_entries(statement, named, by_entry)
    # `head` carries any default/namespace clause ("import def, "), which binds
    # a name from the ORIGINAL module: it must stay there, never be redeclared
    # in the moved statement nor follow the symbol to the new module.
    keyword = _JS_KEYWORD.match(head)
    moved_head = keyword.group(0) if keyword else head
    moved_stmt = f"{moved_head}{{ {moved_entries} }}{between}{new_spec}{tail}"
    indent = _indent_of(statement)
    if not kept:
        default_clause = head[len(moved_head) :].rstrip().rstrip(",").rstrip()
        if not default_clause:
            return moved_stmt
        # The named list emptied but a default binding remains behind.
        kept_stmt = (
            f"{head[: len(moved_head)]}{default_clause}{between}{move.old_module}{tail}"
        )
        return f"{kept_stmt}\n{indent}{moved_stmt.lstrip()}"
    kept_stmt = f"{head}{{ {', '.join(kept)} }}{between}{move.old_module}{tail}"
    return f"{kept_stmt}\n{indent}{moved_stmt.lstrip()}"


# --- Java / Go / Rust ----------------------------------------------------------

_JAVA_IMPORT = re.compile(
    r"^(?P<lead>\s*import\s+(?:static\s+)?)(?P<path>[\w.]+)(?P<tail>\s*;\s*)$", re.S
)


def _java_rewrite(statement: str, move: SymbolMove) -> str | None:
    m = _JAVA_IMPORT.match(statement)
    if m is None:
        return None
    path = m.group("path")
    package, _dot, leaf = path.rpartition(".")
    if leaf != move.symbol or not _module_matches(package, move):
        return None
    new_package = _target_module(package, move)
    return f"{m.group('lead')}{new_package}.{move.new_name or move.symbol}{m.group('tail')}"


def _go_rewrite(statement: str, move: SymbolMove) -> str | None:
    m = _JS_SPEC.search(statement)
    if (
        m is None
        or m.group("spec") != move.old_module
        or move.symbol != move.old_module
    ):
        return None
    return statement[: m.start("spec")] + move.new_module + statement[m.end("spec") :]


# The statement is taken apart in two steps (the `use` head, then the path
# with its optional group and alias) rather than by one regex whose
# alternation count trips the complexity bar.
_RS_USE_HEAD = re.compile(r"^(?P<lead>\s*(?:pub(?:\([^)]*\))?\s+)?use\s+)")
_RS_USE_BODY = re.compile(
    r"^(?P<path>[\w:]+)(?P<group>::\{(?P<names>[^}]*)\})?(?P<alias>\s+as\s+\w+)?$"
)


def _split_rs_use(statement: str) -> tuple[str, re.Match[str], str] | None:
    """`(lead, body match, tail)` of a `use` statement, None if it is not one."""
    head = _RS_USE_HEAD.match(statement)
    if head is None:
        return None
    rest = statement[head.end() :]
    semicolon = rest.rfind(";")
    if semicolon < 0 or rest[semicolon + 1 :].strip():
        return None
    body = _RS_USE_BODY.match(rest[:semicolon].rstrip())
    if body is None:
        return None
    return head.group("lead"), body, rest[semicolon:]


def _rs_rewrite_single(
    lead: str, m: re.Match[str], tail: str, path: str, move: SymbolMove
) -> str | None:
    """`use a::b::Symbol;` -- one path, no braces."""
    prefix, _sep, leaf = path.rpartition("::")
    if leaf != move.symbol or not _module_matches(prefix, move):
        return None
    alias = m.group("alias") or ""
    new_name = move.new_name or move.symbol
    if not alias and move.new_name and not move.rebind:
        alias = f" as {move.symbol}"
    # _target_module keeps the spelled prefix under ANY_MODULE, so a
    # wildcard rename touches the name without retargeting the path.
    new_prefix = _target_module(prefix, move)
    return f"{lead}{new_prefix}::{new_name}{alias}{tail}"


def _rs_rewrite(statement: str, move: SymbolMove) -> str | None:
    parts = _split_rs_use(statement)
    if parts is None:
        return None
    lead, m, tail = parts
    path = m.group("path")
    if m.group("group") is None:
        return _rs_rewrite_single(lead, m, tail, path, move)
    if not _module_matches(path, move):
        return None
    entries = [e.strip() for e in m.group("names").split(",") if e.strip()]
    moved = [e for e in entries if _imported(e) == move.symbol]
    if not moved:
        return None
    kept = [e for e in entries if _imported(e) != move.symbol]
    moved_entries = [
        _rewrite_entry(entry, move.new_name, keep_local=not move.rebind)
        for entry in moved
    ]
    new_path = _target_module(path, move)
    if new_path == path:
        # Same path (a rename): one statement, entries rewritten in place.
        by_entry = dict(zip(moved, moved_entries, strict=True))
        rewritten = [by_entry.get(e, e) for e in entries]
        return f"{lead}{path}::{{{', '.join(rewritten)}}}{tail}"
    moved_body = (
        moved_entries[0]
        if len(moved_entries) == 1
        else "{" + ", ".join(moved_entries) + "}"
    )
    moved_stmt = f"{lead}{new_path}::{moved_body}{tail}"
    if not kept:
        return moved_stmt
    kept_body = kept[0] if len(kept) == 1 else "{" + ", ".join(kept) + "}"
    kept_stmt = f"{lead}{path}::{kept_body}{tail}"
    indent = _indent_of(statement)
    return f"{kept_stmt.rstrip()}\n{indent}{moved_stmt.lstrip()}"


# --- the rewriter -------------------------------------------------------------


class ImportRewriter:
    """Rewrite the import statements the graph knows for a symbol move."""

    def __init__(self, repo_root: Path, patcher: Patcher | None = None) -> None:
        self.repo_root = repo_root.resolve()
        self.patcher = patcher or Patcher(self.repo_root)
        self.rewrites: list[Rewrite] = []
        self.untouched: list[ImportSite] = []

    def _statement(self, site: ImportSite) -> tuple[bytes, int, int]:
        source = self.patcher.source(site.path)
        start, end = _span_bytes(source, site)
        return source, start, end

    def retarget(self, sites: Iterable[ImportSite], move: SymbolMove) -> list[Rewrite]:
        """Queue a replacement for every site that imports the moved symbol.

        Sites whose statement does not import the symbol from the old module
        (a same-named symbol from elsewhere, a wildcard) are left untouched
        and listed in `untouched`, so the caller can see what the rewrite
        deliberately did not do.
        """
        sites = list(sites)
        # The names each statement binds for the symbol, so a statement
        # binding other names too rewrites only these.
        bound: dict[tuple[str, int, int], set[str]] = {}
        for site in sites:
            if site.alias:
                bound.setdefault((site.path, site.line, site.col), set()).add(
                    site.alias
                )
        applied: list[Rewrite] = []
        seen: set[tuple[str, int, int]] = set()
        for site in sites:
            # `from a import b as c, d` yields one edge per bound name with
            # the same statement span; the statement is rewritten once.
            span_key = (site.path, site.line, site.col)
            if span_key in seen:
                continue
            seen.add(span_key)
            language = get_language_for_extension(Path(site.path).suffix)
            source, start, end = self._statement(site)
            statement = source[start:end].decode(cs.ENCODING_UTF8)
            replacement = self._rewrite_for(
                language,
                statement,
                move,
                site.path,
                frozenset(bound.get(span_key, ())),
            )
            if replacement is None or replacement == statement:
                self.untouched.append(site)
                continue
            self.patcher.replace_span(site.path, (start, end), replacement)
            rewrite = Rewrite(site.path, site.line, site.col, statement, replacement)
            applied.append(rewrite)
            self.rewrites.append(rewrite)
        return applied

    @staticmethod
    def _rewrite_for(
        language: cs.SupportedLanguage | None,
        statement: str,
        move: SymbolMove,
        importer_path: str,
        bound: frozenset[str],
    ) -> str | None:
        if language == cs.SupportedLanguage.PYTHON:
            return _py_rewrite(statement, move)
        if language in cs.JS_TS_LANGUAGES:
            return _js_rewrite(statement, move, importer_path, bound)
        if language == cs.SupportedLanguage.JAVA:
            return _java_rewrite(statement, move)
        if language == cs.SupportedLanguage.GO:
            return _go_rewrite(statement, move)
        if language == cs.SupportedLanguage.RUST:
            return _rs_rewrite(statement, move)
        return None

    def rename_in_all(
        self, path: str, old_name: str, new_name: str
    ) -> list[tuple[int, int, int]]:
        """Rewrite `"old_name"` entries of a Python `__all__` list in `path`.

        Returns `(offset, block_start, block_end)` for every literal it
        rewrote, so a caller can later ask whether those exact entries were
        restored -- and can tell a shifted file from a restored one, because
        the block bounds move with any edit that shifts the offset.

        A count is not enough, and neither is any whole-file scan: three
        rollback checks in a row failed because they could not tell an entry
        this rename touched from one that merely matched. A pre-existing
        export of the NEW name made a complete undo look incomplete; a
        pre-existing export of the OLD name made an incomplete one look
        complete (Greptile and CGR-3, PR #1547). Offsets carry the identity
        that both aggregates discard.
        """
        source = self.patcher.source(path)
        text = source.decode(cs.ENCODING_UTF8)
        offsets: list[tuple[int, int, int]] = []
        for m in re.finditer(cs.PY_DUNDER_ALL_BLOCK_PATTERN, text, re.S):
            for literal in re.finditer(cs.PY_DUNDER_ALL_ENTRY_PATTERN, m.group(1)):
                if literal.group("name") != old_name:
                    continue
                start = m.start(1) + literal.start("name")
                self.patcher.replace_span(
                    path,
                    (
                        len(text[:start].encode(cs.ENCODING_UTF8)),
                        len(text[: start + len(old_name)].encode(cs.ENCODING_UTF8)),
                    ),
                    new_name,
                )
                # The offset PLUS the block it sits in, so a shift is
                # detectable rather than silently absorbed. An offset alone
                # is only meaningful against a file unmodified since staging;
                # if an unrelated edit moves text before this entry AND the
                # old name happens to land at the stale offset, a position-only
                # check reads it as restored (Greptile, PR #1547).
                offsets.append((start, m.start(1), m.end(1)))
        return offsets
