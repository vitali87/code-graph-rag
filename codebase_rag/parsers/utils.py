from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from loguru import logger
from tree_sitter import Language, Node, Query, QueryCursor

from .. import constants as cs
from .. import logs
from ..language_spec import decode_node_text
from ..query_predicates import compile_query, query_captures
from ..types_defs import (
    ASTNode,
    CppDefinitionSpan,
    DeferredParentLink,
    FunctionRegistryTrieProtocol,
    FunctionSpanKey,
    LanguageQueries,
    NodeType,
    OverloadSignature,
    PropertyDict,
    PropertyValue,
    ResultValue,
    SimpleNameLookup,
    SpanBinding,
    TreeSitterNodeProtocol,
)
from ..utils.path_utils import cached_relative_path, cached_resolve_posix
from . import native_trees
from .anchor_hash import anchor_hash_props
from .ast_fingerprint import fingerprint_props
from .endpoints import emit_endpoints, queue_endpoints
from .lean import utils as lean_utils

if TYPE_CHECKING:
    from ..language_spec import LanguageSpec
    from ..services import IngestorProtocol
    from ..types_defs import FunctionRegistryTrieProtocol


def direct_methods_by_name(
    class_qn: str, function_registry: FunctionRegistryTrieProtocol
) -> dict[str, tuple[str, ...]]:
    """The methods `class_qn` itself declares, by name, in registry order.

    Read off the registry once and asked by name after: finding one name's
    methods by enumerating every member of the class on each ask made a
    class's lookups cost O(asks x members) (issue #2453). A nested type's
    method, whose name holds a dot, is not the class's own.
    """
    prefix = f"{class_qn}{cs.SEPARATOR_DOT}"
    grouped: dict[str, list[str]] = {}
    for qn, node_type in function_registry.find_with_prefix(class_qn):
        if node_type != NodeType.METHOD or not qn.startswith(prefix):
            continue
        base = qn[len(prefix) :].split(cs.CHAR_PAREN_OPEN, 1)[0]
        if cs.SEPARATOR_DOT not in base:
            grouped.setdefault(base, []).append(qn)
    return {name: tuple(qns) for name, qns in grouped.items()}


def _member_name_start_point(node: Node) -> tuple[int, int]:
    """(line, column) of the definition's NAME token, falling back to the
    node start (issue #1240: the persisted coordinates let incremental runs
    rehydrate both the span key and Go's name-token alias, whose name can
    sit on a later line than the declaration start)."""
    name_node = node.child_by_field_name(cs.FIELD_NAME)
    if name_node is not None:
        if name_node.type == cs.TS_LUA_METHOD_INDEX_EXPRESSION:
            name_node = (
                name_node.child_by_field_name(cs.TS_LUA_FIELD_METHOD) or name_node
            )
        elif name_node.type == cs.TS_DOT_INDEX_EXPRESSION:
            name_node = name_node.child_by_field_name(cs.FIELD_FIELD) or name_node
    anchor = name_node if name_node is not None else node
    return anchor.start_point[0] + 1, anchor.start_point[1]


class PythonStarRules(NamedTuple):
    """What a Python `from mod import *` binds, by Python's rules: each
    module's literal `__all__` (`exports`), and, where it differs from the
    import map's own order, the order each module's import-map keys were
    last bound in (`binding_order`)."""

    exports: Mapping[str, frozenset[str]]
    binding_order: Mapping[str, Sequence[str]]


def follow_reexports(
    qn: str,
    import_mapping: dict[str, dict[str, str]],
    function_registry: FunctionRegistryTrieProtocol,
    python_stars: PythonStarRules | None = None,
    *,
    prefer_import: Callable[[str], bool] | None = None,
) -> str:
    # `from .pkg import sym` records the importer's name against the re-export
    # module (pkg.sym), not the real definition (pkg.mod.sym), so an unregistered
    # qn may be a re-export. Follow the module's import map one hop at a time
    # until a registered symbol is reached, guarding against cycles.
    # `python_stars` gives `from mod import *` Python's own binding rules,
    # which Python callers ask for by passing it.
    if qn in function_registry and (prefer_import is None or not prefer_import(qn)):
        return qn
    return _ImportMapWalk(
        import_mapping, function_registry, python_stars, prefer_import
    ).follow(qn)[0]


def _star_binds(
    source: str, name: str, python_star_exports: Mapping[str, frozenset[str]]
) -> bool | None:
    """Whether `from source import *` binds `name`: True when `source`'s
    `__all__` lists it, False when it leaves it out, and None when `source`
    has no `__all__`, where a public name MAY be bound (if the module defines
    or imports it) and a private one is not."""
    if (exported := python_star_exports.get(source)) is not None:
        return name in exported
    return None if not name.startswith(cs.PY_PRIVATE_PREFIX) else False


def _latest_first(
    imports: Mapping[str, str], order: Sequence[str] | None
) -> Iterator[tuple[str, str]]:
    """`imports`' entries, the last bound first. The map keeps a re-bound key
    where it was first bound, so `order` gives the binding order when that
    differs."""
    for key in reversed(order or tuple(imports)):
        if (target := imports.get(key)) is not None:
            yield key, target


class _ImportMapWalk:
    """One `follow_reexports` lookup.

    A module two star paths reach is walked on each: the first path can end
    ambiguous where the second does not, so marking the module visited for
    the whole lookup lost the export the second path provides. Only a qn on
    the current path stops a walk, which still ends every cycle; a qn settled
    without meeting one is remembered, so a module shared by many paths is
    still walked once.
    """

    __slots__ = (
        "_imports",
        "_registry",
        "_python_stars",
        "_prefer_import",
        "_path",
        "_settled",
    )

    def __init__(
        self,
        import_mapping: Mapping[str, Mapping[str, str]],
        function_registry: FunctionRegistryTrieProtocol,
        python_stars: PythonStarRules | None = None,
        prefer_import: Callable[[str], bool] | None = None,
    ) -> None:
        self._imports = import_mapping
        self._registry = function_registry
        self._python_stars = python_stars
        self._prefer_import = prefer_import
        self._path: set[str] = set()
        self._settled: dict[str, str] = {}

    def follow(self, qn: str) -> tuple[str, bool]:
        # Where `qn` leads, and whether a cycle cut the walk short. A cut walk
        # depends on the path that reached it, so it is never settled.
        current = qn
        entered: list[str] = []
        cut = False
        while current and cs.SEPARATOR_DOT in current:
            if current in self._settled:
                current = self._settled[current]
                break
            if current in self._registry and (
                self._prefer_import is None or not self._prefer_import(current)
            ):
                break
            if current in self._path:
                cut = True
                break
            self._path.add(current)
            entered.append(current)
            following, star_cut = self._step(current)
            cut = cut or star_cut
            if not following or following == current:
                break
            current = following
        self._path.difference_update(entered)
        if not cut:
            self._settled.update(dict.fromkeys(entered, current))
        return current, cut

    def _step(self, current: str) -> tuple[str | None, bool]:
        module_qn, _, name = current.rpartition(cs.SEPARATOR_DOT)
        if self._python_stars is not None:
            return self._python_latest_binding(module_qn, name, self._python_stars)
        if following := self._imports.get(module_qn, {}).get(name):
            return following, False
        return self._star_target(module_qn, name)

    def _star_target(self, module_qn: str, name: str) -> tuple[str | None, bool]:
        # A star re-export (`export * from './router'`, `from .mod import *`)
        # binds no name of its own, so a barrel's member is whichever star
        # source exports it, possibly through further stars. Only a source
        # that reaches a registered definition its module exports counts: a
        # private one is never re-exported, so it neither stands in for the
        # name nor makes an exported one ambiguous. Two exported ones are
        # ambiguous (TypeScript exports neither), so nothing is guessed; one
        # reached along two paths is one binding, not two.
        reached: set[str] = set()
        cut = False
        for key, source in self._imports.get(module_qn, {}).items():
            if not key.startswith(cs.GLOB_ALL):
                continue
            target, branch_cut = self.follow(f"{source}{cs.SEPARATOR_DOT}{name}")
            cut = cut or branch_cut
            if target in self._registry and not self._registry.is_module_private(
                target
            ):
                reached.add(target)
        return (reached.pop() if len(reached) == 1 else None), cut

    def _python_latest_binding(
        self, module_qn: str, name: str, python_stars: PythonStarRules
    ) -> tuple[str | None, bool]:
        # `from ._client import *` is one wildcard entry, not a name per
        # export, so `pkg.Client` matched nothing and httpx's
        # `client = httpx.Client()` stayed untyped (issue #2928). Python keeps
        # a name's LAST binding, named or star, so the module's bindings are
        # read latest first (bot review on PR #2989): a named import is
        # followed on, a star that binds the name is where it leads.
        cut = False
        for key, target in _latest_first(
            self._imports.get(module_qn, {}), python_stars.binding_order.get(module_qn)
        ):
            if key == name:
                return target, cut
            if not key.startswith(cs.GLOB_ALL):
                continue
            binds = _star_binds(target, name, python_stars.exports)
            if binds is False:
                continue
            source_name = f"{target}{cs.SEPARATOR_DOT}{name}"
            found, branch_cut = self.follow(source_name)
            cut = cut or branch_cut
            # A name the source's `__all__` lists, or one the source binds
            # (the walk left it), is this star's even when it leads outside
            # the project.
            if (
                binds
                or found in self._registry
                or (found != source_name and not branch_cut)
            ):
                return found, cut
        return None, cut


_MODULE_PRIVATE_LANGUAGES = cs.JS_TS_LANGUAGES | {cs.SupportedLanguage.LEAN}


def mark_js_ts_module_private(
    function_registry: FunctionRegistryTrieProtocol,
    qualified_name: str,
    is_exported: bool,
    language: cs.SupportedLanguage | None,
) -> None:
    # `export * from` passes on only what a module exports, so the star lookup
    # in follow_reexports must tell a private declaration from an exported
    # one; the flag the node already carries is recorded where it can ask.
    # A Lean `private` declaration is likewise its own file's alone, which
    # a name written in another file must not resolve to (issue #3838).
    if language in _MODULE_PRIVATE_LANGUAGES and not is_exported:
        function_registry.mark_module_private(qualified_name)


def mark_rust_visibility(
    function_registry: FunctionRegistryTrieProtocol,
    qualified_name: str,
    visibility: PropertyValue | ResultValue,
) -> None:
    # A Rust glob imports only what is visible where it is written. The
    # node's `rust_visibility` is the declared restriction; the resolver
    # reads it before calling a glob-imported function's binding certain.
    if isinstance(visibility, str):
        function_registry.mark_rust_visibility(qualified_name, visibility)


def function_span_key(module_qn: str, node: Node) -> FunctionSpanKey:
    # tree-sitter points are 0-based; recorded lines are 1-based.
    return (module_qn, node.start_point[0] + 1, node.start_point[1])


_CPP_SPAN_LANGUAGES = frozenset({cs.SupportedLanguage.C, cs.SupportedLanguage.CPP})


def record_cpp_definition_span(
    spans: dict[str, list[CppDefinitionSpan]],
    language: cs.SupportedLanguage | None,
    file_path: Path | None,
    repo_path: Path,
    node: ASTNode,
    label: str,
    qualified_name: str,
) -> None:
    # Record the full line span of a tree-sitter-ingested C/C++ definition,
    # keyed by relative path: the hybrid C++ frontend attributes each macro use
    # to the tightest enclosing span after Pass 2, since macro cursors are
    # TU-level and libclang qns use the wrong scheme where macros hide namespaces.
    if language not in _CPP_SPAN_LANGUAGES or file_path is None:
        return
    rel = cached_relative_path(file_path, repo_path).as_posix()
    spans.setdefault(rel, []).append(
        CppDefinitionSpan(
            node.start_point[0] + 1,
            node.end_point[0] + 1,
            label,
            qualified_name,
            node.start_point[1],
            node.end_point[1],
        )
    )


_QUERY_CACHE: dict[tuple[Language, str], Query] = {}
_QUERY_LAST: tuple[tuple[Language, str], Query] | None = None


def get_cached_query(language_obj: Language, query_text: str) -> Query:
    # Key by the Language itself, never id(): Language hashes by grammar pointer,
    # so wrappers dedupe, and the dict pins the key so a GC'd wrapper's address
    # can't be reused to serve a wrong-grammar Query.
    global _QUERY_LAST
    key = (language_obj, query_text)
    if _QUERY_LAST is not None and _QUERY_LAST[0] == key:
        return _QUERY_LAST[1]
    if key not in _QUERY_CACHE:
        _QUERY_CACHE[key] = compile_query(language_obj, query_text)
    result = _QUERY_CACHE[key]
    _QUERY_LAST = (key, result)
    return result


class FunctionCapturesResult(NamedTuple):
    lang_config: LanguageSpec
    captures: dict[str, list[ASTNode]]


def conflicting_declaration_spans(
    name: str,
    declarations: Sequence[tuple[int, int, str | None]],
    assignments: Sequence[tuple[int, int, str | None]] = (),
) -> list[SpanBinding]:
    """Span bindings for the declarations of one local name, each `(start,
    end, type)` over the part of the body where the name reads it, when they
    give the name two types or more (issue #3332).

    The flat per-function map holds one of those types for the whole body,
    so it is wrong wherever another declaration is in scope; each
    declaration's span then carries its own type, untyped where it has
    none. Where they agree, or only one has a type, the flat map's type
    stands: an untyped inner `x, err := f()` under a typed `var err error`
    is far likelier the same type than a reason to drop it.

    `assignments` are `(site, function end, type)` for each `name =
    value`: the variable it assigns (the narrowest declaration holding the
    site) holds that type from the site to the end of its scope. So `Shape s
    = new Circle(); s = new Square(); s.area()` calls Square's, as the flat
    map has it, and of two assignments the later one's span is the
    narrower, so it wins. An assignment with no type it can read changes
    nothing, as in the flat map. One written in a nested function holds no
    further than that function's end: `later(() => { s = new B(); s.m();
    })` calls B's inside the callback, which may run later or never, and
    says nothing about the `s` the line after it reads.
    """
    spans = list(declarations)
    for site, function_end, type_name in assignments:
        owners = [
            (start, end) for start, end, _type in declarations if start <= site < end
        ]
        if owners and type_name:
            _start, end = min(owners, key=lambda span: span[1] - span[0])
            spans.append((site, min(end, function_end), type_name))
    if len({type_name for _start, _end, type_name in spans if type_name}) < 2:
        return []
    return [
        (start, end, name, type_name or cs.UNTYPED_SPAN_BINDING)
        for start, end, type_name in spans
    ]


def sorted_captures(cursor: QueryCursor, node: ASTNode) -> dict[str, list[ASTNode]]:
    # tree-sitter v0.25 captures() returns nodes in non-deterministic order;
    # sort by (start_byte, end_byte) for reproducibility. start_byte alone leaves
    # nested same-start captures (the outer `Greeter().greet()` chain and its
    # inner `Greeter()` call) in raw order, flipping between runs.
    raw = query_captures(cursor, node)
    result: dict[str, list[ASTNode]] = {}
    for name, nodes in raw.items():
        if len(nodes) <= 1:
            result[name] = nodes
        else:
            is_sorted = True
            prev_key = _span_key(nodes[0])
            for i in range(1, len(nodes)):
                cur_key = _span_key(nodes[i])
                if cur_key < prev_key:
                    is_sorted = False
                    break
                prev_key = cur_key
            result[name] = nodes if is_sorted else sorted(nodes, key=_span_key)
    return result


def _span_key(n: ASTNode) -> tuple[int, int]:
    return (n.start_byte, n.end_byte)


def get_function_captures(
    root_node: ASTNode,
    language: cs.SupportedLanguage,
    queries: Mapping[cs.SupportedLanguage, LanguageQueries],
) -> FunctionCapturesResult | None:
    lang_queries = queries[language]
    lang_config = lang_queries[cs.QUERY_CONFIG]

    if not (query := lang_queries[cs.QUERY_FUNCTIONS]):
        return None

    cursor = QueryCursor(query)
    captures = sorted_captures(cursor, root_node)
    return FunctionCapturesResult(lang_config, captures)


def extract_modifiers_and_decorators(
    node: ASTNode, lang_queries: LanguageQueries
) -> tuple[list[str], list[str]]:
    if lang_queries[cs.QUERY_CONFIG].language == cs.SupportedLanguage.LEAN:
        # Lean's modifiers are tokens before the declaration, and its
        # attributes sit in a wrapper around it: read from the tree, not
        # from a highlights query (the grammar's crate packages none).
        return lean_utils.lean_modifiers_and_decorators(node)
    query = lang_queries.get(cs.QUERY_HIGHLIGHTS)
    if not query:
        return [], []

    cursor = get_query_cursor(query)

    body_node = node.child_by_field_name(cs.FIELD_BODY)
    header_end_byte = body_node.start_byte if body_node else node.end_byte

    query_nodes = _annotated_nodes(node)
    target_node = query_nodes[-1]

    modifiers: list[str] = []
    decorators: list[str] = []

    for q_node in query_nodes:
        end_byte = header_end_byte if q_node == target_node else q_node.end_byte
        cursor.set_byte_range(q_node.start_byte, end_byte)
        _collect_modifier_captures(
            sorted_captures(cursor, q_node), modifiers, decorators
        )

    return modifiers, decorators


def _annotated_nodes(node: ASTNode) -> list[ASTNode]:
    """The nodes a definition's modifiers and decorators are written on, in
    source order: its leading annotation siblings, then the definition's own
    node or the wrapper that owns them."""
    target_node = node
    if node.parent and node.parent.type in (
        cs.TS_PY_DECORATED_DEFINITION,
        cs.TS_EXPORT_STATEMENT,
        # Dart wraps a class member's function_signature in a
        # method_signature that owns the `static` token.
        cs.TS_DART_METHOD_SIGNATURE,
    ):
        target_node = node.parent

    nodes = [target_node]
    curr_sibling = target_node.prev_named_sibling
    while curr_sibling and _is_leading_annotation(target_node, curr_sibling):
        nodes.insert(0, curr_sibling)
        curr_sibling = curr_sibling.prev_named_sibling
    return nodes


def decorated_start_props(
    node: ASTNode, language: cs.SupportedLanguage | None = None
) -> PropertyDict:
    """`decorated_start_line` when decorators or attributes sit above `node`
    but outside its own span, else nothing (issue #2428).

    Read from the same nodes the `decorators` list is, so the decorated
    source of a definition starts at the first of them; a wrapper that starts
    on the definition's own line (`export class`) widens nothing. The node's
    `start_line` stays where it is: everything line-based keys on it.
    """
    if language == cs.SupportedLanguage.LEAN:
        first_row = lean_utils.lean_decorated_start_row(node)
    else:
        first_row = _annotated_nodes(node)[0].start_point[0]
    if first_row >= node.start_point[0]:
        return {}
    return {cs.KEY_DECORATED_START_LINE: first_row + 1}


def _is_leading_annotation(target_node: ASTNode, sibling: ASTNode) -> bool:
    # Rust attributes, TS method decorators and Dart metadata precede the
    # definition as siblings rather than children.
    if sibling.type == cs.TS_RS_ATTRIBUTE_ITEM:
        return True
    if target_node.type == cs.TS_METHOD_DEFINITION:
        return sibling.type == cs.TS_DECORATOR
    return (
        target_node.type in (cs.TS_DART_METHOD_SIGNATURE, cs.TS_DART_FUNCTION_SIGNATURE)
        and sibling.type == cs.TS_DART_ANNOTATION
    )


def _collect_modifier_captures(
    captures: dict[str, list[ASTNode]],
    modifiers: list[str],
    decorators: list[str],
) -> None:
    for name, nodes in captures.items():
        if name.startswith(cs.CAPTURE_KEYWORD_MODIFIER) or name == cs.CAPTURE_KEYWORD:
            _append_unique_texts(nodes, modifiers, cs.EXCLUDED_KEYWORDS)
        elif name.startswith(cs.CAPTURE_ATTRIBUTE) or name.startswith(
            cs.CAPTURE_FUNCTION_DECORATOR
        ):
            _append_unique_texts(nodes, decorators, frozenset())


def _append_unique_texts(
    nodes: list[ASTNode], out: list[str], excluded: Collection[str]
) -> None:
    for n in nodes:
        text = safe_decode_text(n)
        if text and text not in out and text not in excluded:
            out.append(text)


@lru_cache(maxsize=50000)
def _cached_decode_bytes(text_bytes: bytes) -> str:
    # Replacement decode, not strict. `safe_decode_text` feeds decorators,
    # modifiers and import paths, and a strict decode here raised
    # UnicodeDecodeError and abandoned the whole file -- one bad byte in a
    # Python decorator dropped every definition in it (issue #1797).
    return decode_node_text(text_bytes)


def has_internal_linkage(props: Mapping[str, object]) -> bool:
    """A C/C++ function declared `static` at file scope (issue #3154).

    Only its own translation unit can call it. Read from the node's
    `modifiers`, so ingest and an incremental rehydration agree.
    """
    modifiers = props.get(cs.KEY_MODIFIERS)
    return isinstance(modifiers, list) and cs.CPP_KEYWORD_STATIC in modifiers


# The member-name fields a call's callee carries: JS/TS `property`, Python
# `attribute`, Rust/Go/C++/Scala `field`.
_MEMBER_NAME_FIELDS = (cs.FIELD_PROPERTY, cs.TS_PY_FIELD_ATTRIBUTE, cs.FIELD_FIELD)


def member_call_name(node: Node) -> Node | None:
    """The method name a member call invokes, or None for any other call."""
    # Java `method_invocation` / PHP `member_call_expression`: the call
    # itself holds the receiver and the name.
    if node.child_by_field_name(cs.FIELD_OBJECT) is not None and (
        name := node.child_by_field_name(cs.FIELD_NAME)
    ):
        return name
    func = node.child_by_field_name(cs.FIELD_FUNCTION)
    if func is not None and func.type == cs.TS_GENERIC_FUNCTION:
        # Rust turbofish `x.parse::<u64>()`.
        func = func.child_by_field_name(cs.FIELD_FUNCTION)
    if func is None:
        return None
    if func.type == cs.TS_CSHARP_MEMBER_ACCESS_EXPRESSION:
        return func.child_by_field_name(cs.FIELD_NAME)
    if func.type == cs.TS_CSHARP_CONDITIONAL_ACCESS_EXPRESSION:
        binding = next(
            (
                c
                for c in func.children
                if c.type == cs.TS_CSHARP_MEMBER_BINDING_EXPRESSION
            ),
            None,
        )
        return binding.child_by_field_name(cs.FIELD_NAME) if binding else None
    for field in _MEMBER_NAME_FIELDS:
        if (member := func.child_by_field_name(field)) is not None:
            return member
    return None


def call_site_start(node: Node) -> tuple[int, int]:
    """Where a call's edge site starts: a member call's name, else the node.

    Shared by indexing and by the edit operations that find a call again
    from its recorded (line, col) (issue #3166).
    """
    name = member_call_name(node)
    if name is not None and name.start_byte > node.start_byte:
        return name.start_point
    return node.start_point


def node_site_properties(node: Node) -> PropertyDict:
    """Edge-site span of a tree-sitter node (issue #1522).

    1-based lines, 0-based columns, end exclusive, matching the node
    `start_line`/`start_col` convention so a site can be sliced straight
    out of the bytes the grammar parsed. tree-sitter counts a column in
    UTF-8 bytes, not characters (issue #3162).
    """
    return {
        cs.KEY_LINE: node.start_point[0] + 1,
        cs.KEY_COL: node.start_point[1],
        cs.KEY_END_LINE: node.end_point[0] + 1,
        cs.KEY_END_COL: node.end_point[1],
    }


def safe_decode_text(node: ASTNode | TreeSitterNodeProtocol | None) -> str | None:
    """A node's text as `str`, or `None` when there is no text to decode.

    "safe" covers BOTH failure modes, and both guarantees are real:

    * a null node, or a node whose `text` is null, yields `None` rather than
      raising `AttributeError`;
    * undecodable bytes are replaced, never raised. The decode routes through
      `language_spec.decode_node_text` (`errors="replace"`), so a single bad
      byte cannot raise `UnicodeDecodeError` here.

    The second half is worth stating rather than leaving to be re-derived.
    Until #1797 the decode underneath was strict, so "safe" named only the
    None handling -- and the name read as "this is the decode that handles
    bad input", which is exactly the assumption that stops people looking.
    It cost real time on #1797: a bad byte in a Python decorator dropped
    every definition in the file through this function, in the repo's primary
    language, because the per-file handler in `graph_updater` catches
    `UnicodeDecodeError` and abandons the file. With ~550 call sites, a name
    asserting a guarantee needs to be checkable against the implementation
    (issue #1811).

    Returns the value as-is via `str()` when `node.text` is not `bytes`.
    """
    if node is None or (text_bytes := node.text) is None:
        return None
    if isinstance(text_bytes, bytes):
        return _cached_decode_bytes(text_bytes)
    return str(text_bytes)


def get_query_cursor(query: Query) -> QueryCursor:
    return QueryCursor(query)


def safe_decode_with_fallback(node: ASTNode | None, fallback: str = "") -> str:
    return result if (result := safe_decode_text(node)) is not None else fallback


def contains_node(parent: ASTNode, target: ASTNode) -> bool:
    return parent == target or any(
        contains_node(child, target) for child in parent.children
    )


def unparenthesized(node: Node | None) -> Node | None:
    """The expression under any parentheses: `(fn)()` still calls `fn`.

    Without the unwrap a stored computed lookup invoked as `(fn)()` was not
    recognised as a call, and `(registry[name])()` was not recognised as a
    computed dispatch, so an unrelated invoked literal in the same body could
    be recorded as the dynamic-trace site (#1543 review).
    """
    while node is not None and node.type == cs.TS_PARENTHESIZED_EXPRESSION:
        node = next(iter(node.named_children), None)
    return node


def _decorator_tail_names(decorators: list[str]) -> set[str]:
    return {
        decorator.lstrip("@#[]() ")
        .split("(")[0]
        .split(cs.SEPARATOR_DOT)[-1]
        .rstrip(")] ")
        for decorator in decorators
    }


def _is_property_decorator(decorators: list[str]) -> bool:
    return bool(_decorator_tail_names(decorators) & cs.PROPERTY_DECORATORS)


def _is_static_decorator(decorators: list[str]) -> bool:
    return bool(_decorator_tail_names(decorators) & cs.STATIC_DECORATORS)


def _is_abstract_decorator(decorators: list[str]) -> bool:
    return bool(_decorator_tail_names(decorators) & cs.ABSTRACT_DECORATORS)


def _is_bodiless_ts_member(
    method_node: ASTNode, language: cs.SupportedLanguage
) -> bool:
    # An interface or `abstract` TS member never runs itself, like a Python
    # @abstractmethod stub (issue #2524). Gated on language because Dart spells
    # its ordinary, bodied members `method_signature` too.
    return (
        language in cs.JS_TS_LANGUAGES
        and method_node.type in cs.TS_BODILESS_METHOD_TYPES
    )


def _is_abstract_member(
    decorators: list[str], method_node: ASTNode, language: cs.SupportedLanguage
) -> bool:
    return _is_abstract_decorator(decorators) or _is_bodiless_ts_member(
        method_node, language
    )


def is_stored_abstract_member(
    decorators: list[str],
    modifiers: list[str],
    language: cs.SupportedLanguage | None,
) -> bool:
    """`_is_abstract_member` read back from a stored definition's properties.

    An incremental run rehydrates unchanged members without their trees: a TS
    `abstract` member is told by its modifier. An interface member is told by
    its owner's label, which the call resolver reads itself.
    """
    return _is_abstract_decorator(decorators) or (
        language in cs.JS_TS_LANGUAGES and cs.TS_ABSTRACT_MODIFIER in modifiers
    )


_PY_KEYWORD_ONLY_BOUNDARIES = frozenset(
    {cs.TS_PY_KEYWORD_SEPARATOR, cs.TS_PY_LIST_SPLAT_PATTERN}
)


def _python_parameter_name(param_node: Node) -> str | None:
    if param_node.type == cs.TS_PY_IDENTIFIER:
        return safe_decode_text(param_node)
    if param_node.type in cs.PY_NAMED_PARAMETER_TYPES:
        name_node = param_node.child_by_field_name(cs.FIELD_NAME)
        if name_node is not None and name_node.type == cs.TS_PY_IDENTIFIER:
            return safe_decode_text(name_node)
        return None
    if param_node.type == cs.TS_PY_TYPED_PARAMETER:
        for child in param_node.children:
            if child.type == cs.TS_PY_IDENTIFIER:
                return safe_decode_text(child)
    return None


_GO_CLOSURE_SCOPES = frozenset({cs.TS_GO_FUNC_LITERAL})


class _CallableScanConfig(NamedTuple):
    # Node types the invoked-parameter scan needs per language: the call node
    # naming the callee via its `function` field, the identifier for a bare
    # callee, the closure scopes that capture an enclosing parameter, and the
    # class-like scopes that are skipped and never descended.
    call_type: str
    identifier_type: str
    closure_types: frozenset[str]
    opaque_types: frozenset[str]


_PY_SCAN = _CallableScanConfig(
    cs.TS_PY_CALL,
    cs.TS_PY_IDENTIFIER,
    cs.PY_CALLABLE_CLOSURE_TYPES,
    cs.PY_CALLABLE_OPAQUE_TYPES,
)
_GO_SCAN = _CallableScanConfig(
    cs.TS_GO_CALL_EXPRESSION,
    cs.TS_IDENTIFIER,
    _GO_CLOSURE_SCOPES,
    frozenset(),
)
_JS_SCAN = _CallableScanConfig(
    cs.TS_CALL_EXPRESSION,
    cs.TS_IDENTIFIER,
    cs.JS_TS_CALLABLE_CLOSURE_TYPES,
    cs.JS_TS_CALLABLE_OPAQUE_TYPES,
)
_CPP_CLOSURE_SCOPES = frozenset({cs.TS_CPP_LAMBDA_EXPRESSION})
_CPP_SCAN = _CallableScanConfig(
    cs.TS_CPP_CALL_EXPRESSION,
    cs.CppNodeType.IDENTIFIER,
    _CPP_CLOSURE_SCOPES,
    frozenset(),
)
_CPP_PARAMETER_DECLARATIONS = frozenset(
    {
        cs.CppNodeType.PARAMETER_DECLARATION,
        cs.CppNodeType.OPTIONAL_PARAMETER_DECLARATION,
    }
)

# Rust parameter patterns that wrap the bound identifier (`&c`, `&mut a`, `ref b`,
# `mut b`); unwrap past them (and any mutable_specifier) to the name.
_RUST_REF_PATTERNS = frozenset(
    {
        cs.TS_RS_REFERENCE_PATTERN,
        cs.TS_RS_REF_PATTERN,
        cs.TS_RS_MUT_PATTERN,
    }
)


def _invoked_parameter_names(
    body_node: Node,
    candidates: set[str],
    scan: _CallableScanConfig,
    scope_bound_names: Callable[[Node], set[str]],
) -> set[str]:
    # Every language differs only in its scan config and its scope-binding
    # rule; the scan itself is shared.
    invoked: set[str] = set()
    _scan_invoked_parameters(
        body_node, set(candidates), invoked, scan, scope_bound_names
    )
    return invoked


def _cpp_scope_bound_names(scope_node: Node) -> set[str]:
    # A C++ lambda's own parameters shadow a same-named captured parameter of the
    # enclosing function, so subtract them before scanning the lambda body.
    # Otherwise the lambda invoking its own `cb` looks like an invocation of the
    # outer `cb`. The parameters hang off the lambda's `declarator`, an
    # abstract_function_declarator whose `parameters` list mirrors a function's.
    declarator = scope_node.child_by_field_name(cs.FIELD_DECLARATOR)
    return set(_cpp_declarator_param_names(declarator))


def cpp_declarator_name(declarator: Node | None) -> str | None:
    # Unwrap pointer/reference/parenthesized/function declarators down to the
    # bound identifier (`int (*cb)()` -> cb, `T& x` -> x, `Fn cb` -> cb).
    current = declarator
    while current is not None:
        if current.type in (
            cs.CppNodeType.IDENTIFIER,
            cs.CppNodeType.FIELD_IDENTIFIER,
        ):
            return safe_decode_text(current)
        if (inner := current.child_by_field_name(cs.FIELD_DECLARATOR)) is not None:
            current = inner
            continue
        current = next(
            (
                child
                for child in current.children
                if child.is_named and cs.CPP_DECLARATOR_SUFFIX in child.type
            ),
            None,
        )
    return None


def cpp_parameter_names(func_node: Node) -> list[str]:
    # Ordered parameter names from the function declarator's parameter_list,
    # unwrapping each parameter's declarator to its bound identifier.
    declarator = func_node.child_by_field_name(cs.FIELD_DECLARATOR)
    func_declarator = _find_descendant(declarator, cs.CppNodeType.FUNCTION_DECLARATOR)
    return _cpp_declarator_param_names(func_declarator)


def _cpp_declarator_param_names(declarator: Node | None) -> list[str]:
    # Bound parameter names from a (function|abstract_function) declarator's
    # `parameters` list, unwrapping each parameter's declarator to its identifier.
    if declarator is None:
        return []
    params = declarator.child_by_field_name(cs.KEY_PARAMETERS)
    if params is None:
        return []
    names: list[str] = []
    for declaration in params.named_children:
        if declaration.type not in _CPP_PARAMETER_DECLARATIONS:
            continue
        param_declarator = declaration.child_by_field_name(cs.FIELD_DECLARATOR)
        if (name := cpp_declarator_name(param_declarator)) is not None:
            names.append(name)
    return names


def _find_descendant(node: Node | None, node_type: str) -> Node | None:
    if node is None:
        return None
    stack: list[Node] = [node]
    while stack:
        current = stack.pop()
        if current.type == node_type:
            return current
        stack.extend(current.children)
    return None


def _js_ts_scope_bound_names(scope_node: Node) -> set[str]:
    # A nested arrow/function's own parameters shadow a same-named captured
    # parameter of the enclosing function.
    return set(js_ts_parameter_names(scope_node))


def js_ts_parameter_names(func_node: Node) -> list[str]:
    # Ordered parameter names. TypeScript wraps each in required_parameter /
    # optional_parameter (name under the `pattern` field); JavaScript uses a bare
    # identifier. A single-parameter arrow without parens keeps its parameter on
    # the `parameter` field. Destructuring patterns bind no callable name, skipped.
    names: list[str] = []
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is not None:
        for child in params.named_children:
            if name := _js_ts_parameter_name(child):
                names.append(name)
        return names
    single = func_node.child_by_field_name(cs.TS_FIELD_PARAMETER)
    if single is not None and single.type == cs.TS_IDENTIFIER:
        if name := safe_decode_text(single):
            names.append(name)
    return names


def _js_ts_parameter_name(param: Node) -> str | None:
    # A bare identifier, or the identifier `pattern` of a TS typed parameter.
    if param.type == cs.TS_IDENTIFIER:
        return safe_decode_text(param)
    if param.type in cs.JS_TS_TYPED_PARAMETER_TYPES:
        pattern = param.child_by_field_name(cs.TS_FIELD_PATTERN)
        if pattern is not None and pattern.type == cs.TS_IDENTIFIER:
            return safe_decode_text(pattern)
    return None


def _all_invoked(
    candidates: set[str], invoked: set[str], sites: dict[str, list[Node]] | None
) -> bool:
    return sites is None and candidates <= invoked


def _scan_invoked_child(
    child: Node,
    candidates: set[str],
    invoked: set[str],
    config: _CallableScanConfig,
    bound_names: Callable[[Node], set[str]],
    sites: dict[str, list[Node]] | None,
    stack: list[Node],
) -> bool:
    # Inspect one non-leaf named child; return True when every candidate has
    # been found and callers need no call sites.
    child_type = child.type
    if child_type == config.call_type:
        _record_invocation(child, candidates, invoked, config, sites)
        if _all_invoked(candidates, invoked, sites):
            return True
    if child_type in config.closure_types:
        inner = candidates - bound_names(child)
        if inner and not _all_invoked(inner, invoked, sites):
            _scan_invoked_parameters(child, inner, invoked, config, bound_names, sites)
            if _all_invoked(candidates, invoked, sites):
                return True
    elif child_type not in config.opaque_types:
        stack.append(child)
    return False


def _scan_invoked_parameters(
    scope_node: Node,
    candidates: set[str],
    invoked: set[str],
    config: _CallableScanConfig,
    bound_names: Callable[[Node], set[str]],
    sites: dict[str, list[Node]] | None = None,
) -> None:
    # Mark a candidate parameter invoked when it is called by bare name in this
    # lexical scope. Descend into nested closures that CAPTURE a candidate (do not
    # rebind it) so `outer(cb) { inner() { cb() } }` still attributes cb to outer,
    # the closure form decorator/formatter factories use. A nested scope's own
    # bound names are removed first so a shadowing local cannot masquerade as the
    # captured outer parameter. Class-like scopes are skipped entirely. `sites`,
    # when given, also collects every invoking call node per parameter.
    if not candidates or _all_invoked(candidates, invoked, sites):
        return
    stack: list[Node] = [scope_node]
    while stack:
        node = stack.pop()
        for child in node.named_children:
            if child.named_child_count == 0:
                continue
            if _scan_invoked_child(
                child, candidates, invoked, config, bound_names, sites, stack
            ):
                return


def _record_invocation(
    node: Node,
    candidates: set[str],
    invoked: set[str],
    config: _CallableScanConfig,
    sites: dict[str, list[Node]] | None,
) -> None:
    # When `node` calls a candidate by bare name (`cb()`), mark that candidate
    # invoked and, if `sites` collects them, keep `node` as one of its sites.
    name = _bare_call_name(node, config)
    if name is None or name not in candidates:
        return
    invoked.add(name)
    if sites is not None:
        sites.setdefault(name, []).append(node)


def _bare_call_name(node: Node, config: _CallableScanConfig) -> str | None:
    # The callee name of a call by bare identifier (`cb()`), else None.
    if node.type != config.call_type:
        return None
    fn = node.child_by_field_name(cs.FIELD_FUNCTION)
    if fn is None or fn.type != config.identifier_type:
        return None
    return safe_decode_text(fn)


def _go_scope_bound_names(scope_node: Node) -> set[str]:
    # A nested func_literal's own parameters shadow a same-named captured
    # parameter of the enclosing function.
    return set(go_parameter_names(scope_node))


def _python_scope_bound_names(scope_node: Node) -> set[str]:
    # Names a nested function/lambda binds itself, which shadow a same-named
    # captured parameter of an enclosing function: its parameters plus local
    # assignment targets and nested def/class names in its body.
    bound: set[str] = set()
    params = scope_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is not None:
        for child in params.named_children:
            if (name := _python_parameter_name(child)) is not None:
                bound.add(name)
    body = scope_node.child_by_field_name(cs.FIELD_BODY)
    if body is not None:
        _python_collect_bound_targets(body, bound)
    return bound


def _python_collect_bound_targets(node: Node, out: set[str]) -> None:
    stack: list[Node] = [node]
    while stack:
        current = stack.pop()
        for child in current.children:
            if child.type in cs.PY_SCOPE_BOUNDARY_TYPES:
                # A nested def/class NAME binds here, but its body has its own
                # scope; record the name and do not descend.
                if name := _python_scope_boundary_name(child):
                    out.add(name)
                continue
            _python_collect_direct_bindings(child, out)
            stack.append(child)


def _python_scope_boundary_name(child: Node) -> str | None:
    # A decorated_definition has no `name` field of its own, since the name is
    # on the inner function/class definition it wraps.
    named = child
    if child.type == cs.TS_PY_DECORATED_DEFINITION:
        named = next(
            (c for c in child.children if c.type in cs.PY_DECORATED_DEFINITION_TYPES),
            child,
        )
    name_node = named.child_by_field_name(cs.FIELD_NAME)
    return safe_decode_text(name_node) if name_node is not None else None


def _python_collect_direct_bindings(child: Node, out: set[str]) -> None:
    child_type = child.type
    if child_type in cs.PY_CAPTURE_SHADOW_BINDERS:
        # Both bind whatever their `left` names.
        left = child.child_by_field_name(cs.TS_FIELD_LEFT)
        if left is not None:
            _python_collect_target_identifiers(left, out)
    elif child_type == cs.TS_PY_AS_PATTERN_TARGET:
        # `with ... as x` and `except ... as x` bind x here.
        _python_collect_target_identifiers(child, out)
    elif child_type in cs.PY_IMPORT_TYPES:
        _python_collect_import_bound_names(child, out)
    elif child_type == cs.TS_PY_GLOBAL_STATEMENT:
        # `global x` rebinds x to module scope: it is not a capture of the
        # enclosing function, so exclude it like a local binding.
        for c in child.named_children:
            if c.type == cs.TS_PY_IDENTIFIER and (name := safe_decode_text(c)):
                out.add(name)
    elif child_type == cs.TS_PY_CASE_PATTERN:
        # A `match` case binds only its CAPTURE names, not value patterns.
        _python_collect_case_pattern_bindings(child, out)


def _python_collect_target_identifiers(node: Node, out: set[str]) -> None:
    if node.type == cs.TS_PY_IDENTIFIER:
        if name := safe_decode_text(node):
            out.add(name)
        return
    for child in node.children:
        _python_collect_target_identifiers(child, out)


def _python_collect_case_pattern_bindings(node: Node, out: set[str]) -> None:
    # A `match` case binds its CAPTURE patterns and nothing else. A bare name
    # (`case token:`, `case [token]:`) parses as a single-identifier dotted_name and
    # binds; a multi-part dotted_name (`case sentinel.token:`) is a VALUE pattern
    # that compares and binds nothing -- collecting its identifiers would wrongly
    # exclude a captured name used in a value position. `as` aliases are collected
    # by the general as_pattern_target branch. Only single-identifier dotted_names
    # (and their `_` wildcard, which decodes to nothing) are captured here.
    stack: list[Node] = [node]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_PY_DOTTED_NAME:
            idents = [
                c for c in current.named_children if c.type == cs.TS_PY_IDENTIFIER
            ]
            if len(idents) == 1 and (name := safe_decode_text(idents[0])):
                out.add(name)
            continue
        stack.extend(current.children)


def python_import_bound_names(node: Node) -> set[str]:
    # The names one `import` / `from ... import` statement binds.
    out: set[str] = set()
    _python_collect_import_bound_names(node, out)
    return out


def _python_collect_import_bound_names(node: Node, out: set[str]) -> None:
    # `import a.b` binds `a`; `import a.b as c` binds `c`; `from m import x` binds
    # `x`; `from m import x as y` binds `y`. The imported items live under the
    # `name` field; the from-module (`module_name` field) is the source, not a
    # local binding, so it is skipped by keying off `name` only.
    for item in node.children_by_field_name(cs.FIELD_NAME):
        if name := _python_import_item_bound_name(item):
            out.add(name)


def _python_import_item_bound_name(item: Node) -> str | None:
    if item.type == cs.TS_ALIASED_IMPORT:
        alias = item.child_by_field_name(cs.FIELD_ALIAS)
        return safe_decode_text(alias) if alias is not None else None
    if item.type == cs.TS_PY_DOTTED_NAME:
        first = next(
            (c for c in item.named_children if c.type == cs.TS_PY_IDENTIFIER),
            None,
        )
        return safe_decode_text(first) if first is not None else None
    return None


def _python_collect_identifier_reads(node: Node, out: set[str]) -> None:
    stack: list[Node] = [node]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_PY_IDENTIFIER:
            if name := safe_decode_text(current):
                out.add(name)
            continue
        stack.extend(current.children)


def python_free_variable_names(func_node: Node) -> set[str]:
    # Names READ in a nested function's body that it does not bind itself (its
    # parameters, local assignment targets, and nested def/class names). Descends
    # into inner nested scopes so a variable used only in a doubly-nested body is
    # still free for this function -- needed so a capture composes transitively.
    # Conservative: over-approximates (globals, builtins, and attribute names are
    # swept in), but a capture only composes when a bare-name read reaches a sink
    # AND that name is tainted at the definition site, so the extras record
    # summaries that never compose -- sound and inert (issue #1197).
    body = func_node.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return set()
    reads: set[str] = set()
    _python_collect_identifier_reads(body, reads)
    return reads - _python_scope_bound_names(func_node)


def python_parameter_names(func_node: Node) -> list[str]:
    # Ordered parameter names with a leading self/cls dropped, so positions line
    # up with how call-site arguments map to parameters for bound methods.
    params_node = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params_node is None:
        return []
    names: list[str] = []
    for child in params_node.named_children:
        if (name := _python_parameter_name(child)) is not None:
            names.append(name)
    if names and names[0] in (cs.PY_KEYWORD_SELF, cs.PY_KEYWORD_CLS):
        names = names[1:]
    return names


def python_positional_parameter_names(func_node: Node) -> list[str]:
    # Declared POSITIONAL parameters, in order, with the receiver kept.
    #
    # Distinct from `python_parameter_names` in both respects, and both
    # differences are load-bearing for arity diagnosis (issue #227):
    # `*`/`*args` end the positional run because CPython counts nothing after
    # them in "takes N positional arguments", and the receiver stays because
    # CPython counts the bound `self` in that same N. `/` marks the preceding
    # parameters positional-ONLY and does not end the run.
    params_node = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params_node is None:
        return []
    names: list[str] = []
    for child in params_node.named_children:
        if child.type in _PY_KEYWORD_ONLY_BOUNDARIES:
            break
        if child.type == cs.TS_PY_DICTIONARY_SPLAT_PATTERN:
            continue
        if child.type == cs.TS_PY_POSITIONAL_SEPARATOR:
            continue
        if (name := _python_parameter_name(child)) is not None:
            names.append(name)
    return names


class _CallableScanInputs(NamedTuple):
    names: list[str]
    body: Node
    scan: _CallableScanConfig
    scope_bound: Callable[[Node], set[str]]


def _callable_scan_inputs(
    func_node: Node, language: cs.SupportedLanguage | None
) -> _CallableScanInputs | None:
    # The ordered parameters, the body and the language's scan rules; None
    # for a language without callable-parameter flow or a function with no
    # body or no parameters.
    if language == cs.SupportedLanguage.PYTHON:
        names = python_parameter_names(func_node)
        scan, scope_bound = _PY_SCAN, _python_scope_bound_names
    elif language == cs.SupportedLanguage.GO:
        names = go_parameter_names(func_node)
        scan, scope_bound = _GO_SCAN, _go_scope_bound_names
    elif language in cs.JS_TS_LANGUAGES:
        names = js_ts_parameter_names(func_node)
        scan, scope_bound = _JS_SCAN, _js_ts_scope_bound_names
    elif language == cs.SupportedLanguage.CPP:
        names = cpp_parameter_names(func_node)
        scan, scope_bound = _CPP_SCAN, _cpp_scope_bound_names
    else:
        return None
    body_node = func_node.child_by_field_name(cs.FIELD_BODY)
    if body_node is None or not names:
        return None
    return _CallableScanInputs(names, body_node, scan, scope_bound)


def callable_parameter_indices(
    func_node: Node, language: cs.SupportedLanguage | None
) -> dict[str, int]:
    # Maps each parameter invoked as a call inside the function body to its
    # positional index in the call-site argument list (self/cls dropped so the
    # index lines up with how bound methods are invoked). The Rust tree bridge
    # scans Python and JS/TS bodies; the twin below scans every language and
    # stays the reference.
    if language is not None and (bridge := native_trees.callable_bridge()):
        try:
            found = bridge.callable_parameter_indices(func_node, language)
        except native_trees.NotBorrowed:
            found = None
        if found is not None:
            return dict(found)
    return python_callable_parameter_indices(func_node, language)


def python_callable_parameter_indices(
    func_node: Node, language: cs.SupportedLanguage | None
) -> dict[str, int]:
    if (inputs := _callable_scan_inputs(func_node, language)) is None:
        return {}
    names = inputs.names
    invoked = _invoked_parameter_names(
        inputs.body, set(names), inputs.scan, inputs.scope_bound
    )
    if not invoked:
        return {}
    return {name: index for index, name in enumerate(names) if name in invoked}


def callable_parameter_invocations(
    func_node: Node, language: cs.SupportedLanguage | None
) -> dict[str, list[Node]]:
    # The call nodes behind callable_parameter_indices, in source order: where
    # the function itself invokes each parameter. A callback it receives runs
    # there, in this function's file, which is where the CALLS edge to that
    # callback is located (issue #2459).
    if (inputs := _callable_scan_inputs(func_node, language)) is None:
        return {}
    sites: dict[str, list[Node]] = {}
    _scan_invoked_parameters(
        inputs.body,
        set(inputs.names),
        set(),
        inputs.scan,
        inputs.scope_bound,
        sites,
    )
    for nodes in sites.values():
        nodes.sort(key=lambda node: node.start_byte)
    return sites


def go_parameter_names(func_node: Node) -> list[str]:
    # Ordered parameter names from the `parameters` list (the receiver of a
    # method is a separate field, so indices line up with call-site arguments).
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return []
    names: list[str] = []
    for declaration in params.named_children:
        if declaration.type != cs.TS_GO_PARAMETER_DECLARATION:
            continue
        for child in declaration.children:
            if child.type == cs.TS_IDENTIFIER and (name := safe_decode_text(child)):
                names.append(name)
    return names


# Position-aligned parameter slots for forward parameter-taint (issue #1169).
# Unlike the *_parameter_names helpers above -- which compact the list, dropping
# unnamed/destructured slots and so shifting every later index -- these return
# ONE entry per formal positional slot, with None for a slot that binds no simple
# name (unnamed C++/Go parameter, JS/TS destructuring pattern). The second tuple
# element is the index of a variadic/rest slot, if any, so a caller can map every
# argument at or after it to that parameter. Keeping indices aligned is what
# prevents arg:<index> from binding to the wrong parameter (false source-to-sink
# edges), the failure the compacting helpers would cause here.
def go_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return [], None
    names: list[str | None] = []
    variadic_index: int | None = None
    for declaration in params.named_children:
        if declaration.type == cs.TS_GO_PARAMETER_DECLARATION:
            names.extend(_go_declaration_slots(declaration))
        elif declaration.type == cs.TS_GO_VARIADIC_PARAMETER_DECLARATION:
            if variadic_index is None:
                variadic_index = len(names)
            names.append(_go_variadic_slot_name(declaration))
    return names, variadic_index


def _go_declaration_slots(declaration: Node) -> list[str | None]:
    # Go groups names sharing a type (`a, b int`) into one declaration
    # with several identifiers; each identifier is its own slot. A
    # type-only declaration (`func f(int)`) has no identifier child and
    # is a single unnamed slot.
    idents = [
        safe_decode_text(child)
        for child in declaration.children
        if child.type == cs.TS_IDENTIFIER
    ]
    if idents:
        return idents
    return [None]


def _go_variadic_slot_name(declaration: Node) -> str | None:
    ident = next(
        (c for c in declaration.children if c.type == cs.TS_IDENTIFIER),
        None,
    )
    return safe_decode_text(ident) if ident is not None else None


def _js_ts_parameter_slot(child: Node) -> tuple[str | None, bool] | None:
    # A single formal parameter -> (name_or_None, is_variadic), or None when the
    # node occupies NO runtime positional slot (a TypeScript `this` parameter).
    # A TS typed parameter (required_parameter / optional_parameter) wraps the
    # real pattern -- an identifier, a `this`, a rest_pattern, or a destructuring
    # pattern -- so it is unwrapped recursively; that is what makes a typed rest
    # (`...args: string[]`) mark variadic and a typed `this` drop its slot.
    node_type = child.type
    if node_type == cs.TS_THIS_PARAMETER:
        return None
    if node_type == cs.TS_IDENTIFIER:
        return safe_decode_text(child), False
    if node_type in cs.JS_TS_TYPED_PARAMETER_TYPES:
        pattern = child.child_by_field_name(cs.TS_FIELD_PATTERN)
        if pattern is None:
            return None, False
        return _js_ts_parameter_slot(pattern)
    if node_type == cs.TS_ASSIGNMENT_PATTERN:
        return _js_ts_assignment_slot_name(child), False
    if node_type == cs.TS_REST_PATTERN:
        return _js_ts_rest_slot_name(child), True
    return None, False


def _js_ts_assignment_slot_name(child: Node) -> str | None:
    left = child.child_by_field_name(cs.TS_FIELD_LEFT)
    if left is not None and left.type == cs.TS_IDENTIFIER:
        return safe_decode_text(left)
    return None


def _js_ts_rest_slot_name(child: Node) -> str | None:
    ident = next((c for c in child.named_children if c.type == cs.TS_IDENTIFIER), None)
    return safe_decode_text(ident) if ident is not None else None


def js_ts_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    names: list[str | None] = []
    variadic_index: int | None = None
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is not None:
        for child in params.named_children:
            slot = _js_ts_parameter_slot(child)
            if slot is None:
                # A TypeScript `this` parameter is not a runtime argument, so it
                # takes no slot and must not shift the parameters after it.
                continue
            name, is_variadic = slot
            if is_variadic and variadic_index is None:
                variadic_index = len(names)
            names.append(name)
        return names, variadic_index
    single = func_node.child_by_field_name(cs.TS_FIELD_PARAMETER)
    if single is not None and single.type == cs.TS_IDENTIFIER:
        names.append(safe_decode_text(single))
    return names, variadic_index


def cpp_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    declarator = func_node.child_by_field_name(cs.FIELD_DECLARATOR)
    func_declarator = _find_descendant(declarator, cs.CppNodeType.FUNCTION_DECLARATOR)
    if func_declarator is None:
        return [], None
    params = func_declarator.child_by_field_name(cs.KEY_PARAMETERS)
    if params is None:
        return [], None
    names: list[str | None] = []
    for declaration in params.named_children:
        if declaration.type not in _CPP_PARAMETER_DECLARATIONS:
            continue
        param_declarator = declaration.child_by_field_name(cs.FIELD_DECLARATOR)
        names.append(cpp_declarator_name(param_declarator))
    return names, None


def java_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    # Java `formal_parameters` -> `formal_parameter` (name field) plus a trailing
    # `spread_parameter` for varargs (`String... xs`), whose name lives in a nested
    # variable_declarator rather than a `name` field. A `receiver_parameter`
    # (`A this`) occupies no runtime slot and is dropped by handling only the two
    # real shapes.
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return [], None
    names: list[str | None] = []
    variadic_index: int | None = None
    for param in params.named_children:
        if param.type == cs.TS_FORMAL_PARAMETER:
            name = param.child_by_field_name(cs.FIELD_NAME)
            names.append(safe_decode_text(name) if name is not None else None)
        elif param.type == cs.TS_SPREAD_PARAMETER:
            if variadic_index is None:
                variadic_index = len(names)
            names.append(_java_spread_parameter_name(param))
    return names, variadic_index


def _java_spread_parameter_name(param: Node) -> str | None:
    declarator = next(
        (c for c in param.named_children if c.type == cs.TS_VARIABLE_DECLARATOR),
        None,
    )
    name = (
        declarator.child_by_field_name(cs.FIELD_NAME)
        if declarator is not None
        else None
    )
    return safe_decode_text(name) if name is not None else None


def csharp_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    # C# `parameter_list` -> `parameter` (its `name` field survives this/ref/out
    # modifiers). A `params T[] tail` is NOT wrapped in a `parameter`: the hidden
    # _parameter_array rule inlines it as a bare `array_type` followed by a bare
    # `identifier` sibling (grammar quirk, mirrored in csharp/utils). A bare
    # array_type therefore opens the single trailing variadic slot and the next
    # identifier carries its name; a normal `int[] arr` stays a `parameter`.
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return [], None
    names: list[str | None] = []
    variadic_index: int | None = None
    pending_variadic = False
    for param in params.named_children:
        if param.type == cs.TS_CSHARP_PARAMETER:
            name = param.child_by_field_name(cs.FIELD_NAME)
            names.append(safe_decode_text(name) if name is not None else None)
            pending_variadic = False
        elif param.type == cs.TS_CSHARP_ARRAY_TYPE:
            if variadic_index is None:
                variadic_index = len(names)
            names.append(None)
            pending_variadic = True
        elif param.type == cs.TS_IDENTIFIER and pending_variadic:
            names[-1] = safe_decode_text(param)
            pending_variadic = False
    return names, variadic_index


def _rust_parameter_name(pattern: Node | None) -> str | None:
    # A Rust parameter's `pattern` is usually an identifier but may be wrapped in a
    # reference/ref/mut pattern (`&c`, `&mut a`, `ref b`); unwrap past any
    # mutable_specifier to the bound identifier. A destructuring pattern
    # (tuple/struct/slice) or `_` binds no single positional name -> None slot.
    if pattern is None:
        return None
    if pattern.type == cs.TS_IDENTIFIER:
        return safe_decode_text(pattern)
    if pattern.type in _RUST_REF_PATTERNS:
        inner = next(
            (c for c in pattern.named_children if c.type != cs.TS_RS_MUTABLE_SPECIFIER),
            None,
        )
        return _rust_parameter_name(inner)
    return None


def lua_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    # Lua `parameters` holds bare `identifier` children plus a trailing `...`
    # spelled `vararg_expression`, which takes the variadic slot and binds no
    # name. A `function obj:method(a)` receiver is implicit (never a parameter
    # node), and a `:` call passes it implicitly too, so the explicit arguments
    # still line up with these slots and nothing has to be dropped.
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return [], None
    names: list[str | None] = []
    variadic_index: int | None = None
    for param in params.named_children:
        if param.type == cs.TS_LUA_VARARG_EXPRESSION:
            if variadic_index is None:
                variadic_index = len(names)
            names.append(None)
            continue
        if param.type == cs.TS_LUA_IDENTIFIER:
            names.append(safe_decode_text(param))
    return names, variadic_index


def scala_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    # Scala `parameters` -> `parameter` (name field). A repeated parameter
    # (`xs: String*`) carries a `repeated_parameter_type` as its TYPE, which is
    # the only marker distinguishing it from a normal one. Curried definitions
    # (`def f(a: Int)(b: Int)`) have SEVERAL sibling `parameters` lists; the
    # field yields the first, and only that one maps to arg:<index> at a call
    # site, so the later lists are deliberately left alone.
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return [], None
    names: list[str | None] = []
    variadic_index: int | None = None
    for param in params.named_children:
        if param.type != cs.TS_SCALA_PARAMETER:
            continue
        type_node = param.child_by_field_name(cs.FIELD_TYPE)
        if (
            type_node is not None
            and type_node.type == cs.TS_SCALA_REPEATED_PARAMETER_TYPE
            and variadic_index is None
        ):
            variadic_index = len(names)
        name = param.child_by_field_name(cs.FIELD_NAME)
        names.append(safe_decode_text(name) if name is not None else None)
    return names, variadic_index


def rust_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    # Rust `parameters` -> `parameter` (pattern field). A `self_parameter` is the
    # receiver, occupies no positional slot, and is dropped (like a TS `this`).
    # Normal Rust fns have no varargs, so variadic_index stays None (extern `...`
    # is out of scope).
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return [], None
    names: list[str | None] = []
    for param in params.named_children:
        if param.type == cs.TS_RS_SELF_PARAMETER:
            continue
        if param.type == cs.TS_RS_PARAMETER:
            names.append(
                _rust_parameter_name(param.child_by_field_name(cs.TS_FIELD_PATTERN))
            )
    return names, None


def c_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    # C shares C++'s declarator grammar, so the C++ helpers apply unchanged: descend
    # declarator -> function_declarator -> parameters, unwrapping each
    # parameter_declaration's declarator to its identifier (None for an abstract
    # prototype declarator). Unlike C++, a trailing `...` is a well-formed
    # `variadic_parameter`, recorded as the variadic slot (printf-style sinks).
    declarator = func_node.child_by_field_name(cs.FIELD_DECLARATOR)
    func_declarator = _find_descendant(declarator, cs.CppNodeType.FUNCTION_DECLARATOR)
    if func_declarator is None:
        return [], None
    params = func_declarator.child_by_field_name(cs.KEY_PARAMETERS)
    if params is None:
        return [], None
    names: list[str | None] = []
    variadic_index: int | None = None
    for declaration in params.named_children:
        if declaration.type == cs.CppNodeType.VARIADIC_PARAMETER:
            if variadic_index is None:
                variadic_index = len(names)
            names.append(None)
            continue
        if declaration.type not in _CPP_PARAMETER_DECLARATIONS:
            continue
        param_declarator = declaration.child_by_field_name(cs.FIELD_DECLARATOR)
        names.append(cpp_declarator_name(param_declarator))
    return names, variadic_index


def php_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    # PHP formal parameters: each `simple_parameter` binds a `name` field whose
    # `variable_name` text carries the `$` prefix (`$m`), matching how the callee
    # body references the parameter -- so a seeded parameter pseudo-origin and its
    # in-body uses key identically. Variadic (`...$args`) and constructor
    # property-promotion parameters are a follow-up (issue #1174).
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return [], None
    names: list[str | None] = []
    for param in params.named_children:
        if param.type != cs.TS_PHP_SIMPLE_PARAMETER:
            names.append(None)
            continue
        name_node = param.child_by_field_name(cs.TS_FIELD_NAME)
        names.append(
            name_node.text.decode(cs.ENCODING_UTF8)
            if name_node is not None and name_node.text is not None
            else None
        )
    return names, None


def dart_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    # Dart parameters live in a `formal_parameter_list` child of the signature (not
    # a field); each `formal_parameter` binds a `name` identifier. Optional-positional
    # `[a, b]` and named `{a, b}` params wrap their formal_parameters in an
    # `optional_formal_parameters` node, which is flattened. Dart requires those to
    # come LAST, so appending them keeps every positional index correct while still
    # seeding named params for `kw:<name>` composition. No variadic slot (#1173).
    params = next(
        (
            c
            for c in func_node.named_children
            if c.type == cs.TS_DART_FORMAL_PARAMETER_LIST
        ),
        None,
    )
    if params is None:
        return [], None
    names: list[str | None] = []
    for param in params.named_children:
        if param.type == cs.TS_DART_FORMAL_PARAMETER:
            names.append(_dart_parameter_name(param))
        elif param.type == cs.TS_DART_OPTIONAL_FORMAL_PARAMETERS:
            names.extend(
                _dart_parameter_name(inner)
                for inner in param.named_children
                if inner.type == cs.TS_DART_FORMAL_PARAMETER
            )
    return names, None


def _dart_parameter_name(param: Node) -> str | None:
    name_node = param.child_by_field_name(cs.TS_FIELD_NAME)
    return (
        name_node.text.decode(cs.ENCODING_UTF8)
        if name_node is not None and name_node.text is not None
        else None
    )


def _js_ts_field_member_name(
    node: ASTNode, language: cs.SupportedLanguage | None
) -> str | None:
    # The binding name of a JS/TS class-field arrow / fn-expr whose enclosing
    # field definition holds it as its `value` (`helper = () => ...`), so the
    # member is modelled as class_qn.helper. None for other languages/shapes.
    if language not in cs.JS_TS_LANGUAGES:
        return None
    if node.type not in (cs.TS_ARROW_FUNCTION, cs.TS_FUNCTION_EXPRESSION):
        return None
    parent = node.parent
    # `==` not `is`: py-tree-sitter returns a fresh Node wrapper on each access,
    # so identity comparison always fails; Node equality compares the node id.
    if parent is None or parent.child_by_field_name(cs.FIELD_VALUE) != node:
        return None
    name_node = parent.child_by_field_name(cs.FIELD_NAME)
    if name_node is None or name_node.type not in (
        cs.TS_IDENTIFIER,
        cs.TS_PROPERTY_IDENTIFIER,
    ):
        return None
    return safe_decode_text(name_node)


def _method_end_line(node: ASTNode, language: cs.SupportedLanguage | None) -> int:
    if language == cs.SupportedLanguage.DART:
        from .dart import dart_definition_end_point

        return dart_definition_end_point(node)[0] + 1
    return node.end_point[0] + 1


def _resolve_method_name(
    method_node: ASTNode, language: cs.SupportedLanguage, skip_cpp_artifact_check: bool
) -> str | None:
    if language == cs.SupportedLanguage.CPP:
        from .cpp import utils as cpp_utils

        # Inside an intact class body a macro invocation parsed as a type-less
        # member (`FMT_CATCH(...) {}`) can never be a ctor of another class, so
        # the shape check alone is decisive here. skip_cpp_artifact_check: the
        # orphan-ctor flush already ran the class-registry tiebreak (a zero-param
        # orphan ctor SHARES the artifact shape and must not be re-dropped here).
        if not skip_cpp_artifact_check and cpp_utils.is_macro_invocation_artifact(
            method_node
        ):
            return None
        return cpp_utils.extract_function_name(method_node) or None
    if language == cs.SupportedLanguage.CSHARP:
        # Operators expose no `name` field (they would be dropped) and a
        # destructor's `name` field collides with the constructor; synthesize
        # the leaf so both register with the same name the FQN walk uses.
        from .csharp import utils as csharp_utils

        return csharp_utils.synthesize_method_name(method_node) or None
    if language == cs.SupportedLanguage.DART:
        # Constructors/factories expose no `name` field; take the last bare
        # identifier (`factory C.empty` -> `empty`) so they are not dropped.
        from .dart import dart_get_name

        return dart_get_name(method_node) or None
    if (method_name_node := method_node.child_by_field_name(cs.FIELD_NAME)) is None:
        # A JS/TS class-field arrow / fn-expr (`helper = () => ...`) has no name
        # field on the function node; take the binding name from the enclosing
        # field definition so it is modelled as a member instead of dropped.
        return _js_ts_field_member_name(method_node, language) or None
    if (text := method_name_node.text) is None:
        return None
    return text.decode(cs.ENCODING_UTF8)


def _method_start_point(
    method_node: ASTNode, language: cs.SupportedLanguage
) -> tuple[int, int]:
    if language == cs.SupportedLanguage.CSHARP:
        # Skip a leading `#if [Attr] #endif` directive so the start line is the
        # conditional attribute, not the `#if` line (matches Roslyn's span).
        from .csharp import utils as csharp_utils

        return csharp_utils.definition_start_point(method_node)
    return method_node.start_point[0] + 1, method_node.start_point[1]


def _method_is_property(
    method_node: ASTNode, language: cs.SupportedLanguage, decorators: list[str]
) -> bool:
    # Persist @property status on the node so an incremental rebuild can restore
    # the registry's property-name set for unchanged files (it re-marks from this
    # flag rather than re-parsing decorators); property-dispatch call resolution
    # depends on it, so without persistence those edges drop (issue #532 parity).
    # A C# property_declaration IS a property by grammar (no decorator to
    # inspect); marking it lets the C# member-read pass find it, exactly as
    # Python's @property marking feeds its attribute-access pass. A Dart
    # getter_signature is the same shape (issue #869): its accesses are
    # attribute reads the Dart getter-read pass resolves through this flag.
    # A JS/TS getter is a `method_definition` carrying the `get` keyword; its
    # reads are member accesses (`obj.thing`), so mark it like the other
    # languages' properties to feed the JS/TS getter-read pass. The keyword is a
    # direct child but not always the first (`static get x()` leads with
    # `static`); a method named `get` carries a property_identifier, not a `get`
    # keyword node, so scanning direct children stays exact.
    is_js_ts_getter = (
        language in cs.JS_TS_LANGUAGES
        and method_node.type == cs.TS_METHOD_DEFINITION
        and any(
            child.type == cs.TS_GET_ACCESSOR_KEYWORD for child in method_node.children
        )
    )
    return (
        _is_property_decorator(decorators)
        or is_js_ts_getter
        or method_node.type
        in (
            cs.TS_CSHARP_PROPERTY_DECLARATION,
            cs.TS_DART_GETTER_SIGNATURE,
        )
    )


def _named_by_its_bare_name(
    method_node: ASTNode, language: cs.SupportedLanguage
) -> bool:
    # A C# explicit interface implementation (`int IValidator.Validate(Ctx)`)
    # is reachable only through an `IValidator` receiver, never by its bare
    # name, so no name-only fallback may offer it (issue #2619). The registry
    # still finds it under its own `IValidator#Validate(Ctx)` leaf.
    return language != cs.SupportedLanguage.CSHARP or not any(
        child.type == cs.TS_CSHARP_EXPLICIT_INTERFACE_SPECIFIER
        for child in method_node.children
    )


def _method_container_label(
    function_registry: FunctionRegistryTrieProtocol,
    container_qn: str,
    container_type: cs.NodeLabel,
) -> cs.NodeLabel:
    # The DEFINES_METHOD parent is matched by LABEL + qualified_name, so it must
    # carry the container's real node label. Callers pass Class by default, but a
    # trait/interface (Interface) or enum (Enum) container would then never match
    # and drop the containment edge. Prefer the label it was registered with.
    # Where a TS interface shares its name with a value (issue #2520) the
    # registry holds the value's kind, so the label the owner was declared with
    # decides: an interface's members stay on the Interface node.
    type_side = function_registry.type_kind(container_qn)
    if type_side is not None and type_side.value == container_type.value:
        return container_type
    container_label = container_type
    registered = function_registry.get(container_qn)
    if registered is not None and registered != NodeType.METHOD:
        container_label = cs.NodeLabel(registered.value)
    return container_label


def _record_method_overrides(
    method_props: PropertyDict,
    method_qn: str,
    method_name: str,
    container_qn: str,
    decorators: list[str],
    external_override_names: frozenset[str],
    annotated_override_sink: dict[str, list[tuple[str, str]]] | None,
) -> None:
    # Overriding a method of an EXTERNAL stdlib base (click's TextWrapper
    # subclass overriding textwrap's _wrap_chunks): the base's machinery invokes
    # it, so the dead-code surfaces root this property.
    if method_name in external_override_names:
        method_props[cs.KEY_OVERRIDES_EXTERNAL] = True
    # A Dart @override is only an EXTERNAL override if the resolved ancestry
    # says so, which is unknowable until every class is registered: record it
    # for resolve_deferred_inherits to judge.
    if (
        annotated_override_sink is not None
        and cs.DART_OVERRIDE_ANNOTATION in decorators
    ):
        annotated_override_sink.setdefault(container_qn, []).append(
            (method_qn, method_name)
        )


def _ingest_method_endpoints(
    ingestor: IngestorProtocol,
    pending_endpoints: list | None,
    method_qn: str,
    decorators: object,
    module_qn: str | None,
) -> None:
    if pending_endpoints is not None:
        # Deferred so router mount prefixes can resolve after Pass 2 (#877).
        queue_endpoints(
            pending_endpoints,
            cs.NodeLabel.METHOD,
            method_qn,
            decorators,
            module_qn,
        )
    else:
        emit_endpoints(
            ingestor,
            cs.NodeLabel.METHOD,
            method_qn,
            decorators,
        )


class _CppMember(NamedTuple):
    qualified_name: str
    signature: OverloadSignature | None
    declared_in_class: bool


def _register_cpp_member_qn(
    method_node: ASTNode,
    natural_qn: str,
    function_registry: FunctionRegistryTrieProtocol,
    start_line: int,
    start_col: int,
) -> _CppMember:
    # A C++ member is seen twice, in-class and out of it, so the plain
    # `@line` dedup would split one member in two; the signature keeps one
    # node per overload instead (issue #2455). Without a readable parameter
    # list the plain name stands, as it did for every member before.
    # Local import: cpp.overloads imports this module for its decode helper.
    from .cpp.overloads import cpp_overload_signature, declared_in_class_body

    declared = declared_in_class_body(method_node)
    signature = cpp_overload_signature(method_node)
    if signature is None:
        return _CppMember(natural_qn, None, declared)
    qualified_name = function_registry.register_overload_qn(
        natural_qn,
        signature,
        start_line,
        start_col,
        declared_in_class=declared,
    )
    return _CppMember(qualified_name, signature, declared)


def _register_method_qn(
    method_node: ASTNode,
    method_qn: str,
    language: cs.SupportedLanguage,
    function_registry: FunctionRegistryTrieProtocol,
    start_line: int,
    start_col: int,
    file_path: Path | None = None,
) -> tuple[str, _CppMember | None]:
    # The registered qn, and for C++ the member it names (issue #2455).
    if language == cs.SupportedLanguage.CPP:
        cpp_member = _register_cpp_member_qn(
            method_node, method_qn, function_registry, start_line, start_col
        )
        return cpp_member.qualified_name, cpp_member
    # TypeScript keeps a type and a same-named value as two nodes (#2520).
    kind = NodeType.METHOD if language in cs.JS_TS_LANGUAGES else None
    # A Go method's natural qn is its receiver type's, which each build file
    # declaring the method again shares (#3360 review).
    origin = (
        str(file_path)
        if language == cs.SupportedLanguage.GO and file_path is not None
        else None
    )
    registered = function_registry.register_unique_qn(
        method_qn, start_line, start_col, kind=kind, origin=origin
    )
    return registered, None


def _cpp_member_props(cpp_member: _CppMember | None) -> PropertyDict:
    if cpp_member is None or cpp_member.signature is None:
        return {}
    props: PropertyDict = {cs.KEY_SIGNATURE: cpp_member.signature.text}
    # Written only by the class body, never as False: node writes merge,
    # so the definition written after its declaration leaves it standing.
    if cpp_member.declared_in_class:
        props[cs.KEY_DECLARED_IN_CLASS] = True
    return props


def _record_member_aliases(
    method_props: PropertyDict,
    function_registry: FunctionRegistryTrieProtocol,
    container_qn: str,
    method_qn: str,
    member_aliases: tuple[str, ...],
) -> None:
    if not member_aliases:
        return
    # Stored on the node so an incremental run that does not re-parse
    # this file can register the aliases again (issue #2620).
    method_props[cs.KEY_MEMBER_ALIASES] = list(member_aliases)
    for alias in member_aliases:
        function_registry.add_member_alias(
            f"{container_qn}{cs.SEPARATOR_DOT}{alias}", method_qn
        )


def _go_chain_return_props(method_node: ASTNode) -> PropertyDict:
    # A Go method's chained-call return type, stored so an incremental run
    # restores it for a file it does not re-parse (issue #3272); only that
    # name, the first-result map is free functions'.
    # Local import, like type_facts': the Go helpers import this module.
    from .go.utils import extract_return_type_name

    if chain := extract_return_type_name(method_node):
        return {cs.KEY_CHAIN_RETURN_TYPE: chain}
    return {}


def _method_positional_params_props(
    method_node: ASTNode, language: cs.SupportedLanguage
) -> PropertyDict:
    """The method's stored positional parameter list, or nothing to store.

    Python's keeps the receiver deliberately: CPython counts the bound `self`
    in "takes N positional arguments", so a stored list that dropped it would
    under-count by one on every method (issue #227). The languages that
    declare optionality store their parameters marked with it (issue #2517);
    the rest leave the property absent.
    """
    if language == cs.SupportedLanguage.PYTHON:
        return {
            cs.KEY_POSITIONAL_PARAMS: python_positional_parameter_names(method_node)
        }
    # Local import: positional_params imports this module for its decoder.
    from .positional_params import declared_positional_params

    declared = declared_positional_params(method_node, language)
    return {} if declared is None else {cs.KEY_POSITIONAL_PARAMS: declared}


def _language_method_props(
    method_node: ASTNode, language: cs.SupportedLanguage
) -> PropertyDict:
    """The Method properties only one language records."""
    if language == cs.SupportedLanguage.CSHARP:
        # Local import: the C# helpers import this module.
        from .csharp import graph_facts as csharp_graph_facts
        from .csharp import utils as csharp_utils

        return {
            **csharp_utils.extension_method_props(method_node),
            **csharp_graph_facts.method_props(method_node),
        }
    if language == cs.SupportedLanguage.JAVA:
        # Local import: the Java helpers import this module.
        from .java import utils as java_utils

        if java_utils.is_main_declaration(method_node):
            return {cs.KEY_IS_PROGRAM_MAIN: True}
    if language == cs.SupportedLanguage.GO:
        return _go_chain_return_props(method_node)
    return {}


def _mark_registered_method(
    function_registry: FunctionRegistryTrieProtocol,
    method_qn: str,
    method_node: ASTNode,
    language: cs.SupportedLanguage,
    decorators: list[str],
    modifiers: list[str],
    is_property: bool,
) -> None:
    if is_property:
        function_registry.mark_property(method_qn)
    if language in cs.JS_TS_LANGUAGES:
        if cs.TS_SET_ACCESSOR_KEYWORD in modifiers:
            function_registry.mark_setter(method_qn)
        if cs.TS_STATIC in modifiers:
            function_registry.mark_static(method_qn)
    if _is_abstract_member(decorators, method_node, language):
        function_registry.mark_abstract(method_qn)


def ingest_method(
    method_node: ASTNode,
    container_qn: str,
    container_type: cs.NodeLabel,
    ingestor: IngestorProtocol,
    function_registry: FunctionRegistryTrieProtocol,
    simple_name_lookup: SimpleNameLookup,
    get_docstring_func: Callable[[ASTNode, cs.SupportedLanguage], str | None],
    language: cs.SupportedLanguage,
    lang_queries: LanguageQueries | None = None,
    method_qualified_name: str | None = None,
    file_path: Path | None = None,
    repo_path: Path | None = None,
    defer_containment: list[DeferredParentLink] | None = None,
    module_qn: str | None = None,
    external_override_names: frozenset[str] = frozenset(),
    annotated_override_sink: dict[str, list[tuple[str, str]]] | None = None,
    skip_cpp_artifact_check: bool = False,
    pending_endpoints: list | None = None,
    type_fact_sink: list | None = None,
    parameter_type_sink: list | None = None,
    member_aliases: tuple[str, ...] = (),
) -> str | None:
    # Returns the registered method qn (post register_unique_qn, so with any
    # @line dedup suffix) so a caller can wire further edges to the exact node,
    # e.g. an anonymous-class override method's OVERRIDES edge to its base. Returns
    # None only when the method has no resolvable name and nothing was registered.
    method_name = _resolve_method_name(method_node, language, skip_cpp_artifact_check)
    if method_name is None:
        return None
    method_start_line, method_start_col = _method_start_point(method_node, language)

    # Every language's method branch converges here, so this is the one place
    # that sees a method name whatever route produced it (issue #1810). The
    # function and class sites are guarded at their own extraction points.
    warn_if_name_truncated(method_node, method_name, file_path)

    method_qn = method_qualified_name or f"{container_qn}.{method_name}"
    method_qn, cpp_member = _register_method_qn(
        method_node,
        method_qn,
        language,
        function_registry,
        method_start_line,
        method_start_col,
        file_path,
    )

    decorators = []
    modifiers = []
    if lang_queries:
        modifiers, decorators = extract_modifiers_and_decorators(
            method_node, lang_queries
        )

    # Local import breaks the export_detection -> cpp.utils -> utils cycle.
    from . import export_detection

    method_props: PropertyDict = {
        cs.KEY_QUALIFIED_NAME: method_qn,
        cs.KEY_NAME: method_name,
        cs.KEY_MODIFIERS: modifiers,
        cs.KEY_DECORATORS: decorators,
        cs.KEY_START_LINE: method_start_line,
        cs.KEY_START_COL: method_start_col,
        cs.KEY_NAME_START_LINE: _member_name_start_point(method_node)[0],
        cs.KEY_NAME_START_COL: _member_name_start_point(method_node)[1],
        # Dart method signatures end before their sibling function_body;
        # extend the span over the body (no-op for other languages).
        cs.KEY_END_LINE: _method_end_line(method_node, language),
        cs.KEY_DOCSTRING: get_docstring_func(method_node, language),
        cs.KEY_IS_EXPORTED: export_detection.is_exported(
            method_node, method_name, language
        ),
    }
    if file_path is not None and repo_path is not None:
        method_props[cs.KEY_PATH] = cached_relative_path(
            file_path, repo_path
        ).as_posix()
        method_props[cs.KEY_ABSOLUTE_PATH] = cached_resolve_posix(file_path)
    method_props.update(_cpp_member_props(cpp_member))
    method_props.update(_method_positional_params_props(method_node, language))
    # Local import: type_facts imports this module for safe_decode_with_fallback.
    from .type_facts import extract_type_facts, queue_type_facts, type_facts_props

    type_facts = extract_type_facts(method_node, language)
    method_props.update(type_facts_props(type_facts))
    method_props.update(_language_method_props(method_node, language))
    method_path = method_props.get(cs.KEY_PATH)
    queue_type_facts(
        type_fact_sink,
        cs.NodeLabel.METHOD,
        method_qn,
        module_qn,
        type_facts,
        method_path if isinstance(method_path, str) else None,
    )
    method_props.update(fingerprint_props(method_node))
    method_props.update(anchor_hash_props(method_node, decorators))
    method_props.update(decorated_start_props(method_node))

    is_property = _method_is_property(method_node, language, decorators)
    if is_property:
        method_props[cs.KEY_IS_PROPERTY] = True
    _record_member_aliases(
        method_props, function_registry, container_qn, method_qn, member_aliases
    )

    _record_method_overrides(
        method_props,
        method_qn,
        method_name,
        container_qn,
        decorators,
        external_override_names,
        annotated_override_sink,
    )

    logger.debug(logs.METHOD_FOUND.format(name=method_name, qn=method_qn))
    ingestor.ensure_node_batch(cs.NodeLabel.METHOD, method_props)
    # AFTER the Method node is queued: a batch flush writes nodes before
    # relationships, and a HAS_PARAMETER whose owner is still pending would
    # match nothing and be dropped. Local import for the same reason as
    # type_facts above.
    from .parameter_nodes import emit_declared_parameters

    emit_declared_parameters(
        ingestor,
        parameter_type_sink,
        cs.NodeLabel.METHOD,
        method_qn,
        module_qn,
        method_node,
        language,
        method_props,
        has_receiver=not _is_static_decorator(decorators),
    )
    _ingest_method_endpoints(
        ingestor,
        pending_endpoints,
        method_qn,
        method_props.get(cs.KEY_DECORATORS),
        module_qn,
    )
    function_registry[method_qn] = NodeType.METHOD
    _mark_registered_method(
        function_registry,
        method_qn,
        method_node,
        language,
        decorators,
        modifiers,
        is_property,
    )
    function_registry.mark_callable_params(
        method_qn, callable_parameter_indices(method_node, language)
    )
    if _named_by_its_bare_name(method_node, language):
        simple_name_lookup[method_name].add(method_qn)

    # A container that may never register (a Rust impl on a primitive type)
    # defers so the edge is verified once every pass has run, falling back
    # to the module rather than a phantom the database would drop.
    if defer_containment is not None and module_qn is not None:
        defer_containment.append(
            DeferredParentLink(
                parent_label_guess=container_type,
                parent_qn=container_qn,
                child_label=cs.NodeLabel.METHOD,
                child_qn=method_qn,
                module_qn=module_qn,
                rel_type=cs.RelationshipType.DEFINES_METHOD.value,
            )
        )
        return method_qn

    container_label = _method_container_label(
        function_registry, container_qn, container_type
    )

    ingestor.ensure_relationship_batch(
        (container_label, cs.KEY_QUALIFIED_NAME, container_qn),
        cs.RelationshipType.DEFINES_METHOD,
        (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, method_qn),
    )
    return method_qn


def module_function_props(
    function_qn: str,
    function_name: str,
    function_node: ASTNode,
    docstring: str | None,
    file_path: Path | None,
    repo_path: Path | None,
) -> PropertyDict:
    """Standard Function node properties for module-scoped JS/TS functions."""
    # Lazy import: export_detection reaches back into this module through
    # cpp.utils, so a top-level import would be circular.
    from . import export_detection

    props: PropertyDict = {
        cs.KEY_QUALIFIED_NAME: function_qn,
        cs.KEY_NAME: function_name,
        cs.KEY_MODIFIERS: [],
        cs.KEY_DECORATORS: [],
        cs.KEY_START_LINE: function_node.start_point[0] + 1,
        cs.KEY_START_COL: function_node.start_point[1],
        cs.KEY_NAME_START_LINE: _member_name_start_point(function_node)[0],
        cs.KEY_NAME_START_COL: _member_name_start_point(function_node)[1],
        cs.KEY_END_LINE: function_node.end_point[0] + 1,
        cs.KEY_DOCSTRING: docstring,
        # JS/TS only (per this helper's contract), so the JS branch of the
        # language dispatch applies regardless of which of the two it is.
        cs.KEY_IS_EXPORTED: export_detection.is_exported(
            function_node, function_name, cs.SupportedLanguage.JS
        ),
    }
    if file_path is not None and repo_path is not None:
        props[cs.KEY_PATH] = cached_relative_path(file_path, repo_path).as_posix()
        props[cs.KEY_ABSOLUTE_PATH] = cached_resolve_posix(file_path)
    # Local import: positional_params imports this module for its decoder.
    # One reader serves both grammars, whose parameter node types differ.
    from .positional_params import declared_positional_params

    declared = declared_positional_params(function_node, cs.SupportedLanguage.JS)
    if declared is not None:
        props[cs.KEY_POSITIONAL_PARAMS] = declared
    props.update(fingerprint_props(function_node))
    props.update(anchor_hash_props(function_node))
    return props


def ingest_exported_function(
    function_node: ASTNode,
    function_name: str,
    module_qn: str,
    export_type: str,
    ingestor: IngestorProtocol,
    function_registry: FunctionRegistryTrieProtocol,
    simple_name_lookup: SimpleNameLookup,
    get_docstring_func: Callable[[ASTNode, cs.SupportedLanguage], str | None],
    language: cs.SupportedLanguage,
    is_export_inside_function_func: Callable[[ASTNode], bool],
    file_path: Path | None,
    repo_path: Path | None,
) -> str | None:
    # Returns the registered qn (None when skipped) so the caller can claim
    # the function node's span against later registration passes.
    if is_export_inside_function_func(function_node):
        return None

    function_qn = f"{module_qn}.{function_name}"
    # The definition pass already ingests an exported function / const-arrow at
    # its natural qn. Re-registering here would collide and mint a spurious
    # `qn@line` duplicate that call resolution then binds to (mangling the callee
    # qn). If the natural qn already exists, the node is done.
    if function_qn in function_registry:
        return None
    # Same for a nested export (TS namespace / module block): the main pass
    # already ingested it under its nested qn (e.g. lib.geo.helper), so a
    # module-level re-ingest would mint a phantom duplicate plus a spurious
    # Module-DEFINES edge. Walk ancestors rather than matching simple names, since
    # a top-level export may share a name with an unrelated method in the module.
    current = function_node.parent
    while current is not None:
        if current.type in (cs.TS_INTERNAL_MODULE, cs.TS_MODULE):
            return None
        current = current.parent
    # No variant is reachable here while the guard above returns early on any
    # qn already registered; the span is passed so the call stays correct if
    # that guard moves.
    function_qn = function_registry.register_unique_qn(
        function_qn, function_node.start_point[0] + 1, function_node.start_point[1]
    )

    function_props = module_function_props(
        function_qn,
        function_name,
        function_node,
        get_docstring_func(function_node, language),
        file_path,
        repo_path,
    )
    function_props[cs.KEY_IS_EXPORTED] = True

    logger.debug(
        logs.EXPORT_FOUND.format(
            export_type=export_type, name=function_name, qn=function_qn
        )
    )
    ingestor.ensure_node_batch(cs.NodeLabel.FUNCTION, function_props)
    emit_endpoints(
        ingestor,
        cs.NodeLabel.FUNCTION,
        function_qn,
        function_props.get(cs.KEY_DECORATORS),
    )
    function_registry[function_qn] = NodeType.FUNCTION
    simple_name_lookup[function_name].add(function_qn)
    ingestor.ensure_relationship_batch(
        (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn),
        cs.RelationshipType.DEFINES,
        (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, function_qn),
    )
    return function_qn


def is_method_node(func_node: ASTNode, lang_config: LanguageSpec) -> bool:
    if lang_config.language == cs.SupportedLanguage.JULIA:
        return False

    current = func_node.parent
    if not isinstance(current, Node):
        return False

    class_types = lang_config.class_node_types
    func_types = lang_config.function_node_types
    module_types = lang_config.module_node_types
    body_field = cs.FIELD_BODY

    while current is not None:
        current_type = current.type
        if current_type in module_types:
            return False
        if current_type in class_types:
            return True
        if (
            current_type in func_types
            and current.child_by_field_name(body_field) is not None
        ):
            return False
        current = current.parent
    return False


def enclosing_class_node(
    func_node: ASTNode, lang_config: LanguageSpec
) -> ASTNode | None:
    """The nearest class node above func_node, or None if the module comes first.

    Unlike is_method_node this does not stop at an enclosing function, so a
    `def inner()` nested in a method still reports its class. The call
    processor uses it to hand everything scoped inside a class body to the
    class pass instead of walking it a second time (issue #1903).
    """
    current = func_node.parent
    if not isinstance(current, Node):
        return None
    class_types = lang_config.class_node_types
    module_types = lang_config.module_node_types
    while current is not None:
        if current.type in module_types:
            return None
        if current.type in class_types:
            return current
        current = current.parent
    return None


def module_qn_for_entity(
    entity_qn: str, module_paths: Mapping[str, object]
) -> str | None:
    """The indexed module a fully-qualified entity belongs to, or None.

    Entity qns extend their module's qn with class and member segments, so
    the module is the longest strict prefix that names an indexed module
    (issue #1347). Only key membership is read, so the mapping's value type
    does not matter.
    """
    candidate = entity_qn
    while cs.SEPARATOR_DOT in candidate:
        candidate = candidate.rsplit(cs.SEPARATOR_DOT, 1)[0]
        if candidate in module_paths:
            return candidate
    return None


def warn_if_name_truncated(
    node: Node, name: str | None, file_path: Path | None = None
) -> None:
    """Log when a symbol name was truncated by an invalid byte.

    An invalid byte inside an identifier is a token boundary to tree-sitter,
    so the `name` node covers only the bytes on one side of it. The extractor
    then decodes that shortened node without error: `calculate_total` is
    indexed as `calculate_t`, with nothing raised and nothing logged. A wrong
    name is worse than a missing one -- callers in untouched files stop
    resolving to it, so it reads as dead code while a symbol nobody calls
    appears beside it.

    The discriminator is the byte IMMEDIATELY ADJACENT to the name's span:
    the one the grammar split on. Two narrower-sounding shapes are both wrong:

    * The name node's own bytes never contain the bad byte -- tree-sitter
      excludes it -- so they decode cleanly in the corrupt and the clean case
      alike. A check on them detects nothing at all.
    * The enclosing DEFINITION's span does contain it, but also spans the
      whole body, so it fires on a bad byte in any body comment, docstring or
      string literal while the symbol is indexed under its correct name, and
      once per enclosing definition -- one bad byte in a nested class yields a
      warning per level.

    Measured across 105,352 real source files (Rust crates, Go modules, the
    macOS SDK, Homebrew, site-packages): 165 are not valid UTF-8 and NONE
    corrupts a symbol -- every one is latin-1 punctuation in a copyright
    header or an author's name. All 165 are exactly the shape the second
    bullet misfires on, which is why the adjacency test earns its place.
    """
    if not name:
        return
    # The replacement character can only be in a NAME because a decode put it
    # there: #1797's fix decodes with errors="replace", so a bad byte the
    # grammar keeps INSIDE the name expression (Lua's `Greeter.gr\ufffdeet`,
    # where the byte lands in an ERROR node between two identifiers) survives
    # as U+FFFD rather than truncating the token. No legitimate identifier
    # contains it, in any language, so this needs no adjacency test.
    if cs.UNICODE_REPLACEMENT_CHAR in name:
        logger.warning(
            logs.TRUNCATED_SYMBOL_NAME.format(
                path=file_path if file_path is not None else "<unknown>",
                name=name,
            )
        )
        return
    source = _node_source_bytes(node)
    if source is None:
        return
    # Callers pass the DEFINITION node, which is what they have. Narrow to the
    # span the extracted name actually came from: `child_by_field_name` alone
    # is not enough, because grammars nest the identifier differently (C puts
    # it under `function_declarator`, so the definition has no `name` field at
    # all and the search below is what finds it).
    span = _name_span(node, name)
    if span is None:
        return
    start, end = span
    # A WINDOW either side, not a single byte. A legitimate multi-byte
    # character next to the name (`def alpha\u00a9()` under error recovery, where
    # `\u00a9` is the two bytes c2 a9) has neither half decodable ALONE, so a
    # one-byte probe calls valid source corrupt. Four bytes is the longest
    # UTF-8 sequence, so a window that size decodes cleanly whenever the
    # neighbouring text is well-formed.
    before = source[max(0, start - cs.UTF8_MAX_SEQUENCE_BYTES) : start]
    after = source[end : end + cs.UTF8_MAX_SEQUENCE_BYTES]
    for probe, at_end in ((before, False), (after, True)):
        if not probe:
            continue
        if _has_invalid_byte(probe, at_end=at_end):
            logger.warning(
                logs.TRUNCATED_SYMBOL_NAME.format(
                    path=file_path if file_path is not None else "<unknown>",
                    name=name,
                )
            )
            return


# A definition's own name is at most a step or two above it (the JS/TS
# field-definition wrapper is one). Bounded so a deeply nested node cannot walk
# to the root and match an unrelated enclosing definition of the same name.
_NAME_SPAN_ANCESTOR_LIMIT = 3


def _name_span(node: Node, name: str) -> tuple[int, int] | None:
    """Byte span of the identifier `name` was decoded from, or None.

    Prefers the `name` field, then the shallowest descendant whose own text
    equals the extracted name. The search is bounded to identifier-ish leaves
    and stops at the first match, so it stays cheap on large definitions.
    """
    # A synthesized name need not appear in the source at all: C# destructor
    # ingestion builds `~Greeter` while the source leaf is just `Greeter`, and
    # a leading sigil is the general shape of that. Strip non-identifier
    # prefixes so the span lookup matches what the grammar actually holds.
    name = name.lstrip(cs.SYNTHETIC_NAME_PREFIXES)
    if not name:
        return None
    encoded = name.encode(cs.ENCODING_UTF8)
    direct = node.child_by_field_name(cs.FIELD_NAME)
    if direct is not None and direct.text == encoded:
        return direct.start_byte, direct.end_byte

    stack = [node]
    while stack:
        current = stack.pop(0)
        if current is not node and current.text == encoded and not current.children:
            return current.start_byte, current.end_byte
        stack.extend(current.children)

    # Not below the node: a JS/TS class-field arrow or function expression is
    # named by its ENCLOSING field definition (`greet = (n) => n`), and
    # `_js_ts_field_member_name` reads the binding from there, so the
    # identifier sits above the node the caller passed. Walk out a bounded
    # distance rather than threading a node through every extraction branch --
    # a name that belongs to this definition is always within a step or two.
    ancestor = node.parent
    for _ in range(_NAME_SPAN_ANCESTOR_LIMIT):
        if ancestor is None:
            break
        field = ancestor.child_by_field_name(cs.FIELD_NAME)
        if field is not None and field.text == encoded:
            return field.start_byte, field.end_byte
        ancestor = ancestor.parent
    return None


def _has_invalid_byte(window: bytes, *, at_end: bool) -> bool:
    """Whether `window` contains a byte that no valid UTF-8 sequence explains.

    The window is sliced at an arbitrary offset, so it can begin or end
    mid-character even when the source is well-formed: `\u00a9` is the two bytes
    c2 a9, and either half alone fails to decode. Only a genuinely invalid
    byte should count, so the partial sequence at the cut edge is trimmed
    before decoding -- `at_end` says which edge is the cut one (the window
    BEFORE the name is cut at its start, the one AFTER at its end).
    """
    for trim in range(len(window)):
        candidate = window[trim:] if not at_end else window[: len(window) - trim]
        if not candidate:
            return False
        try:
            candidate.decode(cs.ENCODING_UTF8)
        except UnicodeDecodeError:
            continue
        return False
    return True


def _node_source_bytes(node: Node) -> bytes | None:
    """The whole source buffer the node's byte offsets index into.

    `start_byte`/`end_byte` are offsets into the FILE, so the adjacency probe
    needs the file's bytes rather than the node's own slice.
    """
    root = node
    while (parent := getattr(root, "parent", None)) is not None:
        root = parent
    raw = getattr(root, "text", None)
    if not isinstance(raw, bytes):
        return None
    # The root starts at the first token, not at byte 0: leading whitespace is
    # padding outside every node, so the root's text is the file minus it.
    # Restore that width, or every probe reads bytes shifted by the padding.
    return b" " * root.start_byte + raw


def written_simple_name(name: str) -> str:
    """The last segment of a written name, whatever the separator: `geo::Shape`
    and `pkg.Base` both name what a defining file's own simple name does
    (issue #1568). One spelling for every pass that records an unresolved
    reference, so a waiter and its provider agree on the key."""
    return name.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT).rsplit(
        cs.SEPARATOR_DOT, 1
    )[-1]


def method_signature_arity(method_name: str) -> int | None:
    # Number of top-level parameters in a signatured method name
    # (`readField(A,JsonReader,BoundField)` -> 3, `create()` -> 0); None when the
    # name carries no signature (Python/JS methods). Commas inside generics
    # (`Map<K, V>`) are nested, so only depth-0 commas separate parameters.
    open_idx = method_name.find(cs.CHAR_PAREN_OPEN)
    if open_idx < 0:
        return None
    inner = method_name[open_idx + 1 : method_name.rfind(cs.CHAR_PAREN_CLOSE)]
    if not inner.strip():
        return 0
    depth = 0
    count = 1
    for ch in inner:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        elif ch == "," and depth == 0:
            count += 1
    return count
