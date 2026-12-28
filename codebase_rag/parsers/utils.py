from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from functools import lru_cache
from itertools import takewhile
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from loguru import logger
from tree_sitter import Language, Node, Query, QueryCursor

from .. import constants as cs
from .. import logs
from ..constants.controller_routes import NEST_DECORATORS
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
from . import param_slots as ps
from .anchor_hash import anchor_hash_props
from .ast_fingerprint import fingerprint_props
from .endpoints import emit_endpoints, queue_endpoints
from .lean import utils as lean_utils

if TYPE_CHECKING:
    from ..language_spec import LanguageSpec
    from ..services import IngestorProtocol
    from ..types_defs import FunctionRegistryTrieProtocol
    from .python_runtime_exports import (
        DeferredRuntimeBinding,
        PythonRuntimeExports,
        RuntimeBindingValue,
    )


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


_OPAQUE_STAR = f"{cs.GLOB_ALL}?"
_STAR_SHADOWED = "<star-shadowed>"


class PythonStarRules(NamedTuple):
    """What a Python `from mod import *` binds, by Python's rules: each
    module's literal `__all__` (`exports`), where it differs from the import
    map's own order, the order each module's import-map keys were last bound
    in (`binding_order`), and optionally multi-path runtime export states
    (`runtime_exports`)."""

    exports: Mapping[str, frozenset[str]]
    binding_order: Mapping[str, Sequence[str]]
    runtime_exports: Mapping[str, PythonRuntimeExports] | None = None


def follow_reexports(
    qn: str,
    import_mapping: dict[str, dict[str, str]],
    function_registry: FunctionRegistryTrieProtocol,
    python_stars: PythonStarRules | None = None,
) -> str:
    # `from .pkg import sym` records the importer's name against the re-export
    # module (pkg.sym), not the real definition (pkg.mod.sym), so an unregistered
    # qn may be a re-export. Follow the module's import map one hop at a time
    # until a registered symbol is reached, guarding against cycles.
    # `python_stars` gives `from mod import *` Python's own binding rules,
    # which Python callers ask for by passing it.
    if qn in function_registry and (
        python_stars is None or python_stars.runtime_exports is None
    ):
        return qn
    return _ImportMapWalk(import_mapping, function_registry, python_stars).follow(qn)[0]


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
        "_path",
        "_settled",
        "_shadowed",
    )

    def __init__(
        self,
        import_mapping: Mapping[str, Mapping[str, str]],
        function_registry: FunctionRegistryTrieProtocol,
        python_stars: PythonStarRules | None = None,
    ) -> None:
        self._imports = import_mapping
        self._registry = function_registry
        self._python_stars = python_stars
        self._path: set[str] = set()
        self._settled: dict[str, str] = {}
        self._shadowed: set[str] = set()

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
            registered = current in self._registry
            if registered and not self._python_may_rebind(current):
                break
            if current in self._path:
                cut = True
                break
            self._path.add(current)
            entered.append(current)
            following, step_cut = self._step(current)
            cut |= step_cut
            if not following or following == current:
                if registered:
                    self._shadowed.discard(current)
                break
            current = following
        self._leave(entered, current, cut)
        return current, cut

    def _python_may_rebind(self, definition_qn: str) -> bool:
        """Whether the definition's module is one whose last bindings are
        known: a later import may have taken the name from it."""
        stars = self._python_stars
        if stars is None or stars.runtime_exports is None:
            return False
        module_qn = definition_qn.rpartition(cs.SEPARATOR_DOT)[0]
        return stars.runtime_exports.get(module_qn) is not None

    def _leave(self, entered: list[str], current: str, cut: bool) -> None:
        """Take the names one walk entered off the path, settled unless a
        cycle cut it."""
        self._path.difference_update(entered)
        if current in self._shadowed:
            self._shadowed.update(entered)
        if not cut:
            self._settled.update(dict.fromkeys(entered, current))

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
        if (
            python_stars.runtime_exports is not None
            and (runtime := python_stars.runtime_exports.get(module_qn)) is not None
        ):
            return self._python_runtime_binding(module_qn, runtime, name, python_stars)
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
                return (target or None), cut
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

    def _python_runtime_binding(
        self,
        module_qn: str,
        runtime: PythonRuntimeExports,
        name: str,
        python_stars: PythonStarRules,
    ) -> tuple[str | None, bool]:
        if len(runtime.paths) == 1:
            return self._python_single_path_binding(
                module_qn, runtime.paths[0], name, python_stars
            )
        steps, cut, saw_shadow, saw_missing = self._collect_runtime_path_steps(
            runtime.paths, name, python_stars
        )
        if saw_shadow:
            self._shadowed.add(f"{module_qn}{cs.SEPARATOR_DOT}{name}")
            return None, cut
        if saw_missing or not steps:
            return None, cut
        if len(steps) == 1:
            return next(iter(steps)), cut
        return self._resolve_diverging_steps(module_qn, name, steps, cut)

    def _python_single_path_binding(
        self,
        module_qn: str,
        path: Mapping[str, RuntimeBindingValue],
        name: str,
        python_stars: PythonStarRules,
    ) -> tuple[str | None, bool]:
        step, cut = self._resolve_runtime_entries(
            tuple(path.items()), name, python_stars
        )
        if step == _STAR_SHADOWED:
            self._shadowed.add(f"{module_qn}{cs.SEPARATOR_DOT}{name}")
            return None, cut
        return (step or None), cut

    def _collect_runtime_path_steps(
        self,
        paths: Sequence[Mapping[str, RuntimeBindingValue]],
        name: str,
        python_stars: PythonStarRules,
    ) -> tuple[set[str], bool, bool, bool]:
        steps: set[str] = set()
        cut = False
        saw_shadow = False
        saw_missing = False
        for path in paths:
            step, path_cut = self._resolve_runtime_entries(
                tuple(path.items()), name, python_stars
            )
            cut = cut or path_cut
            if step == _STAR_SHADOWED:
                saw_shadow = True
                break
            if not step:
                saw_missing = True
                if steps:
                    saw_shadow = True
                    break
                continue
            steps.add(step)
            if saw_missing:
                saw_shadow = True
                break
        return steps, cut, saw_shadow, saw_missing

    def _resolve_diverging_steps(
        self, module_qn: str, name: str, steps: set[str], cut: bool
    ) -> tuple[str | None, bool]:
        resolved: set[str] = set()
        for step in steps:
            target, follow_cut = self.follow(step)
            cut = cut or follow_cut
            resolved.add(target)
            if len(resolved) > 1:
                self._shadowed.add(f"{module_qn}{cs.SEPARATOR_DOT}{name}")
                return None, cut
        return next(iter(resolved)), cut

    def _resolve_runtime_entries(
        self,
        entries: Sequence[tuple[str, RuntimeBindingValue]],
        name: str,
        python_stars: PythonStarRules,
    ) -> tuple[str | None, bool]:
        cut = False
        for key, value in reversed(entries):
            if key == _OPAQUE_STAR:
                return _STAR_SHADOWED, cut
            if key == name:
                if isinstance(value, str):
                    return (value or _STAR_SHADOWED), cut
                return self._resolve_deferred_binding(value, python_stars, cut)
            if not key.startswith(cs.GLOB_ALL) or not isinstance(value, str):
                continue
            star_result, star_cut = self._resolve_runtime_star(
                value, name, python_stars
            )
            cut = cut or star_cut
            if star_result is not None:
                return star_result, cut
        return None, cut

    def _resolve_deferred_binding(
        self,
        binding: DeferredRuntimeBinding,
        python_stars: PythonStarRules,
        cut: bool,
    ) -> tuple[str | None, bool]:
        base, base_cut = self._resolve_runtime_entries(
            binding.snapshot, binding.name, python_stars
        )
        cut = cut or base_cut
        if not base or base == _STAR_SHADOWED:
            return _STAR_SHADOWED, cut
        if binding.attr is None:
            return base, cut
        followed_base, follow_cut = self.follow(base)
        return (
            f"{followed_base}{cs.SEPARATOR_DOT}{binding.attr}",
            cut or follow_cut,
        )

    def _resolve_runtime_star(
        self, target: str, name: str, python_stars: PythonStarRules
    ) -> tuple[str | None, bool]:
        binds = _star_binds(target, name, python_stars.exports)
        if binds is False:
            return None, False
        source_name = f"{target}{cs.SEPARATOR_DOT}{name}"
        found, branch_cut = self.follow(source_name)
        if (
            binds
            or found in self._registry
            or (found != source_name and not branch_cut)
        ):
            return found, branch_cut
        target_runtime = (
            python_stars.runtime_exports.get(target)
            if python_stars.runtime_exports is not None
            else None
        )
        if source_name in self._shadowed or (
            target_runtime is not None and target_runtime.may_bind_name(name)
        ):
            return _STAR_SHADOWED, branch_cut
        return None, branch_cut


_MODULE_PRIVATE_LANGUAGES = cs.JS_TS_LANGUAGES | {
    cs.SupportedLanguage.LEAN,
    cs.SupportedLanguage.LUA,
}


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
    # a name written in another file must not resolve to (issue #3838). And a
    # Lua chunk hands `require` only the value it returns.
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


def local_write_spans(
    declarations: Sequence[tuple[int, int, str | None]],
    write: ASTNode,
    limit: int,
    typed: str | None,
) -> Iterator[tuple[int, int, str | None]]:
    """Where an assignment to a Java or JS/TS local can reach a read.

    Stop a definite write at the end of its branch. Skip the sibling arm
    entirely and mark each subsequent join as uncertain until a later
    unconditional assignment or the end of the owning scope (#3647).
    """
    if typed is None:
        return
    owners = [
        (start, end)
        for start, end, _ in declarations
        if start <= write.start_byte < end
    ]
    if not owners:
        return
    _, end = min(owners, key=lambda span: span[1] - span[0])
    for start, stop, certain in write_reach(write, min(end, limit)):
        yield start, stop, typed if certain else cs.UNTYPED_SPAN_BINDING


_SHORT_CIRCUIT_OPERATORS = frozenset({"&&", "||", "??", "&&=", "||=", "??="})
_ZERO_OR_MORE_LOOP_TYPES = frozenset(
    {
        cs.TS_JS_WHILE_STATEMENT,
        cs.TS_JS_FOR_IN_STATEMENT,
        cs.TS_ENHANCED_FOR_STATEMENT,
    }
)
_SWITCH_BODY_TYPES = frozenset({cs.TS_JS_SWITCH_BODY, cs.TS_JAVA_SWITCH_BLOCK})
_CASE_TERMINATORS = frozenset(
    {
        "break_statement",
        "return_statement",
        "throw_statement",
        "continue_statement",
    }
)
_BLOCK_TYPES = frozenset({"statement_block", "block"})


def _switch_case_falls_through(case_node: ASTNode) -> bool:
    """Whether execution can fall through the end of `case_node` into the next case."""
    if case_node.type == "switch_rule":
        return False
    current = case_node
    while True:
        statements = [
            child
            for child in current.named_children
            if child.type not in ("comment", "line_comment", "block_comment")
        ]
        if not statements:
            return True
        last = statements[-1]
        if last.type in _BLOCK_TYPES:
            current = last
            continue
        return last.type not in _CASE_TERMINATORS


def _is_short_circuit_right(current: ASTNode, parent: ASTNode) -> bool:
    if parent.type not in (
        cs.TS_BINARY_EXPRESSION,
        cs.TS_JS_AUGMENTED_ASSIGNMENT_EXPRESSION,
    ):
        return False
    operator = safe_decode_text(parent.child_by_field_name(cs.FIELD_OPERATOR))
    return (
        operator in _SHORT_CIRCUIT_OPERATORS
        and current == parent.child_by_field_name(cs.FIELD_RIGHT)
    )


def _skipped_write_join(current: ASTNode, parent: ASTNode) -> int | None:
    """Byte offset where a potentially skipped write becomes uncertain, or None."""
    ptype = parent.type
    if ptype in (
        cs.TS_JS_IF_STATEMENT,
        cs.TS_JS_TERNARY_EXPRESSION,
    ) and current != parent.child_by_field_name(cs.TS_FIELD_CONDITION):
        return parent.end_byte
    if ptype in _SWITCH_BODY_TYPES:
        return (
            current.end_byte if _switch_case_falls_through(current) else parent.end_byte
        )
    if _is_short_circuit_right(current, parent):
        return parent.end_byte
    if ptype in _ZERO_OR_MORE_LOOP_TYPES and current == parent.child_by_field_name(
        cs.FIELD_BODY
    ):
        return parent.end_byte
    if ptype == cs.TS_JS_FOR_STATEMENT and current in (
        parent.child_by_field_name(cs.FIELD_BODY),
        parent.child_by_field_name("increment"),
        parent.child_by_field_name("update"),
    ):
        return current.end_byte
    if ptype == cs.TS_JS_TRY_STATEMENT and current.type == cs.TS_JS_CATCH_CLAUSE:
        return current.end_byte
    return None


def write_reach(write: ASTNode, end: int) -> Iterator[tuple[int, int, bool]]:
    """Yield intervals after a write and whether reaching them implies the write ran."""
    start = write.end_byte
    certain = True
    current = write
    while (parent := current.parent) is not None and parent.end_byte <= end:
        if (join := _skipped_write_join(current, parent)) is not None:
            if start < current.end_byte:
                yield start, current.end_byte, certain
            start = join
            certain = False
        current = parent
    if start < end:
        yield start, end, certain


def conflicting_declaration_spans(
    name: str,
    spans: Sequence[tuple[int, int, str | None]],
    *,
    include_uncertain: bool = False,
) -> list[SpanBinding]:
    """Overlay conflicting declarations and writes on the flat type map.

    When just one type is known, keep it. An untyped inner `x, err := f()`
    under a typed `var err error` is likely the same type. An explicit
    uncertain join, in contrast, must hide the flat map's last write.
    """
    types = {typed for _, _, typed in spans if typed is not None}
    if not include_uncertain:
        types.discard(cs.UNTYPED_SPAN_BINDING)
    if len(types) < 2:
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


def go_instantiated_value(node: Node | None) -> Node | None:
    """The name in a possible Go function value F[T] or pkg.F[T]."""
    if node is None:
        return None
    if node.type == cs.TS_GO_INDEX_EXPRESSION:
        base = node.child_by_field_name(cs.TS_GO_FIELD_OPERAND)
        if base and base.type in (cs.TS_GO_IDENTIFIER, cs.TS_GO_SELECTOR_EXPRESSION):
            return base
    if node.type == cs.TS_GO_TYPE_INSTANTIATION_EXPRESSION:
        return node.child_by_field_name(cs.FIELD_TYPE)
    return None


def go_instantiated_callee(call: Node) -> Node | None:
    """The function name shared by the index and conversion parses (#3104).

    Syntax alone cannot distinguish an instantiation from indexing a
    slice or converting a value. Only a resolved function licenses a call.
    """
    if call.type == cs.TS_GO_TYPE_CONVERSION_EXPRESSION:
        typ = call.child_by_field_name(cs.FIELD_TYPE)
        if typ and typ.type == cs.TS_GO_GENERIC_TYPE:
            return typ.child_by_field_name(cs.FIELD_TYPE)
        return None
    return go_instantiated_value(call.child_by_field_name(cs.FIELD_FUNCTION))


def _csharp_member_name(access: Node) -> Node | None:
    if access.type == cs.TS_CSHARP_MEMBER_ACCESS_EXPRESSION:
        return access.child_by_field_name(cs.FIELD_NAME)
    # `x?.M`: the name stands in the binding after the operator.
    for child in access.children:
        if child.type == cs.TS_CSHARP_MEMBER_BINDING_EXPRESSION:
            return child.child_by_field_name(cs.FIELD_NAME)
    return None


def member_call_name(node: Node) -> Node | None:
    """The method name a member call invokes, or None for any other call."""
    # Java `method_invocation` / PHP `member_call_expression`: the call
    # itself holds the receiver and the name.
    if node.child_by_field_name(cs.FIELD_OBJECT) is not None and (
        name := node.child_by_field_name(cs.FIELD_NAME)
    ):
        return name
    func = node.child_by_field_name(cs.FIELD_FUNCTION)
    if node.type == cs.TS_GO_TYPE_CONVERSION_EXPRESSION or (
        func and func.type == cs.TS_GO_INDEX_EXPRESSION
    ):
        func = go_instantiated_callee(node)
        if func and func.type == cs.TS_GO_QUALIFIED_TYPE:
            return func.child_by_field_name(cs.FIELD_NAME)
    if func is not None and func.type == cs.TS_GENERIC_FUNCTION:
        # Rust turbofish `x.parse::<u64>()`.
        func = func.child_by_field_name(cs.FIELD_FUNCTION)
    if func is None:
        return None
    if func.type in (
        cs.TS_CSHARP_MEMBER_ACCESS_EXPRESSION,
        cs.TS_CSHARP_CONDITIONAL_ACCESS_EXPRESSION,
    ):
        return _csharp_member_name(func)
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


class NameBinding(NamedTuple):
    """Where a local declaration says what a name is: a value, or a function
    of that name declared nearer than one."""

    start: int
    end: int
    is_value: bool = True


type NameBindings = dict[str, list[NameBinding]]


def names_a_value(bindings: NameBindings, name: str, at: int) -> bool:
    """Whether `name` read at byte `at` is a local value.

    The nearest declaration decides, and of two in one scope the later
    starts later. A block's own function hides the parameter whose scope
    starts where the block does.
    """
    covering = [b for b in bindings.get(name, ()) if b.start <= at < b.end]
    nearest = max(covering, key=lambda b: (b.start, not b.is_value), default=None)
    return nearest is not None and nearest.is_value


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


def strip_angle_type_arguments(text: str, *, strip_whitespace: bool = False) -> str:
    """Drop every balanced `<...>` generic-argument span from `text`.

    `Outer<int>.Inner<Map<K, V>>` -> `Outer.Inner`: unlike cutting at the
    first `<`, segments after a generic outer stay intact. When
    `strip_whitespace` is True, whitespace outside angle brackets is dropped
    as well.
    """
    kept: list[str] = []
    depth = 0
    for ch in text:
        if ch == cs.CHAR_ANGLE_OPEN:
            depth += 1
        elif ch == cs.CHAR_ANGLE_CLOSE:
            depth = max(depth - 1, 0)
        elif depth == 0 and (not strip_whitespace or not ch.isspace()):
            kept.append(ch)
    return "".join(kept)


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
        language in cs.JS_TS_LANGUAGES and "abstract" in modifiers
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
    is_shadowed: Callable[[Node, str, Node], bool] | None = None


class _CallableScanState(NamedTuple):
    body: Node
    invoked: set[str]
    config: _CallableScanConfig
    bound_names: Callable[[Node], set[str]]
    sites: dict[str, list[Node]] | None = None


def _cpp_declarator_binds(declarator: Node, name: str) -> bool:
    if declarator.type == "structured_binding_declarator":
        return any(
            child.type == cs.TS_IDENTIFIER and safe_decode_text(child) == name
            for child in declarator.children
        )
    return cpp_declarator_name(declarator) == name


def _cpp_declaration_declares_before(decl: Node, call_node: Node, name: str) -> bool:
    for declarator in decl.children_by_field_name(cs.FIELD_DECLARATOR):
        lhs = (
            declarator.child_by_field_name(cs.FIELD_DECLARATOR)
            if declarator.type == cs.CppNodeType.INIT_DECLARATOR
            else declarator
        )
        if (
            lhs is not None
            and lhs.end_byte <= call_node.start_byte
            and _cpp_declarator_binds(lhs, name)
        ):
            return True
    return False


def _cpp_for_range_declares(scope: Node, call_node: Node, name: str) -> bool:
    init = scope.child_by_field_name("initializer")
    if (
        init is not None
        and init.start_byte < call_node.start_byte
        and _cpp_scope_declares(init, call_node, name)
    ):
        return True
    body = scope.child_by_field_name(cs.KEY_BODY)
    if body is None or not (
        body.start_byte <= call_node.start_byte and call_node.end_byte <= body.end_byte
    ):
        return False
    decl = scope.child_by_field_name(cs.FIELD_DECLARATOR)
    return decl is not None and _cpp_declarator_binds(decl, name)


def _cpp_scope_declares(scope: Node, call_node: Node, name: str) -> bool:
    if scope.type == "for_range_loop":
        return _cpp_for_range_declares(scope, call_node, name)
    if scope.type == "catch_clause":
        params = scope.child_by_field_name(cs.KEY_PARAMETERS)
        return (
            params is not None
            and params.end_byte <= call_node.start_byte
            and name in _cpp_param_list_names(params)
        )
    for sibling in scope.children:
        if sibling.start_byte >= call_node.start_byte:
            return False
        if sibling.type in ("condition_clause", "init_statement") and (
            _cpp_scope_declares(sibling, call_node, name)
        ):
            return True
        if sibling.type == cs.CppNodeType.DECLARATION and (
            _cpp_declaration_declares_before(sibling, call_node, name)
        ):
            return True
    return False


def _is_cpp_call_shadowed(call_node: Node, name: str, body_node: Node) -> bool:
    # A C/C++ parameter is shadowed at `call_node` when an enclosing block,
    # loop, condition clause or catch handler declares `name` lexically before
    # the call inside the function body.
    current = call_node.parent
    while current is not None:
        if _cpp_scope_declares(current, call_node, name):
            return True
        if current == body_node:
            return False
        current = current.parent
    return False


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
_CPP_OPAQUE_SCOPES = cs.CPP_NESTED_SCOPE_NODE_TYPES - _CPP_CLOSURE_SCOPES
_CPP_SCAN = _CallableScanConfig(
    cs.TS_CPP_CALL_EXPRESSION,
    cs.CppNodeType.IDENTIFIER,
    _CPP_CLOSURE_SCOPES,
    _CPP_OPAQUE_SCOPES,
    _is_cpp_call_shadowed,
)
_CPP_PARAMETER_DECLARATIONS = frozenset(
    {
        cs.CppNodeType.PARAMETER_DECLARATION,
        cs.CppNodeType.OPTIONAL_PARAMETER_DECLARATION,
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
    state = _CallableScanState(body_node, invoked, scan, scope_bound_names)
    _scan_invoked_parameters(body_node, set(candidates), state)
    return invoked


def _cpp_scope_bound_names(scope_node: Node) -> set[str]:
    # A C++ lambda's own parameters and init-captures (`[cb = actual]`) shadow
    # a same-named parameter of the enclosing function, so subtract them before
    # scanning the lambda body. Otherwise the lambda invoking its own `cb`
    # looks like an invocation of the outer `cb`.
    declarator = scope_node.child_by_field_name(cs.FIELD_DECLARATOR)
    bound = set(_cpp_declarator_param_names(declarator))
    captures = scope_node.child_by_field_name("captures")
    if captures is not None:
        for cap in captures.named_children:
            if cap.type != "lambda_capture_initializer":
                continue
            left = cap.child_by_field_name("left")
            if left is not None and (name := safe_decode_text(left)):
                bound.add(name)
    return bound


def cpp_declarator_name(declarator: Node | None) -> str | None:
    # Unwrap pointer/reference/parenthesized/function declarators down to the
    # bound identifier (`int (*cb)()` -> cb, `T& x` -> x, `Fn cb` -> cb).
    name_node = ps.c_family_declarator_name_node(
        declarator, include_bare_ident_child=False
    )
    return safe_decode_text(name_node) if name_node is not None else None


def cpp_parameter_names(func_node: Node) -> list[str]:
    # Ordered parameter names from the function declarator's parameter_list,
    # unwrapping each parameter's declarator to its bound identifier.
    params = ps.c_family_parameter_list(
        func_node, unwrap_template=False, allow_abstract=False
    )
    return _cpp_param_list_names(params)


def _cpp_declarator_param_names(declarator: Node | None) -> list[str]:
    # Bound parameter names from a (function|abstract_function) declarator's
    # `parameters` list, unwrapping each parameter's declarator to its identifier.
    if declarator is None:
        return []
    return _cpp_param_list_names(declarator.child_by_field_name(cs.KEY_PARAMETERS))


def _cpp_param_list_names(params: Node | None) -> list[str]:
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


def _all_invoked(candidates: set[str], state: _CallableScanState) -> bool:
    return state.sites is None and candidates <= state.invoked


def _scan_cpp_lambda(
    lambda_node: Node, candidates: set[str], state: _CallableScanState
) -> None:
    # Init-capture initializers (`[cb = cb()]`) and default argument values run
    # in the enclosing scope; lambda parameters and capture names shadow only
    # inside the lambda body (CodeRabbit, PR #4207).
    body = lambda_node.child_by_field_name(cs.KEY_BODY)
    for part in lambda_node.named_children:
        if part == body or part.named_child_count == 0:
            continue
        _scan_invoked_parameters(part, candidates, state)
        if _all_invoked(candidates, state):
            return
    if body is None:
        return
    inner = candidates - state.bound_names(lambda_node)
    if inner and not _all_invoked(inner, state):
        _scan_invoked_parameters(body, inner, state)


def _scan_invoked_child(
    child: Node,
    candidates: set[str],
    state: _CallableScanState,
    stack: list[Node],
) -> bool:
    # Inspect one non-leaf named child; return True when every candidate has
    # been found and callers need no call sites.
    child_type = child.type
    if child_type == state.config.call_type:
        _record_invocation(child, candidates, state)
        if _all_invoked(candidates, state):
            return True
    if child_type in state.config.closure_types:
        if child_type == cs.TS_CPP_LAMBDA_EXPRESSION:
            _scan_cpp_lambda(child, candidates, state)
            return _all_invoked(candidates, state)
        inner = candidates - state.bound_names(child)
        if inner and not _all_invoked(inner, state):
            _scan_invoked_parameters(child, inner, state)
            if _all_invoked(candidates, state):
                return True
    elif child_type not in state.config.opaque_types:
        stack.append(child)
    return False


def _scan_invoked_parameters(
    scope_node: Node,
    candidates: set[str],
    state: _CallableScanState,
) -> None:
    # Mark a candidate parameter invoked when it is called by bare name in this
    # lexical scope. Descend into nested closures that CAPTURE a candidate (do not
    # rebind it) so `outer(cb) { inner() { cb() } }` still attributes cb to outer,
    # the closure form decorator/formatter factories use. A nested scope's own
    # bound names are removed first so a shadowing local cannot masquerade as the
    # captured outer parameter. Class-like scopes are skipped entirely. `sites`,
    # when given, also collects every invoking call node per parameter.
    if not candidates or _all_invoked(candidates, state):
        return
    stack: list[Node] = [scope_node]
    while stack:
        node = stack.pop()
        for child in node.named_children:
            if child.named_child_count == 0:
                continue
            if _scan_invoked_child(child, candidates, state, stack):
                return


def _record_invocation(
    node: Node,
    candidates: set[str],
    state: _CallableScanState,
) -> None:
    # When `node` calls a candidate by bare name (`cb()`), mark that candidate
    # invoked and, if `sites` collects them, keep `node` as one of its sites.
    name = _bare_call_name(node, state.config)
    if name is None or name not in candidates:
        return
    if state.config.is_shadowed is not None and state.config.is_shadowed(
        node, name, state.body
    ):
        return
    state.invoked.add(name)
    if state.sites is not None:
        state.sites.setdefault(name, []).append(node)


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
    elif language in (cs.SupportedLanguage.C, cs.SupportedLanguage.CPP):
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
    state = _CallableScanState(
        inputs.body, set(), inputs.scan, inputs.scope_bound, sites
    )
    _scan_invoked_parameters(inputs.body, set(inputs.names), state)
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
def _slots_to_names(
    slots: Sequence[ps.ParamSlot] | None,
    *,
    skip_receivers: bool = True,
    track_variadic: bool = True,
    include_unreadable: bool = False,
) -> tuple[list[str | None], int | None]:
    if slots is None:
        return [], None
    names: list[str | None] = []
    variadic_index: int | None = None
    for slot in slots:
        if (not include_unreadable and slot.is_unreadable) or (
            skip_receivers and slot.is_receiver
        ):
            continue
        if track_variadic and slot.is_variadic and variadic_index is None:
            variadic_index = len(names)
        names.append(
            safe_decode_text(slot.name_node) if slot.name_node is not None else None
        )
    return names, variadic_index


def go_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    return _slots_to_names(ps.go_param_slots(func_node))


def js_ts_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    return _slots_to_names(
        ps.js_ts_param_slots(func_node, include_comments=True),
        include_unreadable=True,
    )


def _c_family_positional_parameter_slots(
    func_node: Node, *, track_variadic: bool
) -> tuple[list[str | None], int | None]:
    slots = ps.c_cpp_param_slots(
        func_node,
        unwrap_template=False,
        allow_abstract=False,
        include_bare_ident_child=False,
    )
    if slots is None:
        return [], None
    names: list[str | None] = []
    variadic_index: int | None = None
    for slot in slots:
        if slot.raw_node.type == cs.CppNodeType.VARIADIC_PARAMETER:
            if not track_variadic:
                continue
            if variadic_index is None:
                variadic_index = len(names)
            names.append(None)
            continue
        if slot.raw_node.type not in _CPP_PARAMETER_DECLARATIONS:
            continue
        names.append(
            safe_decode_text(slot.name_node) if slot.name_node is not None else None
        )
    return names, variadic_index


def cpp_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    return _c_family_positional_parameter_slots(func_node, track_variadic=False)


def java_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    # Java `formal_parameters` -> `formal_parameter` plus a trailing
    # `spread_parameter` (`String... xs`); `receiver_parameter` (`A this`)
    # occupies no runtime slot.
    return _slots_to_names(ps.java_param_slots(func_node))


def csharp_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    # C# extension `this` parameter stays caller-supplied; `params T[] tail`
    # is the trailing variadic slot.
    return _slots_to_names(ps.csharp_param_slots(func_node), skip_receivers=False)


def lua_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    return _slots_to_names(ps.lua_param_slots(func_node))


def scala_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    # Curried definitions (`def f(a: Int)(b: Int)`) have several sibling
    # `parameters` lists; only the first maps to arg:<index> at a call site.
    return _slots_to_names(ps.scala_param_slots(func_node, all_lists=False))


def rust_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    # A `self_parameter` is the receiver and takes no positional slot; normal
    # Rust fns have no varargs so variadic_index stays None.
    raw = ps.rust_param_slots(func_node)
    if raw is None:
        return [], None
    slots = [slot for slot in raw if slot.raw_node.type == cs.TS_RS_PARAMETER]
    return _slots_to_names(slots, skip_receivers=False, track_variadic=False)


def c_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    # Unlike C++, a trailing `...` is a well-formed `variadic_parameter`,
    # recorded as the variadic slot (printf-style sinks).
    return _c_family_positional_parameter_slots(func_node, track_variadic=True)


def php_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    # PHP formal parameters: `simple_parameter` keeps the `$`-prefixed
    # `variable_name` (`$m`) so it matches in-body references. Variadic and
    # constructor property-promotion parameters map to None (issue #1174).
    slots = ps.php_param_slots(func_node, include_comments=True)
    if slots is None:
        return [], None
    names: list[str | None] = []
    for slot in slots:
        if slot.raw_node.type != cs.TS_PHP_SIMPLE_PARAMETER:
            names.append(None)
            continue
        name_node = slot.pattern_node
        names.append(
            name_node.text.decode(cs.ENCODING_UTF8)
            if name_node is not None and name_node.text is not None
            else None
        )
    return names, None


def dart_positional_parameter_slots(
    func_node: Node,
) -> tuple[list[str | None], int | None]:
    # Flattens optional-positional `[a, b]` and named `{a, b}` parameters,
    # keeping only direct `name`-field identifiers. No variadic slot (#1173).
    slots = ps.dart_param_slots(func_node)
    if slots is None:
        return [], None
    return [
        slot.pattern_node.text.decode(cs.ENCODING_UTF8)
        if slot.pattern_node is not None and slot.pattern_node.text is not None
        else None
        for slot in slots
    ], None


def _method_end_line(node: ASTNode, language: cs.SupportedLanguage | None) -> int:
    if language == cs.SupportedLanguage.DART:
        from .dart import dart_definition_end_point

        return dart_definition_end_point(node)[0] + 1
    return _method_extent(node, language).end_point[0] + 1


def _method_extent(node: ASTNode, language: cs.SupportedLanguage | None) -> ASTNode:
    """The node that holds all of the method's code."""
    if language == cs.SupportedLanguage.SYSTEMVERILOG and node.type in cs.SV_HEADERS:
        # A header stands for its design unit, whose code comes after it.
        return node.parent or node
    return node


def _resolve_method_name(
    method_node: ASTNode, language: cs.SupportedLanguage, skip_cpp_artifact_check: bool
) -> str | None:
    if language == cs.SupportedLanguage.SYSTEMVERILOG:
        from ..language_spec import systemverilog_name

        return systemverilog_name(method_node)
    if language == cs.SupportedLanguage.CPP:
        from .cpp import utils as cpp_utils

        # Inside an intact class body a macro invocation parsed as a type-less
        # member (`FMT_CATCH(...) {}`) can never be a ctor of another class, so
        # the shape check alone is decisive here. skip_cpp_artifact_check: the
        # orphan-ctor flush already ran the class-registry tiebreak (a zero-param
        # orphan ctor SHARES the artifact shape and must not be re-dropped here).
        artifact = (
            not skip_cpp_artifact_check
            and cpp_utils.is_macro_invocation_artifact(method_node)
        )
        return (
            None if artifact else cpp_utils.extract_function_name(method_node) or None
        )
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
    if language in cs.JS_TS_LANGUAGES:
        from .js_ts.utils import arrow_binding_name, named_expression_binding

        # Use the same bindings as the call pass, including field initializers.
        if bound := named_expression_binding(method_node) or arrow_binding_name(
            method_node
        ):
            return bound
    return safe_decode_text(method_node.child_by_field_name(cs.FIELD_NAME))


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
    if annotated_override_sink is not None and "@override" in decorators:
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
    # declaring the method again shares (#3360 review). A Rust one's is the
    # type its impl block names, wherever the block is written (#3170).
    origin = (
        str(file_path)
        if language in (cs.SupportedLanguage.GO, cs.SupportedLanguage.RUST)
        and file_path is not None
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


def dart_chain_return_props(node: ASTNode) -> PropertyDict:
    """The class a Dart call continues on, stored for the same reason."""
    # Local import, like type_facts': the Dart helpers import this module.
    from .dart.utils import dart_return_type_name

    if chain := dart_return_type_name(node):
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
    if language == cs.SupportedLanguage.DART:
        return dart_chain_return_props(method_node)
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
    if (
        language == cs.SupportedLanguage.DART
        and method_node.type == cs.TS_DART_SETTER_SIGNATURE
    ):
        function_registry.mark_setter(method_qn)
    if language in cs.JS_TS_LANGUAGES:
        if cs.TS_SET_ACCESSOR_KEYWORD in modifiers:
            function_registry.mark_setter(method_qn)
        if cs.TS_STATIC in modifiers:
            function_registry.mark_static(method_qn)
    elif language == cs.SupportedLanguage.PYTHON and decorators:
        function_registry.mark_python_accessor(method_qn, decorators)
    if _is_abstract_member(decorators, method_node, language):
        function_registry.mark_abstract(method_qn)


def _route_decorators(
    decorators: PropertyValue, language: cs.SupportedLanguage
) -> PropertyValue:
    if language not in cs.JS_TS_LANGUAGES or not isinstance(decorators, list):
        return decorators
    # NestJS decorators need the class prefix, applied by controller_routes.
    return [
        d
        for d in decorators
        if not (isinstance(d, str) and d.startswith(NEST_DECORATORS))
    ]


def _method_modifiers(
    method_node: ASTNode,
    language: cs.SupportedLanguage | None,
    lang_queries: LanguageQueries | None,
) -> tuple[list[str], list[str]]:
    modifiers, decorators = (
        extract_modifiers_and_decorators(method_node, lang_queries)
        if lang_queries
        else ([], [])
    )
    if (
        language == cs.SupportedLanguage.DART
        and method_node.type in cs.DART_CONSTRUCTOR_SIGNATURE_TYPES
    ):
        modifiers.append(cs.KEYWORD_CONSTRUCTOR)
    return modifiers, decorators


def ingest_method(
    method_node: ASTNode,  # NOSONAR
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
    generator: str | None = None,
    member_aliases: tuple[str, ...] = (),
    property_sink: list[tuple[str, str, list[str], PropertyDict]] | None = None,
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

    modifiers, decorators = _method_modifiers(method_node, language, lang_queries)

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
    method_props.update(
        anchor_hash_props(_method_extent(method_node, language), decorators)
    )
    method_props.update(decorated_start_props(method_node))

    if (
        language == cs.SupportedLanguage.PYTHON
        and decorators
        and module_qn
        and property_sink is not None
    ):
        property_sink.append((module_qn, method_qn, decorators, method_props))
        is_property = False
    else:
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
    if generator:
        method_props[cs.KEY_GENERATED] = True
        method_props[cs.KEY_GENERATOR] = generator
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
        _route_decorators(method_props.get(cs.KEY_DECORATORS), language),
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

    logger.debug(f"  Found {export_type}: {function_name} (qn: {function_qn})")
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
    name = name.lstrip("~")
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
    # `arrow_binding_name` reads the binding from there, so the
    # identifier sits above the node the caller passed. Walk out a bounded
    # distance rather than threading a node through every extraction branch --
    # a name that belongs to this definition is always within a step or two.
    ancestor = node.parent
    for _ in range(_NAME_SPAN_ANCESTOR_LIMIT):
        if ancestor is None:
            break
        field = ancestor.child_by_field_name(
            cs.FIELD_PROPERTY
            if ancestor.type == cs.TS_JS_FIELD_DEFINITION
            else cs.FIELD_NAME
        )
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


def nearest_qns(qns: set[str], anchor: str) -> set[str]:
    """Those of `qns` that share the longest path with `anchor`.

    Two projects of a repository may each declare the name; the one with the
    longest common prefix is in the same project.
    """
    if len(qns) < 2:
        return qns
    parts = anchor.split(cs.SEPARATOR_DOT)
    shared = {qn: _shared_segments(parts, qn) for qn in qns}
    best = max(shared.values())
    return {qn for qn, depth in shared.items() if depth == best}


def _shared_segments(parts: list[str], qn: str) -> int:
    theirs = qn.split(cs.SEPARATOR_DOT)
    pairs = zip(parts, theirs, strict=False)
    return sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], pairs))
