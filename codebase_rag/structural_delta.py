"""Structural delta after a write (issue #1525).

An edit lands in the graph through the scoped re-ingest (issue #1524); this
module reads the touched files' subgraph before and after that re-ingest and
reports what the edit did to the structure: symbols added, removed and
renamed, callers left pointing at nothing, signature changes with an arity
verdict per call site, new duplicates of existing functions, new import
cycles, and the tests that reach the changed symbols. It is the in-memory
twin of `services/graph_diff.py`, which diffs exported indexes offline.

Everything is fixed Cypher scoped to one project plus client-side set
arithmetic over the fetched rows, so the report is deterministic and cheap:
the graph reads are linear in the touched files' edges, plus one linear
project scan for the duplicate index; tests reaching a changed symbol are
found by walking its callers one hop at a time.
"""

from __future__ import annotations

import ast
import re
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from types import AsyncGeneratorType, CoroutineType, MappingProxyType
from typing import NamedTuple, NotRequired, TypedDict

from tree_sitter import Node, Parser, Tree

from . import constants as cs
from . import cypher_queries as cq
from .crash_correlation import ArityError, diagnose_arity
from .dead_code import (
    _is_test_symbol,
    _node_props,
    _NodeId,
    _rust_test_fn_spans,
    _rust_test_modules_from_nodes,
)
from .duplicates import _jaccard
from .graph_query import QueryFn, _longer_project_prefixes, _opt_int, _prefix
from .language_spec import LANGUAGE_SPECS, get_language_for_extension
from .parser_loader import load_parsers
from .types_defs import PropertyDict, ReingestReport, ResultRow
from .unresolved_references import (
    UnresolvedReference,
)
from .unresolved_references import (
    unresolved_references as _unresolved_references,
)
from .utils.source_encoding import grammar_bytes, source_codec

_METHOD_LABELS = frozenset({cs.NodeLabel.METHOD.value})


class Definition(NamedTuple):
    label: str
    qualified_name: str
    name: str
    path: str
    start_line: int
    end_line: int
    positional_params: tuple[str, ...] | None
    fingerprint: str
    fingerprint_nodes: int
    branches: frozenset[str]
    # None where the node records none: the graph predates them, or a
    # hand-built row leaves them out.
    decorators: tuple[str, ...] | None = None
    modifiers: tuple[str, ...] | None = None

    @property
    def is_async(self) -> bool:
        # The shape fingerprint drops the keyword, so a `def` <-> `async def`
        # flip is told apart by the modifiers alone (issue #2860).
        return cs.TS_PY_ASYNC in (self.modifiers or ())


class CallSite(NamedTuple):
    caller: str
    caller_path: str
    rel: str
    # How the edge was bound and whether an argument spreads a sequence:
    # outside Python only an exact binding with a countable argument list
    # gets a definite arity verdict (issue #2517).
    resolution: str
    spread_args: bool
    # What a Rust or C# call is written through (`S` in `S::m(s)`, "" for a
    # value): decides whether a receiver sits in the argument list.
    call_qualifier: str | None
    callee: str
    callee_path: str
    line: int | None
    col: int | None
    arg_count: int | None
    kwarg_names: tuple[str, ...]
    star_args: bool
    # `**opts` at the site: it may supply any keyword, required ones too.
    star_kwargs: bool = False


class ImportBinding(NamedTuple):
    """One name an import statement binds: `from module import name as bound`."""

    importer: str
    importer_path: str
    module: str
    imported_name: str
    bound: str
    line: int | None
    col: int | None
    # The file of the module named; empty for one outside the project.
    module_path: str = ""

    @property
    def symbol(self) -> str:
        return f"{self.module}{cs.SEPARATOR_DOT}{self.imported_name}"


class Snapshot(NamedTuple):
    """The touched files' subgraph plus the project's module import graph.

    `definitions` are the symbols defined in the touched files; `callees`
    the definitions elsewhere that the touched files' sites resolve to;
    `bindings` the by-name imports into and out of the touched files;
    `callers` the definitions elsewhere that make sites into them;
    `modules` the (qualified name, path) of each Module at a touched path,
    `module_bindings` every import of one of them, and `bases` the
    (class, base) links above the classes the sites' callers sit in.
    """

    paths: frozenset[str]
    definitions: dict[str, Definition]
    callees: dict[str, Definition]
    sites: tuple[CallSite, ...]
    imports: dict[str, frozenset[str]]
    module_paths: dict[str, str]
    # The imports that run when the importing module is imported. Only these
    # can make an import cycle: a function-local or TYPE_CHECKING import is
    # how a cycle is avoided (issue #2685).
    eager_imports: dict[str, frozenset[str]]
    # (importer, target, imported name) per import statement; "" for a
    # whole-module import. Tells an import of a name the module still binds
    # (a constant the graph has no node for) from one of a moved symbol.
    imported: frozenset[tuple[str, str, str]] = frozenset()
    bindings: tuple[ImportBinding, ...] = ()
    callers: Mapping[str, Definition] = MappingProxyType({})
    modules: frozenset[tuple[str, str]] = frozenset()
    module_bindings: tuple[ImportBinding, ...] = ()
    bases: frozenset[tuple[str, str]] = frozenset()


class RenameFinding(TypedDict):
    old: str
    new: str
    path: str


class DanglingCaller(TypedDict):
    caller: str
    path: str
    line: int | None
    col: int | None
    target: str
    renamed_to: str | None
    # Set to "base" when `line` is the call's line in the base ref because
    # the site could not be moved to its working-tree line: the edit changed
    # the caller's body, or the shifted line does not read the call (issue
    # #3171).
    line_from: NotRequired[str]


class DanglingImporter(TypedDict):
    """An import statement or `__all__` entry still naming a gone symbol,
    or an import statement still naming a gone module."""

    importer: str
    path: str
    line: int | None
    col: int | None
    kind: cs.DanglingImportKind
    name: str
    target: str
    renamed_to: str | None


class ArityAtSite(TypedDict):
    caller: str
    path: str
    line: int | None
    col: int | None
    arg_count: int | None
    kwarg_names: list[str]
    declared_count: int
    verdict: str
    # The definition the site was judged against and how its edge was bound
    # (issue #2639): a finding against a guess can be told from a real one.
    callee: str
    resolution: str


class RemoteCaller(TypedDict):
    """A call site in another service reaching a changed handler's endpoint."""

    qualified_name: str
    label: str
    path: str
    url: str
    endpoint: str


class SignatureChange(TypedDict):
    qualified_name: str
    path: str
    before: list[str] | None
    after: list[str] | None
    sites: list[ArityAtSite]
    # `added` or `removed` when the definition turned `async` or back
    # (issue #2860), else None.
    async_change: str | None
    # Call sites across the network that reach this definition's endpoint
    # (issue #1603): a signature change on a handler is a contract change
    # for them, and no CALLS edge would ever list them.
    remote_callers: list[RemoteCaller]


class ConventionAtSite(TypedDict):
    caller: str
    path: str
    line: int | None
    col: int | None
    verdict: str


class ConventionChange(TypedDict):
    """A definition whose decorators or modifiers changed how it is called
    (issue #3259), with every call site and a verdict each."""

    qualified_name: str
    path: str
    before: list[str]
    after: list[str]
    changes: list[str]
    sites: list[ConventionAtSite]


class DuplicateOriginal(TypedDict):
    qualified_name: str
    path: str
    start_line: int


class NewDuplicate(TypedDict):
    qualified_name: str
    path: str
    start_line: int
    kind: str
    similarity: float
    original: DuplicateOriginal


class TestReach(TypedDict):
    qualified_name: str
    path: str | None
    depth: int
    through: str


class SiteCounts(TypedDict):
    """CALLS and REFERENCES sites into the touched files' definitions,
    before and after."""

    before: int
    after: int


class SymbolDelta(TypedDict):
    added: list[str]
    removed: list[str]
    renamed: list[RenameFinding]
    changed: list[str]


class StaleImporter(TypedDict):
    """A module still importing from where a moved symbol used to live."""

    importer: str
    path: str
    line: int


class ParseError(TypedDict):
    """A touched file that parsed at the base and no longer does (#3232)."""

    path: str
    line: int
    col: int
    message: str
    # Definitions the base held in the file that the broken tree lost while
    # the edited text still declares them: tree-sitter's recovery dropped them,
    # not the edit, so they are not `removed` and nothing calling them is
    # dangling.
    unreliable: list[str]


class StructuralDelta(TypedDict):
    paths: list[str]
    reparsed: list[str]
    affected: list[str]
    removed_files: list[str]
    symbols: SymbolDelta
    dangling_callers: list[DanglingCaller]
    dangling_importers: list[DanglingImporter]
    signature_changes: list[SignatureChange]
    convention_changes: list[ConventionChange]
    arity_findings: list[ArityAtSite]
    new_duplicates: list[NewDuplicate]
    new_import_cycles: list[list[str]]
    # Importers that still name a module a moved symbol has left. Empty for
    # every operation that moves nothing, so a non-move never carries one.
    stale_importers: list[StaleImporter]
    tests_reaching: list[TestReach]
    call_sites: SiteCounts
    # Filled by `observe` when the caller can read the base version of each
    # file; empty otherwise.
    parse_errors: list[ParseError]
    # First-party imports, module attributes and bare calls introduced by the
    # edit that resolve to nothing (issue #3250).
    unresolved_references: list[UnresolvedReference]
    reingest_ms: float
    delta_ms: float


# --- snapshot -----------------------------------------------------------------


def _text(value: object) -> str:
    return str(value) if isinstance(value, str) else ""


def _int(value: object, default: int = 0) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def _strings(value: object) -> tuple[str, ...]:
    if isinstance(value, list):
        return tuple(str(item) for item in value)
    return ()


def _recorded(value: object) -> tuple[str, ...] | None:
    return _strings(value) if isinstance(value, list) else None


def normalise_paths(paths: Iterable[Path | str], repo_root: Path | None) -> list[str]:
    """Repo-relative POSIX paths, the form the graph stores in `path`."""
    out: set[str] = set()
    for raw in paths:
        path = Path(raw)
        if repo_root is not None and path.is_absolute():
            try:
                path = path.resolve().relative_to(repo_root.resolve())
            except ValueError:
                continue
        out.add(path.as_posix())
    return sorted(out)


def _definition(row: ResultRow) -> Definition:
    params = row.get(cs.KEY_POSITIONAL_PARAMS)
    return Definition(
        label=_text(row.get(cs.KEY_LABEL)),
        qualified_name=_text(row.get(cs.KEY_QUALIFIED_NAME)),
        name=_text(row.get(cs.KEY_NAME)),
        path=_text(row.get(cs.KEY_PATH)),
        start_line=_int(row.get(cs.KEY_START_LINE)),
        end_line=_int(row.get(cs.KEY_END_LINE)),
        positional_params=_strings(params) if isinstance(params, list) else None,
        fingerprint=_text(row.get(cs.KEY_AST_FINGERPRINT)),
        fingerprint_nodes=_int(row.get(cs.KEY_AST_FINGERPRINT_NODES)),
        branches=frozenset(_strings(row.get(cs.KEY_AST_BRANCH_FINGERPRINTS))),
        decorators=_recorded(row.get(cs.KEY_DECORATORS)),
        modifiers=_recorded(row.get(cs.KEY_MODIFIERS)),
    )


def _site(row: ResultRow) -> CallSite:
    qualifier = row.get(cs.KEY_CALL_QUALIFIER)
    return CallSite(
        caller=_text(row.get(cs.KEY_FROM_QN)),
        caller_path=_text(row.get(cs.KEY_FROM_PATH)),
        rel=_text(row.get(cs.KEY_REL_TYPE)),
        resolution=_text(row.get(cs.KEY_RESOLUTION)),
        spread_args=row.get(cs.KEY_SPREAD_ARGS) is True,
        call_qualifier=qualifier if isinstance(qualifier, str) else None,
        callee=_text(row.get(cs.KEY_TO_QN)),
        callee_path=_text(row.get(cs.KEY_TO_PATH)),
        line=_opt_int(row.get(cs.KEY_LINE)),
        col=_opt_int(row.get(cs.KEY_COL)),
        arg_count=_opt_int(row.get(cs.KEY_ARG_COUNT)),
        kwarg_names=_strings(row.get(cs.KEY_KWARG_NAMES)),
        star_args=row.get(cs.KEY_STAR_ARGS) is True,
        star_kwargs=row.get(cs.KEY_STAR_KWARGS) is True,
    )


def _binding(row: ResultRow) -> ImportBinding:
    imported_name = _text(row.get(cs.KEY_IMPORTED_NAME))
    return ImportBinding(
        importer=_text(row.get(cs.KEY_FROM_QN)),
        importer_path=_text(row.get(cs.KEY_FROM_PATH)),
        module=_text(row.get(cs.KEY_TO_QN)),
        imported_name=imported_name,
        # A wildcard binds no single name and records no alias.
        bound=_text(row.get(cs.KEY_ALIAS)) or imported_name,
        line=_opt_int(row.get(cs.KEY_LINE)),
        col=_opt_int(row.get(cs.KEY_COL)),
        module_path=_text(row.get(cs.KEY_TO_PATH)),
    )


def _touched_modules(
    fetch_all: QueryFn, params: PropertyDict
) -> frozenset[tuple[str, str]]:
    """The (qualified name, path) of each Module at a touched path."""
    return frozenset(
        (qn, _text(row.get(cs.KEY_PATH)))
        for row in fetch_all(cq.CYPHER_DELTA_MODULES, params)
        if (qn := _text(row.get(cs.KEY_QUALIFIED_NAME)))
    )


def _enclosing_names(qualified_name: str) -> list[str]:
    """The qualified names `qualified_name` is nested in, innermost first."""
    parts = qualified_name.partition(cs.CHAR_PAREN_OPEN)[0].split(cs.SEPARATOR_DOT)
    return [cs.SEPARATOR_DOT.join(parts[:end]) for end in range(len(parts) - 1, 0, -1)]


def _bases_above(
    fetch_all: QueryFn, params: PropertyDict, callers: Iterable[str]
) -> frozenset[tuple[str, str]]:
    """The (class, base) links above the classes `callers` sit in, read one
    level at a time up to the top of each hierarchy."""
    frontier = {name for caller in callers for name in _enclosing_names(caller)}
    seen: set[str] = set()
    links: set[tuple[str, str]] = set()
    while frontier:
        seen |= frontier
        rows = fetch_all(
            cq.CYPHER_DELTA_BASES, {**params, cs.KEY_QNS: sorted(frontier)}
        )
        found = {
            (source, base)
            for row in rows
            if (source := _text(row.get(cs.KEY_FROM_QN)))
            and (base := _text(row.get(cs.KEY_TO_QN)))
        }
        links |= found
        frontier = {base for _, base in found} - seen
    return frozenset(links)


def _chain(
    caller: str, bases: frozenset[tuple[str, str]]
) -> frozenset[tuple[str, str]]:
    """The (class, base) links above the classes `caller` sits in."""
    above: dict[str, list[str]] = {}
    for source, base in bases:
        above.setdefault(source, []).append(base)
    pending = _enclosing_names(caller)
    seen: set[str] = set()
    links: set[tuple[str, str]] = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        for base in above.get(name, ()):
            links.add((name, base))
            pending.append(base)
    return frozenset(links)


def _module_import_bindings(
    fetch_all: QueryFn, params: PropertyDict
) -> tuple[ImportBinding, ...]:
    """Every import of a Module at a touched path."""
    return tuple(
        binding
        for binding in (
            _binding(row) for row in fetch_all(cq.CYPHER_DELTA_MODULE_IMPORTERS, params)
        )
        if binding.importer and binding.module
    )


def _named_import_bindings(
    fetch_all: QueryFn, params: PropertyDict
) -> tuple[ImportBinding, ...]:
    """The named imports of the snapshot's modules (issue #2516)."""
    return tuple(
        binding
        for binding in (
            _binding(row) for row in fetch_all(cq.CYPHER_DELTA_NAMED_IMPORTS, params)
        )
        if binding.importer and binding.module and binding.imported_name
    )


def _has_longer_project_owner(
    qualified_name: str, longer_project_prefixes: Iterable[str]
) -> bool:
    return any(
        qualified_name == project_name
        or qualified_name.startswith(f"{project_name}{cs.SEPARATOR_DOT}")
        for project_name in longer_project_prefixes
    )


def _definitions_by_qn(
    fetch_all: QueryFn,
    qns: list[str],
    project_name: str,
    longer_prefixes: tuple[str, ...],
) -> dict[str, Definition]:
    """The definitions of `qns`, read by qualified name wherever they are."""
    if not qns:
        return {}
    rows = fetch_all(
        cq.CYPHER_DELTA_DEFINITIONS_BY_QN,
        {
            cs.KEY_QNS: qns,
            cs.KEY_PROJECT_PREFIX: _prefix(project_name),
            cs.KEY_LONGER_PROJECT_PREFIXES: list(longer_prefixes),
        },
    )
    return {d.qualified_name: d for d in map(_definition, rows)}


def snapshot(
    fetch_all: QueryFn,
    project_name: str,
    paths: Iterable[str],
    *,
    longer_project_prefixes: tuple[str, ...] | None = None,
    chain_callers: Iterable[str] = (),
) -> Snapshot:
    """Read the subgraph of `paths` (repo-relative) and the module imports.

    `chain_callers` are callers whose class hierarchy is read as well as
    that of the snapshot's own sites: those of the snapshot before an
    edit, which the graph after it may no longer draw.
    """
    path_list = sorted(set(paths))
    longer_prefixes = (
        _longer_project_prefixes(fetch_all, project_name)
        if longer_project_prefixes is None
        else longer_project_prefixes
    )
    params: PropertyDict = {
        cs.KEY_PROJECT_PREFIX: _prefix(project_name),
        cs.KEY_LONGER_PROJECT_PREFIXES: list(longer_prefixes),
        cs.CYPHER_PARAM_PATHS: list(path_list),
    }
    definitions: dict[str, Definition] = {}
    for row in fetch_all(cq.CYPHER_DELTA_DEFINITIONS, params):
        definition = _definition(row)
        if definition.qualified_name:
            definitions[definition.qualified_name] = definition
    sites = tuple(
        site
        for site in (_site(row) for row in fetch_all(cq.CYPHER_DELTA_SITES, params))
        if site.caller and site.callee
    )
    # A caller in another file is read too: what `this` is in it decides
    # how its call into a touched file binds (bot review on PR #3311).
    missing_callees = {s.callee for s in sites} - set(definitions)
    missing_callers = {s.caller for s in sites} - set(definitions)
    missing = sorted(missing_callees | missing_callers)
    found = _definitions_by_qn(fetch_all, missing, project_name, longer_prefixes)
    callees = {qn: d for qn, d in found.items() if qn in missing_callees}
    callers = {qn: d for qn, d in found.items() if qn in missing_callers}
    graph = _module_imports(fetch_all, params)
    return Snapshot(
        paths=frozenset(path_list),
        definitions=definitions,
        callees=callees,
        sites=sites,
        imports=graph.imports,
        module_paths=graph.module_paths,
        eager_imports=graph.eager,
        imported=graph.imported,
        bindings=_named_import_bindings(fetch_all, params),
        callers=callers,
        modules=_touched_modules(fetch_all, params),
        module_bindings=_module_import_bindings(fetch_all, params),
        bases=_bases_above(
            fetch_all, params, {site.caller for site in sites} | set(chain_callers)
        ),
    )


class _ModuleImports(NamedTuple):
    imports: dict[str, frozenset[str]]
    eager: dict[str, frozenset[str]]
    module_paths: dict[str, str]
    imported: frozenset[tuple[str, str, str]]


def _module_imports(fetch_all: QueryFn, params: PropertyDict) -> _ModuleImports:
    """The module import graph, its import-time subgraph, each importing
    module's path, and every (importer, target, imported name). Every module
    either graph names is a node of it."""
    imports: dict[str, set[str]] = {}
    eager: dict[str, set[str]] = {}
    module_paths: dict[str, str] = {}
    imported: set[tuple[str, str, str]] = set()
    for row in fetch_all(cq.CYPHER_DELTA_MODULE_IMPORTS, params):
        source = _text(row.get(cs.KEY_FROM_QN))
        target = _text(row.get(cs.KEY_TO_QN))
        if not source or not target:
            continue
        imports.setdefault(source, set()).add(target)
        imported.add((source, target, _text(row.get(cs.KEY_IMPORTED_NAME))))
        imports.setdefault(target, set())
        if row.get(cs.KEY_IMPORT_SCOPE) is None:
            eager.setdefault(source, set()).add(target)
            eager.setdefault(target, set())
        module_paths[source] = _text(row.get(cs.KEY_FROM_PATH))
        if to_path := _text(row.get(cs.KEY_TO_PATH)):
            module_paths.setdefault(target, to_path)
    return _ModuleImports(
        imports={qn: frozenset(targets) for qn, targets in imports.items()},
        eager={qn: frozenset(targets) for qn, targets in eager.items()},
        module_paths=module_paths,
        imported=frozenset(imported),
    )


# --- symbols ------------------------------------------------------------------


def _pair_by_shape(
    removed: list[str], by_shape: dict[tuple[str, str], list[str]], before: Snapshot
) -> tuple[list[RenameFinding], list[str]]:
    """Pass 1: same fingerprint, same file, new name -- a plain rename."""
    renames: list[RenameFinding] = []
    unpaired: list[str] = []
    for qn in removed:
        definition = before.definitions[qn]
        candidates = by_shape.get((definition.path, definition.fingerprint))
        if definition.fingerprint and candidates:
            renames.append(
                RenameFinding(old=qn, new=candidates.pop(0), path=definition.path)
            )
        else:
            unpaired.append(qn)
    return renames, unpaired


def _pair_by_move(
    unpaired: list[str],
    by_shape: dict[tuple[str, str], list[str]],
    before: Snapshot,
    after: Snapshot,
) -> tuple[list[RenameFinding], list[str]]:
    """Pass 2: same name and body, different file -- a move (issue #1534)."""
    by_name_shape: dict[tuple[str, str], list[str]] = {}
    for candidates in by_shape.values():
        for qn in candidates:
            definition = after.definitions[qn]
            by_name_shape.setdefault(
                (definition.name, definition.fingerprint), []
            ).append(qn)
    renames: list[RenameFinding] = []
    still_unpaired: list[str] = []
    for qn in unpaired:
        definition = before.definitions[qn]
        candidates = by_name_shape.get((definition.name, definition.fingerprint))
        if definition.fingerprint and candidates:
            new = candidates.pop(0)
            by_shape[(after.definitions[new].path, definition.fingerprint)].remove(new)
            renames.append(RenameFinding(old=qn, new=new, path=definition.path))
        else:
            still_unpaired.append(qn)
    return renames, still_unpaired


def _carried_container(
    qn: str,
    renames: list[RenameFinding],
    paired_new: set[str],
    added: list[str],
    before: Snapshot,
    after: Snapshot,
) -> str | None:
    """The added container a removed one moved to, when its members agree.

    A class carries no fingerprint of its own, so a renamed class reads as
    removed plus added; its methods do carry one and were paired already.
    """
    definition = before.definitions[qn]
    if definition.fingerprint:
        return None
    prefix = qn + cs.SEPARATOR_DOT
    targets = {
        r["new"][: len(r["new"]) - (len(r["old"]) - len(qn))]
        for r in renames
        if r["old"].startswith(prefix)
    }
    if len(targets) != 1:
        return None
    (target,) = targets
    candidate = after.definitions.get(target)
    if (
        candidate is None
        or candidate.fingerprint
        or candidate.label != definition.label
        or target in paired_new
        or target not in added
    ):
        return None
    return target


def _pair_lone_containers(
    still_unpaired: list[str],
    renames: list[RenameFinding],
    paired_new: set[str],
    added: list[str],
    before: Snapshot,
    after: Snapshot,
    declared: frozenset[tuple[str, str]],
) -> list[RenameFinding]:
    """Pass 4: an EMPTY container, paired only when the caller DECLARED it.

    An empty container has no fingerprint and no descendants, and the only
    thing that changed is its name -- so nothing in the two snapshots can
    tell a rename from a replacement. They are the same edit. Neither
    content similarity (git's heuristic) nor tree-sitter's changed ranges
    separates them, because the difference is intent, not syntax.

    So this pass does not infer. An operation that RENAMED something knows
    which pairs it applied and passes them in `declared`; anything else is
    reported as a removal plus an addition, which is the truth about what
    the snapshots show. Guessing here produced renames that never happened,
    and the contract treats an unexpected rename as a failure, so an
    invented one rolls back a correct edit (Greptile, PR #1547).
    """
    lone_removed = [
        qn
        for qn in still_unpaired
        if not before.definitions[qn].fingerprint
        and not any(r["old"] == qn for r in renames)
    ]
    lone_added = [
        qn
        for qn in added
        if qn not in paired_new and not after.definitions[qn].fingerprint
    ]
    found: list[RenameFinding] = []
    for qn in lone_removed:
        definition = before.definitions[qn]
        matches = [
            other
            for other in lone_added
            if (qn, other) in declared
            and after.definitions[other].path == definition.path
            and after.definitions[other].label == definition.label
        ]
        if len(matches) != 1:
            continue
        target = matches[0]
        peers = [other for other in lone_removed if (other, target) in declared]
        if len(peers) == 1:
            found.append(RenameFinding(old=qn, new=target, path=definition.path))
            paired_new.add(target)
            lone_added.remove(target)
    return found


def _renames(
    removed: list[str],
    added: list[str],
    before: Snapshot,
    after: Snapshot,
    declared: frozenset[tuple[str, str]] = frozenset(),
    reshaped: frozenset[tuple[str, str]] = frozenset(),
) -> list[RenameFinding]:
    # A rename keeps the body: the same whole-skeleton fingerprint under a
    # new name in the same file. Paired one-to-one in sorted order so a
    # duplicated body cannot be reported as two renames of one symbol.
    #
    # Four passes, each narrower than the last and each extracted to its own
    # function (S3776): plain rename, move, container carried by its members,
    # then the lone empty container.
    by_shape: dict[tuple[str, str], list[str]] = {}
    for qn in added:
        definition = after.definitions[qn]
        if definition.fingerprint:
            by_shape.setdefault((definition.path, definition.fingerprint), []).append(
                qn
            )

    renames, unpaired = _pair_by_shape(removed, by_shape, before)
    moved, still_unpaired = _pair_by_move(unpaired, by_shape, before, after)
    renames.extend(moved)

    paired_new = {r["new"] for r in renames}
    for qn in still_unpaired:
        target = _carried_container(qn, renames, paired_new, added, before, after)
        if target is not None:
            renames.append(
                RenameFinding(old=qn, new=target, path=before.definitions[qn].path)
            )
            paired_new.add(target)

    renames.extend(
        _pair_lone_containers(
            still_unpaired, renames, paired_new, added, before, after, declared
        )
    )
    # Pass 5: a pair whose body the operation itself rewrote (a move that
    # respelled a relative import for its new package) changed shape by
    # design, so only the operation's word can pair it.
    paired_old = {r["old"] for r in renames}
    for old, new in sorted(reshaped):
        if (
            old in still_unpaired
            and old not in paired_old
            and new in added
            and new not in paired_new
            and before.definitions[old].label == after.definitions[new].label
        ):
            renames.append(
                RenameFinding(old=old, new=new, path=before.definitions[old].path)
            )
            paired_new.add(new)
    return renames


def _language(path: str) -> cs.SupportedLanguage | None:
    return get_language_for_extension(Path(path).suffix) if path else None


def _params_moved(old: Definition, new: Definition) -> bool:
    """Whether the declared parameters differ between the two snapshots.

    Outside Python a list on one side only was never extracted on the other
    (a graph indexed before issue #2517), which is no signature change.
    """
    if old.positional_params == new.positional_params:
        return False
    if _language(new.path) not in cs.DECLARED_ARITY_LANGUAGES:
        return True
    return old.positional_params is not None and new.positional_params is not None


def _reshaped(old: Definition, new: Definition) -> bool:
    """Whether the skeleton or the declared parameters moved."""
    return old.fingerprint != new.fingerprint or _params_moved(old, new)


def _attributes_moved(old: Definition, new: Definition) -> bool:
    """Whether the decorators or modifiers differ (issue #3259).

    The fingerprint covers neither: a Python decorator sits outside the
    function node, and the skeleton drops modifier keywords. A side that
    recorded none is not compared, as for the parameter lists.
    """
    decorators = (
        old.decorators is not None
        and new.decorators is not None
        and old.decorators != new.decorators
    )
    return decorators or (
        old.modifiers is not None
        and new.modifiers is not None
        and frozenset(old.modifiers) != frozenset(new.modifiers)
    )


def _changed(before: Snapshot, after: Snapshot) -> list[str]:
    changed: list[str] = []
    for qn in sorted(set(before.definitions) & set(after.definitions)):
        old, new = before.definitions[qn], after.definitions[qn]
        if _reshaped(old, new) or _attributes_moved(old, new):
            changed.append(qn)
    return changed


def _symbols(
    before: Snapshot,
    after: Snapshot,
    declared: frozenset[tuple[str, str]] = frozenset(),
    reshaped: frozenset[tuple[str, str]] = frozenset(),
) -> SymbolDelta:
    added = sorted(set(after.definitions) - set(before.definitions))
    removed = sorted(set(before.definitions) - set(after.definitions))
    renamed = _renames(removed, added, before, after, declared, reshaped)
    renamed_old = {r["old"] for r in renamed}
    renamed_new = {r["new"] for r in renamed}
    return SymbolDelta(
        added=[qn for qn in added if qn not in renamed_new],
        removed=[qn for qn in removed if qn not in renamed_old],
        renamed=renamed,
        changed=_changed(before, after),
    )


# --- dangling callers ---------------------------------------------------------


# A site's line and column.
_Position = tuple[int | None, int | None]


def _held(sites: Iterable[CallSite]) -> dict[str, set[_Position]]:
    """Where each symbol is taken as a value, by its qualified name."""
    held: dict[str, set[_Position]] = {}
    for site in sites:
        if site.rel == cs.RelationshipType.REFERENCES:
            held.setdefault(site.callee, set()).add((site.line, site.col))
    return held


def _reexport_modules(
    callee_mod: str, imports: Mapping[str, frozenset[str]]
) -> frozenset[str]:
    """Every module that transitively imports `callee_mod` (potential barrels)."""
    importers_of: dict[str, list[str]] = {}
    for importer, targets in imports.items():
        for target in targets:
            importers_of.setdefault(target, []).append(importer)
    seen: set[str] = set()
    stack = list(importers_of.get(callee_mod, ()))
    while stack:
        mod = stack.pop()
        if mod == callee_mod or mod in seen:
            continue
        seen.add(mod)
        stack.extend(importers_of.get(mod, ()))
    return frozenset(seen)


def _caller_module(caller_path: str, snap: Snapshot) -> str | None:
    for mod, path in snap.module_paths.items():
        if path == caller_path:
            return mod
    return None


def _caller_imports_whole_barrel(
    caller_path: str, reexporters: frozenset[str], snap: Snapshot
) -> bool:
    caller_mod = _caller_module(caller_path, snap)
    if caller_mod is None:
        return False
    imported_barrels = snap.imports.get(caller_mod, frozenset()) & reexporters
    return any((caller_mod, mod, "") in snap.imported for mod in imported_barrels)


def _collect_barrel_names(
    caller_path: str,
    callee_name: str,
    callee_mod: str,
    snap: Snapshot,
    names: set[str],
) -> bool:
    """Add local bindings `caller_path` imports from potential re-export barrels
    of `callee_mod` (including renamed re-exports like `export { add as plus }`).

    Returns False when a wildcard, default, or whole-module barrel import makes
    the spelling set incomplete.
    """
    reexporters = _reexport_modules(callee_mod, snap.imports)
    if _caller_imports_whole_barrel(caller_path, reexporters, snap):
        return False
    for b in snap.bindings:
        if b.importer_path != caller_path or b.module == callee_mod:
            continue
        if b.imported_name == cs.IMPORTED_NAME_WILDCARD:
            return False
        if b.module not in reexporters and b.imported_name != callee_name:
            continue
        if not b.bound or b.imported_name == cs.TS_EXPORT_DEFAULT:
            return False
        names.add(b.bound)
    return True


def _collect_direct_import_names(
    caller_path: str,
    callee_name: str,
    callee_mod: str,
    snap: Snapshot,
    names: set[str],
) -> tuple[bool, bool]:
    """Inspect `caller_path`'s direct imports of `callee_mod` in `snap`.

    Returns `(ok, saw_binding)`. `ok` is False when an untracked alias form
    (wildcard, JS default, or non-Python whole-module import) is present.
    """
    is_python = Path(caller_path).suffix in cs.PY_EXTENSIONS
    saw_binding = False
    for b in snap.module_bindings:
        if b.importer_path != caller_path or b.module != callee_mod:
            continue
        if b.imported_name == callee_name:
            if not b.bound:
                return False, False
            names.add(b.bound)
            saw_binding = True
        elif b.imported_name == "" and is_python:
            saw_binding = True
        elif b.imported_name in {"", cs.IMPORTED_NAME_WILDCARD, cs.TS_EXPORT_DEFAULT}:
            return False, False
    return True, saw_binding


_IMPORT_STMT_TYPES = frozenset(
    {
        "import_statement",
        "import_from_statement",
        "future_import_statement",
        "import_declaration",
        "use_declaration",
        "using_directive",
        "namespace_use_declaration",
        "preproc_include",
    }
)
_IDENT_NODE_TYPES = frozenset(
    {
        "identifier",
        "property_identifier",
        "shorthand_property_identifier",
        "field_identifier",
    }
)


def _node_str(node: Node | None) -> str:
    if node is None or node.text is None:
        return ""
    return node.text.decode(cs.ENCODING_UTF8, errors="replace")


def _record_import_node_alias(cur: Node, names: set[str]) -> bool:
    """Record an alias introduced by `cur` into `names`, or False if untracked."""
    kind = cur.type
    if kind in ("wildcard_import", "namespace_import", "import_require_clause"):
        return False
    if kind == "import_clause" and any(
        child.type == "identifier" for child in cur.named_children
    ):
        return False
    if kind in ("aliased_import", "import_specifier"):
        imported = _node_str(cur.child_by_field_name(cs.FIELD_NAME))
        alias = _node_str(cur.child_by_field_name(cs.FIELD_ALIAS))
        if imported in names and alias:
            names.add(alias)
    elif kind == "use_as_clause" and len(cur.named_children) >= 2:
        path_leaf = _node_str(cur.named_children[0]).rsplit("::", 1)[-1]
        alias = _node_str(cur.named_children[1])
        if path_leaf in names and alias:
            names.add(alias)
    return True


def _collect_import_stmt_aliases(stmt: Node, names: set[str]) -> bool:
    """Inspect a parsed import statement for aliases of `names` or untracked forms.

    Returns False when a wildcard, namespace, or JS default import is present.
    """
    stack = [stmt]
    while stack:
        cur = stack.pop()
        if not _record_import_node_alias(cur, names):
            return False
        stack.extend(cur.named_children)
    return True


def _is_cjs_require_call(node: Node | None) -> bool:
    if node is None or node.type != cs.TS_CALL_EXPRESSION:
        return False
    fn = node.child_by_field_name(cs.FIELD_FUNCTION)
    return (
        fn is not None
        and fn.type == cs.TS_IDENTIFIER
        and _node_str(fn) == cs.JS_REQUIRE_KEYWORD
    )


def _is_dynamic_import_call(node: Node | None) -> bool:
    if node is None or node.type != cs.TS_CALL_EXPRESSION:
        return False
    fn = node.child_by_field_name(cs.FIELD_FUNCTION)
    return fn is not None and fn.type == "import"


def _record_cjs_destructured_aliases(pattern: Node, names: set[str]) -> bool:
    """Record aliases from `const { a: b } = require(...)`, or False if untracked."""
    for child in pattern.named_children:
        if child.type == cs.TS_SHORTHAND_PROPERTY_IDENTIFIER_PATTERN:
            continue
        if child.type != cs.TS_PAIR_PATTERN:
            return False
        key = _node_str(child.child_by_field_name(cs.FIELD_KEY))
        if key not in names:
            continue
        val = child.child_by_field_name(cs.FIELD_VALUE)
        alias = _node_str(val)
        if val is None or val.type != cs.TS_IDENTIFIER or not alias:
            return False
        names.add(alias)
    return True


def _collect_cjs_declarator_aliases(declarator: Node, names: set[str]) -> bool:
    name_node = declarator.child_by_field_name(cs.FIELD_NAME)
    if name_node is None or name_node.type != cs.TS_OBJECT_PATTERN:
        return False
    return _record_cjs_destructured_aliases(name_node, names)


def _inspect_deleted_module_node(cur: Node, names: set[str]) -> bool | None:
    """Check `cur` for deleted-module import/require aliases.

    Returns True when handled (do not descend), False when an untracked alias
    form is present, or None to keep walking children.
    """
    if cur.type in _IMPORT_STMT_TYPES:
        return _collect_import_stmt_aliases(cur, names)
    if cur.type == cs.TS_VARIABLE_DECLARATOR and _is_cjs_require_call(
        cur.child_by_field_name(cs.FIELD_VALUE)
    ):
        return _collect_cjs_declarator_aliases(cur, names)
    if _is_cjs_require_call(cur) or _is_dynamic_import_call(cur):
        return False
    return None


def _collect_deleted_module_import_aliases(root: Node, names: set[str]) -> bool:
    """Fallback import scan when `callee_mod` was deleted from the after graph."""
    stack = [root]
    while stack:
        cur = stack.pop()
        handled = _inspect_deleted_module_node(cur, names)
        if handled is False:
            return False
        if handled is None:
            stack.extend(cur.named_children)
    return True


def _strictly_encloses(node: Node, c_start: int, c_end: int) -> bool:
    n_start = node.start_point[0] + 1
    n_end = node.end_point[0] + 1
    return (
        n_start <= c_start and n_end >= c_end and (n_start < c_start or n_end > c_end)
    )


def _has_enclosing_scope_ref(
    root: Node,
    caller: Definition,
    names: frozenset[str],
    func_types: frozenset[str],
) -> bool:
    """Whether `caller`'s file holds a non-import reference to `names` outside
    `caller`'s body in an enclosing or module scope (e.g. a post-edit value
    alias `h = lib.helper` or `const h = calc`). Sibling functions are skipped.
    """
    c_start, c_end = caller.start_line, caller.end_line or caller.start_line
    stack = [root]
    while stack:
        cur = stack.pop()
        kind = cur.type
        if kind in _IMPORT_STMT_TYPES or kind == "comment":
            continue
        if kind in func_types and not _strictly_encloses(cur, c_start, c_end):
            continue
        if kind in _IDENT_NODE_TYPES:
            line = cur.start_point[0] + 1
            if not (c_start <= line <= c_end) and _node_str(cur) in names:
                return True
            continue
        stack.extend(cur.named_children)
    return False


def _imported_names_for_callee(
    caller_path: str,
    callee: Definition,
    callee_mod: str,
    before: Snapshot,
    after: Snapshot,
    tree: _WorkingTree | None,
) -> frozenset[str] | None:
    """Every identifier `caller_path` could spell `callee` by through imports
    before or after the edit, or None when an untracked alias may exist.
    """
    names: set[str] = {callee.name}
    ok_before, saw_before = _collect_direct_import_names(
        caller_path, callee.name, callee_mod, before, names
    )
    if not ok_before or not saw_before:
        return None
    if not _collect_barrel_names(caller_path, callee.name, callee_mod, before, names):
        return None
    ok_after, _saw_after = _collect_direct_import_names(
        caller_path, callee.name, callee_mod, after, names
    )
    if not ok_after:
        return None
    if not _collect_barrel_names(caller_path, callee.name, callee_mod, after, names):
        return None
    callee_exists = callee_mod in after.imports or any(
        mod == callee_mod for mod, _p in after.modules
    )
    if not callee_exists:
        if tree is None or tree.root is None:
            return None
        if not _collect_deleted_module_import_aliases(tree.root, names):
            return None
    return frozenset(names)


def _callable_names_in_caller(
    site: CallSite,
    callee: Definition,
    held: dict[str, set[_Position]],
    before: Snapshot,
    after: Snapshot,
    tree: _WorkingTree | None,
) -> frozenset[str] | None:
    """Every identifier `site.caller` could have spelled a call to `callee` by,
    or None when the call could have gone through an untracked alias.

    A method runs under names it does not carry (`Widget(1)` calls
    `Widget.__init__`). A function taken as a value anywhere but this site can
    be called through what holds it (`h = helper; h(x)`). Across files, only
    explicitly bound imports (or Python module imports, which always spell the
    attribute name) have a complete spelling set; CJS whole-module `require()`,
    default imports, wildcard imports, and post-edit enclosing value aliases
    return None so their callers stay conservatively reported (#3246, #3889).
    """
    if callee.label != cs.NodeLabel.FUNCTION:
        return None
    if not (held.get(site.callee, set()) <= {(site.line, site.col)}):
        return None
    if callee.path == site.caller_path:
        return frozenset({callee.name})
    callee_mod = _module_of(site.callee)
    if not callee_mod:
        return None
    names = _imported_names_for_callee(
        site.caller_path, callee, callee_mod, before, after, tree
    )
    if names is None:
        return None
    caller = after.definitions.get(site.caller)
    if caller is None or caller.start_line < 1 or tree is None or tree.root is None:
        return None
    language = get_language_for_extension(Path(site.caller_path).suffix)
    spec = LANGUAGE_SPECS.get(language) if language else None
    func_types = frozenset(spec.function_node_types) if spec else frozenset()
    if _has_enclosing_scope_ref(tree.root, caller, names, func_types):
        return None
    return names


def _still_names(
    site: CallSite,
    names: frozenset[str],
    after: Snapshot,
    tree: _WorkingTree | None,
) -> bool:
    """Whether a re-parsed caller's new body still names any spelling in `names`.

    A callback replaced by a loop, a named function expression swapped for
    an arrow, a nested or cross-file helper inlined: the edit removed the
    callee and the caller's call to it together (issues #3246, #3889). Where
    the body cannot be read, the call is assumed to stand.
    """
    caller = after.definitions.get(site.caller)
    if tree is None or caller is None or caller.start_line < 1:
        return True
    body = "\n".join(tree.rows[caller.start_line - 1 : caller.end_line or None])
    return any(
        re.search(_NAMED.format(name=re.escape(name)), body) is not None
        for name in names
    )


# A name as a whole identifier: `$` is part of one in JavaScript.
_NAMED = r"(?<![\w$]){name}(?![\w$])"


def _gone_for_callers(
    before: Snapshot, gone: set[str], still: _AfterBindings
) -> Callable[[str], bool]:
    """Whether `qn` is gone and its own module no longer binds its name.

    A move that leaves `from new_home import name` behind, or a rename that
    keeps `old = new`, leaves every caller reaching the name through that
    module working, whether it imported the name, the module, or sits in
    the module itself (issue #3248). A method is reached through its class,
    which no module binding stands in for.
    """
    answers: dict[str, bool] = {}

    def fails(qn: str) -> bool:
        if qn not in gone:
            return False
        if qn not in answers:
            module, _sep, name = qn.rpartition(cs.SEPARATOR_DOT)
            answers[qn] = module in before.definitions or not still.binds(
                module, before.definitions[qn].path, name, for_callers=True
            )
        return answers[qn]

    return fails


def _caller_dropped_call(
    site: CallSite,
    callee: Definition,
    held: dict[str, set[_Position]],
    before: Snapshot,
    after: Snapshot,
    tree: _WorkingTree | None,
) -> bool:
    names = _callable_names_in_caller(site, callee, held, before, after, tree)
    return names is not None and not _still_names(site, names, after, tree)


def _caller_rebound_or_removed(
    site: CallSite,
    new_name: str | None,
    after: Snapshot,
    after_pairs: set[tuple[str, str]],
) -> bool:
    return (new_name is not None and (site.caller, new_name) in after_pairs) or (
        site.caller not in after.definitions
    )


def _dangling(
    before: Snapshot,
    after: Snapshot,
    symbols: SymbolDelta,
    repo_root: Path | None,
    still: _AfterBindings,
) -> list[DanglingCaller]:
    gone = set(symbols["removed"]) | {r["old"] for r in symbols["renamed"]}
    renamed_to = {r["old"]: r["new"] for r in symbols["renamed"]}
    after_pairs = {(site.caller, site.callee) for site in after.sites}
    held = _held(before.sites)
    # A caller reaching a gone name its module still binds keeps working.
    dangles = _gone_for_callers(before, gone, still)
    trees: dict[str, _WorkingTree | None] = {}
    out: list[DanglingCaller] = []
    seen: set[tuple[str, str, int | None, int | None]] = set()
    for site in before.sites:
        if not dangles(site.callee):
            continue
        new_name = renamed_to.get(site.callee)
        if site.caller_path in after.paths:
            tree = _working_tree(trees, repo_root, site.caller_path)
            if _caller_dropped_call(
                site, before.definitions[site.callee], held, before, after, tree
            ) or _caller_rebound_or_removed(site, new_name, after, after_pairs):
                continue
        key = (site.caller, site.callee, site.line, site.col)
        if key in seen:
            continue
        seen.add(key)
        dangling = DanglingCaller(
            caller=site.caller,
            path=site.caller_path,
            line=site.line,
            col=site.col,
            target=site.callee,
            renamed_to=new_name,
        )
        _move_to_working_tree(dangling, before, after, trees, repo_root)
        out.append(dangling)
    return sorted(
        out, key=lambda d: (d["path"], d["line"] or 0, d["col"] or 0, d["caller"])
    )


class _WorkingTree(NamedTuple):
    """A re-parsed caller's file as it is now."""

    rows: list[str]
    # None when the file's language has no grammar.
    root: Node | None


def _working_tree(
    trees: dict[str, _WorkingTree | None], repo_root: Path | None, path: str
) -> _WorkingTree | None:
    # Several dangling calls can share a caller's file: it is read once.
    if path not in trees:
        text = _read_source(repo_root, path) if repo_root else None
        trees[path] = (
            None
            if text is None
            else _WorkingTree(text.split("\n"), _syntax_root(path, text))
        )
    return trees[path]


def _syntax_root(path: str, text: str) -> Node | None:
    language = get_language_for_extension(Path(path).suffix)
    parser = load_parsers()[0].get(language) if language else None
    return parser.parse(text.encode(cs.ENCODING_UTF8)).root_node if parser else None


def _move_to_working_tree(
    dangling: DanglingCaller,
    before: Snapshot,
    after: Snapshot,
    trees: dict[str, _WorkingTree | None],
    repo_root: Path | None,
) -> None:
    """Report a re-parsed caller's dangling call where it is now.

    The site comes from the base graph, so it carried the base line: a
    deletion above the caller reported the call past the end of the file
    or at another function's line (issue #3171). A caller whose body the
    edit left alone moved as a whole, so its call moved by the same
    lines; one whose body changed keeps the base line, marked as such.
    The skeleton drops names, comments and blank lines, so swapping two
    calls or moving a comment past one leaves it equal: the shifted line
    is taken only when the working tree reads the call there. A caller
    this pass did not re-parse is left as it is.
    """
    if dangling["path"] not in after.paths:
        return
    old = before.definitions.get(dangling["caller"])
    new = after.definitions.get(dangling["caller"])
    if old is None or new is None or dangling["line"] is None:
        return
    line = dangling["line"] + new.start_line - old.start_line
    if (old.fingerprint, old.end_line - old.start_line) == (
        new.fingerprint,
        new.end_line - new.start_line,
    ) and _reads_call(
        _working_tree(trees, repo_root, dangling["path"]),
        line,
        dangling["col"],
        _call_name(before, dangling),
    ):
        dangling["line"] = line
        return
    dangling["line_from"] = cs.DANGLING_LINE_FROM_BASE


def _call_name(before: Snapshot, dangling: DanglingCaller) -> str | None:
    """The one name a dangling call is spelled by in its caller's file.

    What the file imports the target as (after `from util import helper as
    h` the call reads `h()`, and a `helper()` there calls something else),
    else the target's own name. None when the file imports it under two
    names: either then reads as the call, so `a()` trading lines with a
    `b()` that a parameter `b` shadows would leave the shifted line
    looking right (CodeRabbit, PR #3245).
    """
    aliases = {
        b.bound
        for b in before.bindings
        if b.importer_path == dangling["path"] and b.symbol == dangling["target"]
    }
    if aliases:
        return aliases.pop() if len(aliases) == 1 else None
    target = before.definitions.get(dangling["target"])
    return target.name if target else dangling["target"].rpartition(cs.SEPARATOR_DOT)[2]


def _reads_call(
    tree: _WorkingTree | None, line: int, col: int | None, name: str | None
) -> bool:
    """Whether the code at 1-based `line`, byte `col`, names `name` first.

    Plainly or through a qualifier: `helper(`, `self.helper(`,
    `util::helper(`, `new Helper(`. The skeleton sees neither a comment's
    text nor a string literal's, so a `# helper()` that traded lines with
    the call leaves it equal too: a name read inside one is no call.
    """
    if tree is None or name is None or col is None or not 0 < line <= len(tree.rows):
        return False
    row = tree.rows[line - 1]
    try:
        rest = row.encode(cs.ENCODING_UTF8)[col:].decode(cs.ENCODING_UTF8)
    except UnicodeDecodeError:
        return False
    pattern = cs.DANGLING_CALL_QUALIFIER_PATTERN + re.escape(name)
    if re.match(pattern + cs.DANGLING_CALL_NAME_END_PATTERN, rest) is None:
        return False
    return not _inside_text(tree.root, line - 1, col)


def _inside_text(root: Node | None, row: int, col: int) -> bool:
    """Whether 0-based (`row`, byte `col`) is in a comment's or a string's text.

    Without a grammar the line's text alone decides. An interpolated call
    (`f"{helper()}"`, `${helper()}`) starts at its own identifier, not at
    the string around it.
    """
    if root is None:
        return False
    node = root.descendant_for_point_range((row, col), (row, col))
    return node is not None and any(
        marker in node.type for marker in cs.DANGLING_CALL_TEXT_NODE_SUBSTRINGS
    )


# --- dangling importers ------------------------------------------------------


# What a module binds that the graph cannot show, read from its source
# (Python only): its `def`s, classes and assignments, a `try`/`if` branch
# included, and the names it takes by `from x import y`, which are only as
# good as `x`. `*` among the latter marks a wildcard import.
class _SourceNames(NamedTuple):
    own: frozenset[str]
    imported: frozenset[str]
    # What `from module import *` takes: the strings of its `__all__`, or
    # None for a module without one (every name not starting with `_`) or
    # with one built at run time, which `star_unknown` tells apart.
    star: frozenset[str] | None = None
    star_unknown: bool = False
    # Names only ever assigned a value no call can run on (`slug = None`):
    # importable, but a caller of the function they replace fails.
    inert: frozenset[str] = frozenset()
    # The (first, last) lines of each branch only type checkers read (an
    # `if TYPE_CHECKING:` body, the `else` of `if not TYPE_CHECKING:`),
    # whose imports bind nothing at run time.
    typing_only: tuple[tuple[int, int], ...] = ()


# The statement lists of a compound statement, walked as the module's own
# top level; every other field is an expression that may bind a name.
_PY_BLOCK_FIELDS = frozenset({"body", "orelse", "finalbody", "handlers", "cases"})

# Values that are never callable: a literal, an f-string, a display or a
# comprehension.
_PY_INERT_VALUES = (
    ast.Constant,
    ast.JoinedStr,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _stored_names(node: ast.AST) -> Iterator[str]:
    """The names an expression or target writes in the scope it runs in.

    A lambda's body and a comprehension's own variables are scopes of their
    own in Python 3, so `[helper for helper in items]` binds no module-level
    `helper` (Greptile, PR #2574); `:=` inside a comprehension still binds
    in the enclosing scope (PEP 572), and so does a `case` capture or a
    lambda's default values, which run where the lambda is made.
    """
    pending = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, ast.Name) and isinstance(current.ctx, ast.Store):
            yield current.id
        elif captured := _pattern_capture(current):
            yield captured
        pending.extend(_same_scope_children(current))


def _pattern_capture(node: ast.AST) -> str | None:
    if isinstance(node, ast.MatchAs | ast.MatchStar):
        return node.name
    return node.rest if isinstance(node, ast.MatchMapping) else None


def _same_scope_children(node: ast.AST) -> Iterator[ast.AST]:
    if isinstance(node, ast.Lambda):
        # `lambda x=(helper := keep): x` binds `helper` where it is made
        # (Greptile, PR #2574); a missing keyword-only default is None.
        defaults = (*node.args.defaults, *node.args.kw_defaults)
        yield from (default for default in defaults if default is not None)
        return
    for field, value in ast.iter_fields(node):
        if isinstance(node, ast.comprehension) and field == "target":
            continue
        for part in value if isinstance(value, list) else [value]:
            if isinstance(part, ast.AST):
                yield part


def _literal_strings(node: ast.AST | None) -> frozenset[str] | None:
    """The strings of a list or tuple display of string literals, else None."""
    if not isinstance(node, ast.List | ast.Tuple):
        return None
    strings = [
        e.value
        for e in node.elts
        if isinstance(e, ast.Constant) and isinstance(e.value, str)
    ]
    return frozenset(strings) if len(strings) == len(node.elts) else None


def _dunder_all_write(node: ast.AST) -> tuple[bool, frozenset[str] | None]:
    """Whether a statement writes `__all__`, and the names if they are literal.

    Assignment, `+=`, `.extend([...])` and `.append("...")` are read; anything
    else that writes it is a run-time value.
    """
    match node:
        case ast.Assign(targets=targets, value=value) if any(
            isinstance(t, ast.Name) and t.id == cs.PY_DUNDER_ALL for t in targets
        ):
            return True, _literal_strings(value)
        case (
            ast.AnnAssign(target=ast.Name(id=cs.PY_DUNDER_ALL), value=value)
            | ast.AugAssign(target=ast.Name(id=cs.PY_DUNDER_ALL), value=value)
        ):
            return True, _literal_strings(value)
        case ast.Expr(
            value=ast.Call(
                func=ast.Attribute(value=ast.Name(id=cs.PY_DUNDER_ALL), attr=method),
                args=[argument],
            )
        ) if method in (cs.PY_LIST_EXTEND, cs.PY_LIST_APPEND):
            if method == cs.PY_LIST_EXTEND:
                return True, _literal_strings(argument)
            return True, _literal_strings(ast.List(elts=[argument]))
    return False, None


def _names_bound_by(
    node: ast.AST, pending: list[ast.AST], flag: _TypeCheckingFlag
) -> Iterator[str]:
    """The names one top-level statement binds, other than by `from` import.

    The statement lists nested in it (an `if` body, a `try` handler) are
    queued on `pending`: they run at import time too.
    """
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        yield from _definition_bindings(node)
        return
    if (branches := _type_checking_branches(node, flag)) is not None:
        # One branch runs for type checkers only; the other runs instead.
        pending.extend(branches[1])
        return
    if isinstance(node, ast.Import):
        for alias in node.names:
            yield alias.asname or alias.name.partition(cs.SEPARATOR_DOT)[0]
        return
    yield from _field_bindings(node, pending)


def _field_bindings(node: ast.AST, pending: list[ast.AST]) -> Iterator[str]:
    """What a statement's own expressions bind; its statement lists are queued."""
    for field, value in ast.iter_fields(node):
        if field in _PY_BLOCK_FIELDS:
            pending.extend(value)
            continue
        for part in value if isinstance(value, list) else [value]:
            if isinstance(part, ast.AST):
                yield from _stored_names(part)


def _definition_bindings(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> Iterator[str]:
    """The names a `def` or `class` statement binds where it runs.

    Its own name, and any `:=` in what it evaluates there: its decorators,
    and a function's default values or a class's bases and keywords, so
    `def f(x=(helper := keep))` binds `helper` in the module, as a lambda's
    defaults do. The body and the parameters are scopes of their own.
    Annotations are left out: under `from __future__ import annotations`,
    and from Python 3.14 on, they are not evaluated there.
    """
    yield node.name
    if isinstance(node, ast.ClassDef):
        keywords = [keyword.value for keyword in node.keywords]
        evaluated = [*node.decorator_list, *node.bases, *keywords]
    else:
        kw_defaults = [d for d in node.args.kw_defaults if d is not None]
        evaluated = [*node.decorator_list, *node.args.defaults, *kw_defaults]
    for part in evaluated:
        yield from _stored_names(part)


def _python_top_level_names(text: str) -> _SourceNames | None:
    """The names a Python module binds at import time, or None if unparsable."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    own: set[str] = set()
    imported: set[str] = set()
    inert: set[str] = set()
    live: set[str] = set()
    typing_only: list[tuple[int, int]] = []
    flag = _type_checking_flag(tree)
    pending: list[ast.AST] = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.ImportFrom):
            imported.update(alias.asname or alias.name for alias in node.names)
            continue
        if (span := _typing_only_span(node, flag)) is not None:
            typing_only.append(span)
        bound = set(_names_bound_by(node, pending, flag))
        assigned_inert = _inert_targets(node)
        own.update(bound)
        inert.update(assigned_inert)
        live.update(bound - assigned_inert)
    star, star_unknown = _star_names(tree.body)
    return _SourceNames(
        own=frozenset(own),
        imported=frozenset(imported),
        star=star,
        star_unknown=star_unknown,
        inert=frozenset(inert - live - imported),
        typing_only=tuple(typing_only),
    )


_PY_TYPING_MODULES = frozenset({"typing", "typing_extensions"})


class _TypeCheckingFlag(NamedTuple):
    """How a module binds the names a `TYPE_CHECKING` guard reads.

    `rebound_at`: the earliest (line, column) from which a bare
    `TYPE_CHECKING` may be the module's own value rather than typing's
    constant or `False`, or None if it never is (no binding is taken at its
    word). A guard before that point reads typing's false flag at import
    time. `typing_modules`: the names `typing` is imported under, so
    `t.TYPE_CHECKING` counts and another module's `settings.TYPE_CHECKING`
    does not. Mirrors `import_processor._is_type_checking_test`.
    """

    rebound_at: tuple[int, int] | None
    typing_modules: frozenset[str]

    def bare_is_typing(self, guard: ast.stmt) -> bool:
        """Whether a bare `TYPE_CHECKING` read by `guard` is false at import time."""
        return self.rebound_at is None or self.rebound_at > (
            guard.lineno,
            guard.col_offset,
        )


def _type_checking_flag(tree: ast.Module) -> _TypeCheckingFlag:
    """What a module's `TYPE_CHECKING` guards read (issue #3675)."""
    rebound: list[tuple[int, int]] = []
    typing_modules = set(_PY_TYPING_MODULES)
    for node, at in _module_scope_nodes(tree):
        match node:
            case ast.Import(names=names):
                for alias in names:
                    if alias.name in _PY_TYPING_MODULES and alias.asname:
                        typing_modules.add(alias.asname)
                    if alias.asname == cs.PY_TYPE_CHECKING:
                        rebound.append(at)
            case ast.ImportFrom(module=module, names=names):
                for alias in names:
                    if (alias.asname or alias.name) != cs.PY_TYPE_CHECKING:
                        continue
                    if (
                        module not in _PY_TYPING_MODULES
                        or alias.name != cs.PY_TYPE_CHECKING
                    ):
                        rebound.append(at)
            case ast.Assign(targets=targets, value=value):
                if any(
                    isinstance(t, ast.Name) and t.id == cs.PY_TYPE_CHECKING
                    for t in targets
                ) and not _is_false(value):
                    rebound.append(at)
            case ast.AnnAssign(target=ast.Name(id=cs.PY_TYPE_CHECKING), value=value):
                # `TYPE_CHECKING: bool` alone only annotates: it binds nothing.
                if value is not None and not _is_false(value):
                    rebound.append(at)
            case (
                ast.AugAssign(target=ast.Name(id=cs.PY_TYPE_CHECKING))
                | ast.NamedExpr(target=ast.Name(id=cs.PY_TYPE_CHECKING))
            ):
                rebound.append(at)
    return _TypeCheckingFlag(min(rebound, default=None), frozenset(typing_modules))


def _module_scope_nodes(
    tree: ast.Module,
) -> Iterator[tuple[ast.AST, tuple[int, int]]]:
    """The nodes that bind names in the module's own namespace, each with
    the position from which its binding can be seen.

    Descends into `if`, `try`, `with` and loops, not into `def`, `class` or
    `lambda` bodies: a `TYPE_CHECKING = True` there binds a local name and
    leaves the module's guard false at import time. A binding inside a
    module-level loop can be seen from the start of that loop: the next pass
    runs the guards above it again.
    """
    pending: list[tuple[ast.AST, tuple[int, int] | None]] = [
        (node, None) for node in tree.body
    ]
    while pending:
        node, loop_at = pending.pop()
        here = (getattr(node, "lineno", 0), getattr(node, "col_offset", 0))
        yield node, loop_at or here
        if isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda
        ):
            continue
        if loop_at is None and isinstance(node, ast.For | ast.AsyncFor | ast.While):
            loop_at = here
        pending.extend((child, loop_at) for child in ast.iter_child_nodes(node))


def _is_false(value: ast.expr | None) -> bool:
    return isinstance(value, ast.Constant) and value.value is False


def _is_type_checking(test: ast.expr, flag: _TypeCheckingFlag, guard: ast.stmt) -> bool:
    """`typing.TYPE_CHECKING` under any name, true for type checkers only.

    A module's own `TYPE_CHECKING = True` runs the guarded branch at import
    time, so it is no such flag.
    """
    match test:
        case ast.Name(id=cs.PY_TYPE_CHECKING):
            return flag.bare_is_typing(guard)
        case ast.Attribute(value=ast.Name(id=head), attr=cs.PY_TYPE_CHECKING):
            return head in flag.typing_modules
    return False


def _type_checking_branches(
    node: ast.AST, flag: _TypeCheckingFlag
) -> tuple[list[ast.stmt], list[ast.stmt]] | None:
    """(The branch only type checkers read, the one that runs) of a guard.

    `if TYPE_CHECKING:` runs its `else`; `if not TYPE_CHECKING:` runs its
    body, and its `else` is the branch type checkers read. Any other
    statement is no such guard.
    """
    if not isinstance(node, ast.If):
        return None
    if _is_type_checking(node.test, flag, node):
        return node.body, node.orelse
    match node.test:
        case ast.UnaryOp(op=ast.Not(), operand=operand) if _is_type_checking(
            operand, flag, node
        ):
            return node.orelse, node.body
    return None


def _typing_only_span(node: ast.AST, flag: _TypeCheckingFlag) -> tuple[int, int] | None:
    """The (first, last) lines of the branch of a guard that never runs."""
    branches = _type_checking_branches(node, flag)
    if branches is None or not branches[0]:
        return None
    first, last = branches[0][0], branches[0][-1]
    return first.lineno, last.end_lineno or last.lineno


def _inert_targets(node: ast.AST) -> frozenset[str]:
    """The names `name = <literal>` binds to a value no call can run on."""
    match node:
        case ast.Assign(targets=targets, value=value) if isinstance(
            value, _PY_INERT_VALUES
        ) and all(isinstance(target, ast.Name) for target in targets):
            return frozenset(
                target.id for target in targets if isinstance(target, ast.Name)
            )
        case ast.AnnAssign(target=ast.Name(id=name), value=value) if isinstance(
            value, _PY_INERT_VALUES
        ):
            return frozenset({name})
    return frozenset()


def _in_source_order(
    statements: Iterable[ast.AST], in_branch: bool = False
) -> Iterator[tuple[ast.AST, bool]]:
    """Each statement that runs at import time, in source order.

    The flag says whether it sits in a statement list nested in another (an
    `if` or loop body, a `try` handler), which may not run; a `def` or
    `class` body is not import-time module code and is not entered.
    """
    for node in statements:
        yield node, in_branch
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        for field, value in ast.iter_fields(node):
            if field in _PY_BLOCK_FIELDS:
                yield from _in_source_order(value, True)


def _star_names(
    statements: list[ast.stmt],
) -> tuple[frozenset[str] | None, bool]:
    """The `star` and `star_unknown` of `_SourceNames`, from `__all__` writes.

    Read in source order: an assignment at the top level replaces every
    write before it (Greptile, PR #2574), while one in a branch may not run,
    so the names it lists join the earlier ones -- a name any write that may
    survive lists may be in the final `__all__`, and only the rest are out.
    """
    star: set[str] | None = None
    unknown = False
    for node, in_branch in _in_source_order(statements):
        writes_all, listed = _dunder_all_write(node)
        if not writes_all:
            continue
        if not in_branch and _replaces_dunder_all(node):
            star, unknown = set(), False
        star = (star or set()) | (listed or set())
        unknown |= listed is None
    return (None if star is None else frozenset(star)), unknown


def _replaces_dunder_all(node: ast.AST) -> bool:
    """Whether a statement that writes `__all__` rebinds it to a new value."""
    return isinstance(node, ast.Assign) or (
        isinstance(node, ast.AnnAssign) and node.value is not None
    )


def _star_takes(names: _SourceNames | None, name: str) -> bool:
    """Whether `from module import *` binds `name`, by the module's source.

    Its `__all__` when it has one, else every name not starting with `_`
    (Greptile, PR #2574). A module that is not Python, cannot be read or
    builds `__all__` at run time sets no limit that can be checked.
    """
    if names is None or names.star_unknown:
        return True
    if names.star is None:
        return not name.startswith(cs.PY_PRIVATE_PREFIX)
    return name in names.star


# A module the edit left alone is read on demand: the definitions the graph
# records in its file, and that file's own by-name imports.
_ModuleLoader = Callable[[str], tuple[frozenset[str], tuple[ImportBinding, ...]]]


def _module_loader(fetch_all: QueryFn, params: PropertyDict) -> _ModuleLoader:
    def load(path: str) -> tuple[frozenset[str], tuple[ImportBinding, ...]]:
        scoped: PropertyDict = {**params, cs.CYPHER_PARAM_PATHS: [path]}
        definitions = frozenset(
            qn
            for row in fetch_all(cq.CYPHER_DELTA_DEFINITIONS, scoped)
            if (qn := _definition(row).qualified_name)
        )
        bindings = tuple(
            binding
            for binding in _named_import_bindings(fetch_all, scoped)
            if binding.importer_path == path
        )
        return definitions, bindings

    return load


class _AfterBindings:
    """Which names the modules of the project still bind after the edit.

    The after-snapshot holds the touched files only; a module the edit left
    alone is read through `load` the first time a re-export leads into it.
    """

    def __init__(
        self,
        after: Snapshot,
        gone: set[str],
        load: _ModuleLoader,
        repo_root: Path | None,
    ) -> None:
        self._gone = gone
        self._load = load
        self._repo_root = repo_root
        defined: dict[str, set[str]] = {path: set() for path in after.paths}
        for qn, definition in after.definitions.items():
            if definition.path in defined:
                defined[definition.path].add(qn)
        self._definitions = {path: frozenset(qns) for path, qns in defined.items()}
        self._bindings: dict[str, tuple[ImportBinding, ...]] = {
            path: tuple(b for b in after.bindings if b.importer_path == path)
            for path in after.paths
        }
        self._sources: dict[str, str | None] = {}
        self._names: dict[str, _SourceNames | None] = {}
        self._exports: dict[str, _JsExports] = {}

    def source(self, path: str) -> str | None:
        if path not in self._sources:
            self._sources[path] = (
                _python_source(self._repo_root, path) if self._repo_root else None
            )
        return self._sources[path]

    def _source_names(self, path: str) -> _SourceNames | None:
        if path not in self._names:
            text = self.source(path)
            self._names[path] = None if text is None else _python_top_level_names(text)
        return self._names[path]

    def _facts(self, path: str) -> tuple[frozenset[str], tuple[ImportBinding, ...]]:
        if path not in self._definitions:
            self._definitions[path], self._bindings[path] = self._load(path)
        return self._definitions[path], self._bindings[path]

    def binds(
        self,
        module: str,
        path: str,
        name: str,
        seen: frozenset[tuple[str, str]] = frozenset(),
        *,
        for_callers: bool = False,
    ) -> bool:
        """Whether `module` (in file `path`) still binds `name` to something.

        Its own definition counts, and so does an import of the name that
        still resolves: after a move, `from app.util import helper` left in
        `app.core` keeps every `from app.core import helper` working, while
        `from app.empty import helper` keeps nothing when `app.empty` has no
        `helper`. A chain of re-exports is followed, into modules the edit
        left alone too; a cycle in it binds nothing. An import under `if
        TYPE_CHECKING:`, or in the `else` of `if not TYPE_CHECKING:`, never
        runs, so it binds nothing.

        `for_callers` asks for a binding a call from another module still
        works through: a name only assigned a literal (`helper = None`)
        cannot be called, and a JS/TS module shares a name, declared or
        imported, only by exporting it.
        """
        if (module, name) in seen:
            return False
        seen = seen | {(module, name)}
        qn = f"{module}{cs.SEPARATOR_DOT}{name}"
        if not path:
            # Outside the project (`from os.path import join as helper`):
            # nothing to check the name against, so the import is taken
            # at its word unless it names a symbol the edit removed.
            return qn not in self._gone
        bindings = self._facts(path)[1]
        names = self._source_names(path)
        if self._defines(path, qn, name, names, for_callers):
            return True
        own = [
            binding
            for binding in bindings
            if binding.importer == module and not _typing_only(names, binding.line)
        ]
        shared = [b for b in own if not for_callers or self._shares(b)]
        if any(self._resolves(binding, name, seen, for_callers) for binding in shared):
            return True
        if self._exports_locally(module, path, name, own, seen, for_callers):
            return True
        return names is not None and _unfollowed_import(names, name, shared)

    def _defines(
        self,
        path: str,
        qn: str,
        name: str,
        names: _SourceNames | None,
        for_callers: bool,
    ) -> bool:
        """Whether the module at `path` binds `name` by a definition of its own.

        A Python module's source says which of its definitions run: the
        graph also holds a `def` under `if TYPE_CHECKING:`, which binds
        nothing at run time. An ES module shares a declaration with a caller
        elsewhere only by exporting it, which `_exports_locally` reads; a
        CommonJS one publishes through `module.exports`, taken at its word.
        """
        if names is not None:
            return _binds_itself(names, name, for_callers)
        if qn not in self._facts(path)[0]:
            return False
        return (
            not for_callers
            or _language(path) not in cs.JS_TS_LANGUAGES
            or self._js_exports(path).commonjs
        )

    def _resolves(
        self,
        binding: ImportBinding,
        name: str,
        seen: frozenset[tuple[str, str]],
        for_callers: bool,
    ) -> bool:
        if binding.imported_name == cs.IMPORTED_NAME_WILDCARD:
            return _star_takes(
                self._source_names(binding.module_path), name
            ) and self.binds(
                binding.module,
                binding.module_path,
                name,
                seen,
                for_callers=for_callers,
            )
        return binding.bound == name and (
            _imports_the_module_itself(binding, self._gone)
            or self.binds(
                binding.module,
                binding.module_path,
                binding.imported_name,
                seen,
                for_callers=for_callers,
            )
        )

    def _shares(self, binding: ImportBinding) -> bool:
        """Whether another module can reach the name an import binds here.

        Any module-level name of a Python module can be imported. A JS/TS
        module shares only what it exports: `export { slug } from "./text"`
        shares `slug`, `import { slug } from "./text"` keeps it to itself
        unless an `export { slug }` names it (`_exports_locally`), and a
        type-only export (`export type { slug }`) is erased from the emitted
        JavaScript. Another language's import is not taken to re-export
        anything.
        """
        language = _language(binding.importer_path)
        if language == cs.SupportedLanguage.PYTHON:
            return True
        if language not in cs.JS_TS_LANGUAGES:
            return False
        return self._js_exports(binding.importer_path).exports(binding)

    def _exports_locally(
        self,
        module: str,
        path: str,
        name: str,
        bindings: list[ImportBinding],
        seen: frozenset[tuple[str, str]],
        for_callers: bool,
    ) -> bool:
        """Whether a JS/TS module exports a binding of its own as `name`.

        `export function name`, `export default name` (as `default`) and a
        clause without `from` export one: its declaration, or a name it
        imports, so `import { slug } from "./text"; export { slug };` shares
        `slug` as `export { slug } from "./text"` does, and `export { s as
        slug }` shares the `s` it imports under that name. The graph records
        no edge for such an export. An `import type { slug }` binds no value
        for it to export. Any other `export default` value (`export default
        class { }`, an arrow, `new Slugger()`) is the module's own `default`,
        though a literal serves no caller.
        """
        exports = self._js_exports(path)
        local = exports.local.get(name)
        if local is None:
            return False
        if local == cs.JS_DEFAULT_EXPORT_NAME:
            return not (for_callers and name in exports.inert)
        return self._js_local_value(
            module, path, local, bindings, seen, for_callers, frozenset()
        )

    def _js_local_value(
        self,
        module: str,
        path: str,
        local: str,
        bindings: list[ImportBinding],
        seen: frozenset[tuple[str, str]],
        for_callers: bool,
        followed: frozenset[str],
    ) -> bool:
        """Whether the module's binding `local` holds a value: a definition,
        a name it imports, a top-level alias of one, or a global."""
        exports = self._js_exports(path)
        if f"{module}{cs.SEPARATOR_DOT}{local}" in self._facts(path)[0]:
            return True
        # `import * as ns` binds a module object, never one of its names.
        if any(
            binding.imported_name != cs.IMPORTED_NAME_WILDCARD
            and not exports.erased(binding)
            and self._resolves(binding, local, seen, for_callers)
            for binding in bindings
        ):
            return True
        # `const slug = String;` holds what the name it is bound to holds
        # (Greptile review on PR #3312); a cycle of aliases holds nothing.
        if (target := exports.aliases.get(local)) is not None:
            return target not in followed and self._js_local_value(
                module,
                path,
                target,
                bindings,
                seen,
                for_callers,
                followed | {local},
            )
        # A global no import or declaration of the module shadows (`export
        # default String;`) is there to export whatever the edit did, though
        # a namespace object (`JSON`, `Math`) serves no caller (Greptile
        # reviews on PR #3312).
        if (
            local not in cs.JS_GLOBAL_VALUE_NAMES
            or local in exports.declared
            or any(binding.bound == local for binding in bindings)
        ):
            return False
        return not (for_callers and local in cs.JS_GLOBAL_NAMESPACE_NAMES)

    def _js_exports(self, path: str) -> _JsExports:
        if path not in self._exports:
            language = _language(path)
            text = None
            if language in cs.JS_TS_LANGUAGES and self._repo_root is not None:
                text = _read_source(self._repo_root, path)
            self._exports[path] = (
                _JsExports()
                if text is None or language is None
                else _js_exports(text, language)
            )
        return self._exports[path]


# A module-level `__getattr__` (PEP 562) can answer for any name.
_PY_MODULE_GETATTR = "__getattr__"


def _binds_itself(names: _SourceNames, name: str, for_callers: bool = False) -> bool:
    if _PY_MODULE_GETATTR in names.own:
        return True
    return name in names.own and not (for_callers and name in names.inert)


def _typing_only(names: _SourceNames | None, line: int | None) -> bool:
    """Whether a statement at `line` sits in an `if TYPE_CHECKING:` body."""
    return (
        names is not None
        and line is not None
        and any(first <= line <= last for first, last in names.typing_only)
    )


class _JsExports(NamedTuple):
    """What a JS/TS module's top-level import and export statements share.

    Statements are keyed by the (1-based line, byte column) they start at,
    where the graph puts the IMPORTS edge of each name they bind.
    """

    # Where each export statement starts that exports a value, not a type.
    starts: frozenset[tuple[int, int]] = frozenset()
    # (line, col, None) for a type-only statement (`export type { T }`,
    # `import type { T }`), (line, col, name) for a type-only specifier
    # (`export { type T }`) binding `name`: TypeScript erases both.
    type_only: frozenset[tuple[int, int, str | None]] = frozenset()
    # `{exported: local}` for each value the module exports of its own:
    # `export { local as exported }` without `from` (a clause with `from` is
    # an IMPORTS edge in the graph), `export function local`, and `export
    # default local` as `default`. A default no local name holds maps
    # `default` to itself, which no identifier can be.
    local: dict[str, str] = {}
    # The exported names bound to a literal (`export default { ... }`).
    inert: frozenset[str] = frozenset()
    # Whether the module publishes through `module.exports` alone.
    commonjs: bool = False
    # The names the module's own top-level declarations bind, exported or
    # not: one of them is no global (`const JSON = String`).
    declared: frozenset[str] = frozenset()
    # `{alias: name}` for each top-level `const alias = name` (under its
    # wrappers) taken once the name holds its value: the alias holds what
    # the name holds.
    aliases: dict[str, str] = {}

    def erased(self, binding: ImportBinding) -> bool:
        if binding.line is None or binding.col is None:
            return False
        at = (binding.line, binding.col)
        return (*at, None) in self.type_only or (*at, binding.bound) in self.type_only

    def exports(self, binding: ImportBinding) -> bool:
        return (binding.line, binding.col) in self.starts and not self.erased(binding)


def _js_exports(text: str, language: cs.SupportedLanguage) -> _JsExports:
    """Read a JS/TS module's top-level statements for what they export."""
    # Local import: `codebase_rag.parsers` stays out of the CLI's startup.
    from .parsers.js_ts.commonjs_exports import is_commonjs_module

    parser = load_parsers()[0].get(language)
    if parser is None:
        return _JsExports()
    root = parser.parse(text.encode(cs.ENCODING_UTF8)).root_node
    starts: set[tuple[int, int]] = set()
    type_only: set[tuple[int, int, str | None]] = set()
    local: dict[str, str] = {}
    inert: set[str] = set()
    declared: set[str] = set()
    aliases = _JsAliases()
    for statement in root.children:
        aliases.read(statement, declared)
        declared.update(_js_declared_names(statement))
        if statement.type not in (cs.TS_EXPORT_STATEMENT, cs.TS_IMPORT_STATEMENT):
            continue
        at = (statement.start_point[0] + 1, statement.start_point[1])
        if _has_type_token(statement):
            type_only.add((*at, None))
            continue
        if statement.type == cs.TS_EXPORT_STATEMENT:
            starts.add(at)
            local.update(_js_declared_exports(statement))
            inert.update(_js_literal_exports(statement))
        # Only an `export { ... }` without `from` shares the module's own
        # bindings: an import, like a re-export, always names its source.
        shares_own = statement.child_by_field_name(cs.FIELD_SOURCE) is None
        for name, bound, erased in _js_specifiers(statement):
            if erased:
                type_only.add((*at, bound))
            elif shares_own:
                local[bound] = name
    return _JsExports(
        starts=frozenset(starts),
        type_only=frozenset(type_only),
        local=local,
        inert=frozenset(inert),
        commonjs=is_commonjs_module(root),
        declared=frozenset(declared),
        aliases=aliases.held(declared),
    )


class _JsAliases:
    """The top-level `const alias = name` statements of a module, read in
    order, and what tells whether each alias holds what its name holds."""

    def __init__(self) -> None:
        # `{alias: name}` for every alias read.
        self.names: dict[str, str] = {}
        # Aliases taken before the module declared their name.
        self.early: set[str] = set()
        # Names a function declaration binds before the module runs.
        self.hoisted: set[str] = set()
        # Names an earlier statement writes, and the aliases taken of one:
        # the alias may hold what the write left (Greptile review on PR
        # #3312).
        self.written: set[str] = set()
        self.overwritten: set[str] = set()

    def read(self, statement: Node, declared: set[str]) -> None:
        """Read one top-level statement; `declared` holds the names the
        statements before it declare."""
        for alias, name, settled in _js_aliases(statement, declared):
            self.names[alias] = name
            if not settled:
                self.early.add(alias)
            if name in self.written:
                self.overwritten.add(alias)
        self.hoisted.update(_js_hoisted_names(statement))
        self.written.update(_js_written_names(statement))

    def held(self, declared: set[str]) -> dict[str, str]:
        """The aliases that hold what their name holds. One taken before a
        name the module declares later holds `undefined`, or throws
        (Greptile review on PR #3312); a name it never declares is a global
        or an import, and one a function declaration binds is hoisted, both
        there from the start."""
        return {
            alias: name
            for alias, name in self.names.items()
            if alias not in self.overwritten
            and (
                alias not in self.early or name not in declared or name in self.hoisted
            )
        }


_JS_VALUE_DECLARATIONS = frozenset(
    {
        cs.TS_LEXICAL_DECLARATION,
        cs.TS_VARIABLE_DECLARATION,
        cs.TS_FUNCTION_DECLARATION,
        cs.TS_GENERATOR_FUNCTION_DECLARATION,
        cs.TS_CLASS_DECLARATION,
    }
)

_JS_HOISTED_DECLARATIONS = frozenset(
    {cs.TS_FUNCTION_DECLARATION, cs.TS_GENERATOR_FUNCTION_DECLARATION}
)


def _js_aliases(statement: Node, declared: set[str]) -> Iterator[tuple[str, str, bool]]:
    """(alias, name, settled) for each declarator of a top-level `const
    alias = name`, through `export` and the value's wrappers: settled when
    `declared` or an earlier declarator of the statement already binds
    `name`. A `let` or `var` alias may be written again (Greptile review on
    PR #3312), so only a `const` holds its first value."""
    if statement.type == cs.TS_EXPORT_STATEMENT:
        statement = statement.child_by_field_name(cs.FIELD_DECLARATION) or statement
    kind = statement.child_by_field_name(cs.FIELD_KIND)
    if (
        statement.type != cs.TS_LEXICAL_DECLARATION
        or kind is None
        or kind.type != cs.JS_CONST_KEYWORD
    ):
        return
    bound = set(declared)
    for declarator in statement.named_children:
        target = declarator.child_by_field_name(cs.FIELD_NAME)
        if (
            declarator.type != cs.TS_VARIABLE_DECLARATOR
            or target is None
            or target.type != cs.TS_IDENTIFIER
        ):
            continue
        value = declarator.child_by_field_name(cs.FIELD_VALUE)
        if value is not None and (value := _js_unwrapped(value)).type == (
            cs.TS_IDENTIFIER
        ):
            name = _node_text(value)
            yield _node_text(target), name, name in bound
        bound.add(_node_text(target))


_JS_WRITES = frozenset(
    {cs.TS_JS_ASSIGNMENT_EXPRESSION, cs.TS_JS_AUGMENTED_ASSIGNMENT_EXPRESSION}
)


def _js_written_names(statement: Node) -> Iterator[str]:
    """The names a statement assigns or updates (`impl = null`, `impl++`)
    as the module runs it. A function's body runs only when called, so its
    writes count only in a function called where it is defined (`(() => {
    ... })()`); a class's static block runs with the class. `impl = impl`
    leaves the name holding what it held (Greptile review on PR #3312)."""
    pending = [statement]
    while pending:
        node = pending.pop()
        if node.type in cs.JS_TS_FUNCTION_NODES:
            continue
        if (name := _js_written_name(node)) is not None:
            yield name
        if node.type == cs.TS_CALL_EXPRESSION:
            pending.extend(_js_called_body(node))
        pending.extend(node.named_children)


def _js_written_name(node: Node) -> str | None:
    """The name an assignment or an update writes, unless it assigns the
    name to itself."""
    if node.type in _JS_WRITES:
        target = node.child_by_field_name(cs.FIELD_LEFT)
    elif node.type == cs.TS_JS_UPDATE_EXPRESSION:
        target = node.child_by_field_name(cs.TS_FIELD_ARGUMENT)
    else:
        return None
    if target is None or (target := _js_unwrapped(target)).type != cs.TS_IDENTIFIER:
        return None
    name = _node_text(target)
    value = node.child_by_field_name(cs.FIELD_RIGHT)
    if (
        node.type == cs.TS_JS_ASSIGNMENT_EXPRESSION
        and value is not None
        and (value := _js_unwrapped(value)).type == cs.TS_IDENTIFIER
        and _node_text(value) == name
    ):
        return None
    return name


def _js_called_body(call: Node) -> Iterator[Node]:
    """The body of the function a call defines and runs at once."""
    function = call.child_by_field_name(cs.FIELD_FUNCTION)
    if function is not None and (function := _js_unwrapped(function)).type in (
        cs.JS_TS_FUNCTION_NODES
    ):
        body = function.child_by_field_name(cs.FIELD_BODY)
        if body is not None:
            yield body


def _js_hoisted_names(statement: Node) -> Iterator[str]:
    """The name a top-level function declaration binds, through `export`:
    JavaScript initializes it before the module runs, unlike a `let`,
    `const` or `class` name, which holds nothing until its statement runs,
    or a `var`, which holds `undefined` (Greptile review on PR #3312)."""
    if statement.type == cs.TS_EXPORT_STATEMENT:
        statement = statement.child_by_field_name(cs.FIELD_DECLARATION) or statement
    if statement.type in _JS_HOISTED_DECLARATIONS:
        yield from _js_value_names(statement)


def _js_declared_names(statement: Node) -> Iterator[str]:
    """The names a top-level statement declares, through `export`."""
    if statement.type == cs.TS_EXPORT_STATEMENT:
        declaration = statement.child_by_field_name(cs.FIELD_DECLARATION)
        if declaration is None:
            return
        statement = declaration
    if statement.type in _JS_VALUE_DECLARATIONS:
        yield from _js_value_names(statement)


def _js_specifiers(statement: Node) -> Iterator[tuple[str, str, bool]]:
    """(name, name bound, type-only) for each `{ ... }` specifier of a statement.

    A comment between the braces has no name and is skipped.
    """
    for specifier in _js_specifier_nodes(statement):
        name = _field_text(specifier, cs.FIELD_NAME)
        if name:
            bound = _field_text(specifier, cs.FIELD_ALIAS) or name
            yield name, bound, _has_type_token(specifier)


def _js_specifier_nodes(statement: Node) -> Iterator[Node]:
    for child in statement.named_children:
        if child.type == cs.TS_EXPORT_CLAUSE:
            yield from child.named_children
        elif child.type == cs.TS_IMPORT_CLAUSE:
            for part in child.named_children:
                if part.type == cs.TS_NAMED_IMPORTS:
                    yield from part.named_children


def _js_declared_exports(statement: Node) -> Iterator[tuple[str, str]]:
    """(exported, local) for each value an export statement declares.

    `export function slug` exports `slug`. Every `export default` exports
    `default`: `export default function slug` and `export default slug;` as
    the local `slug`, any other value as `default` itself. A type
    (`interface`, `type`) or an ambient declaration (`declare function`)
    exports no value.
    """
    declaration = statement.child_by_field_name(cs.FIELD_DECLARATION)
    if declaration is None:
        yield from _js_default_value_export(statement)
        return
    if declaration.type in _TS_DECLARATIONS_WITHOUT_VALUES:
        return
    names = _js_value_names(declaration)
    if not _js_is_default(statement):
        yield from ((local, local) for local in names)
        return
    yield cs.JS_DEFAULT_EXPORT_NAME, next(names, cs.JS_DEFAULT_EXPORT_NAME)


def _js_default_value_export(statement: Node) -> Iterator[tuple[str, str]]:
    """`default` for `export default <expression>`, with the local it names.

    Under its wrappers (`(slug as Fn)`), an identifier names a binding of
    the module; any other value is the module's own, held by `default` only.
    """
    value = _js_default_value(statement)
    if value is None:
        return
    is_name = value.type == cs.TS_IDENTIFIER
    yield (
        cs.JS_DEFAULT_EXPORT_NAME,
        (_node_text(value) if is_name else cs.JS_DEFAULT_EXPORT_NAME),
    )


def _js_literal_exports(statement: Node) -> Iterator[str]:
    """`default`, when `export default` takes a value no call can run on."""
    value = _js_default_value(statement)
    if value is not None and _js_is_inert(value):
        yield cs.JS_DEFAULT_EXPORT_NAME


def _js_default_value(statement: Node) -> Node | None:
    """The value `export default <expression>` exports, under its wrappers."""
    value = statement.child_by_field_name(cs.FIELD_VALUE)
    if value is None or not _js_is_default(statement):
        return None
    return _js_unwrapped(value)


def _js_unwrapped(node: Node) -> Node:
    """The operand an expression evaluates to, through every wrapper.

    `(x)`, `x as T`, `x satisfies T`, `x!` and `f<T>` evaluate to their
    first operand; `<T>x`, `(a, x)` and `y = x` to their last.
    """
    while (index := cs.JS_VALUE_WRAPPER_OPERAND.get(node.type)) is not None:
        # A comment between the parentheses is a node of its own.
        operands = [c for c in node.named_children if c.type != cs.TS_COMMENT]
        if not operands:
            break
        node = operands[index]
    return node


def _js_is_inert(node: Node) -> bool:
    """Whether a value is a literal or a primitive, which no call runs on.

    A unary or update operator always yields a primitive (`-1`, `void 0`),
    as does a binary one but `&&`, `||` and `??`, which yield an operand.
    Any other value (a conditional, an `await`) may be callable, so it is
    taken as exported, as an unresolved binding is elsewhere in this check.
    """
    if node.type in cs.JS_INERT_VALUE_TYPES:
        return True
    operator = node.child_by_field_name(cs.FIELD_OPERATOR)
    return (
        node.type == cs.TS_BINARY_EXPRESSION
        and operator is not None
        and operator.type not in cs.JS_OPERAND_OPERATORS
    )


def _js_is_default(statement: Node) -> bool:
    return any(child.type == cs.TS_EXPORT_DEFAULT for child in statement.children)


def _js_value_names(node: Node) -> Iterator[str]:
    """The names a declaration, or an identifier, binds at run time."""
    if node.type == cs.TS_IDENTIFIER:
        yield _node_text(node)
        return
    if name := _field_text(node, cs.FIELD_NAME):
        yield name
        return
    # `export const slug = ..., other = ...`: one name per declarator.
    for declarator in node.named_children:
        target = declarator.child_by_field_name(cs.FIELD_NAME)
        if (
            declarator.type == cs.TS_VARIABLE_DECLARATOR
            and target is not None
            and target.type == cs.TS_IDENTIFIER
        ):
            yield _node_text(target)


_TS_DECLARATIONS_WITHOUT_VALUES = cs.TS_TYPE_ONLY_EXPORT_DECLARATIONS | {
    cs.TS_AMBIENT_DECLARATION
}


def _has_type_token(node: Node) -> bool:
    """Whether `node` carries TypeScript's `type` modifier as its own child."""
    return any(child.type == cs.TS_TYPE_ONLY_TOKEN for child in node.children)


def _field_text(node: Node, field: str) -> str:
    """The text of `node`'s `field` child, empty when it has none."""
    child = node.child_by_field_name(field)
    return _node_text(child) if child is not None else ""


def _unfollowed_import(
    names: _SourceNames, name: str, bindings: list[ImportBinding]
) -> bool:
    """An import in the source that the graph holds no edge for.

    An unresolvable relative import, say: it cannot be followed, so it is
    taken at its word rather than reported.
    """
    wildcard = cs.IMPORTED_NAME_WILDCARD
    if name in names.imported and not any(
        b.bound == name and b.imported_name != wildcard for b in bindings
    ):
        return True
    return wildcard in names.imported and not any(
        b.imported_name == wildcard for b in bindings
    )


def _imports_the_module_itself(binding: ImportBinding, gone: set[str]) -> bool:
    """`from app import helpers`: the edge names the submodule `app.helpers`.

    Its `imported_name` is the module's own last segment, so the binding
    holds the module, not a name inside it -- unless that symbol existed
    and the edit removed it.
    """
    return (
        binding.module.rpartition(cs.SEPARATOR_DOT)[2] == binding.imported_name
        and binding.symbol not in gone
    )


def _opens_comment(line_prefix: str) -> bool:
    """Whether a `#` outside a string literal starts a comment in the text."""
    quote = ""
    for char in line_prefix:
        if quote:
            quote = "" if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char == "#":
            return True
    return False


def _dunder_all_entries(text: str, name: str) -> list[tuple[int, int]]:
    """(line, byte column) of each `__all__` string entry that reads `name`.

    A string in a comment (`# 'helper' was removed`) exports nothing.
    """
    found: list[tuple[int, int]] = []
    for block in re.finditer(cs.PY_DUNDER_ALL_BLOCK_PATTERN, text, re.S):
        for entry in re.finditer(cs.PY_DUNDER_ALL_ENTRY_PATTERN, block.group(1)):
            if entry.group("name") != name:
                continue
            offset = block.start(1) + entry.start("name")
            line_start = text.rfind("\n", 0, offset) + 1
            # The opening quote is not part of the prefix that is scanned.
            if _opens_comment(text[line_start : block.start(1) + entry.start()]):
                continue
            found.append(
                (
                    text.count("\n", 0, offset) + 1,
                    len(text[line_start:offset].encode(cs.ENCODING_UTF8)),
                )
            )
    return found


def _python_source(repo_root: Path, path: str) -> str | None:
    if get_language_for_extension(Path(path).suffix) != cs.SupportedLanguage.PYTHON:
        return None
    return _read_source(repo_root, path)


def _read_source(repo_root: Path, path: str) -> str | None:
    target = repo_root / path
    try:
        return target.read_text(encoding=source_codec(target))
    except (OSError, UnicodeDecodeError):
        return None


def _import_findings(
    before: Snapshot,
    after: Snapshot,
    gone: set[str],
    renamed_to: dict[str, str],
    still: _AfterBindings,
) -> list[DanglingImporter]:
    # An importer the edit left alone still holds the statement the base
    # graph recorded, even when the module it names was deleted and the
    # edge went with it; an importer the edit touched is read after the
    # edit, at its new positions, so a statement it dropped is not listed.
    candidates = [
        *(b for b in before.bindings if b.importer_path not in after.paths),
        *(b for b in after.bindings if b.importer_path in after.paths),
    ]
    return [
        DanglingImporter(
            importer=binding.importer,
            path=binding.importer_path,
            line=binding.line,
            col=binding.col,
            kind=cs.DanglingImportKind.IMPORT,
            name=binding.imported_name,
            target=binding.symbol,
            renamed_to=renamed_to.get(binding.symbol),
        )
        for binding in candidates
        if binding.symbol in gone
        and not still.binds(binding.module, binding.module_path, binding.imported_name)
    ]


def _all_findings(
    before: Snapshot,
    after: Snapshot,
    gone: set[str],
    renamed_to: dict[str, str],
    still: _AfterBindings,
) -> list[DanglingImporter]:
    # (module, path, the name it exported the symbol under, the symbol): the
    # defining module of each module-level gone symbol, plus every module
    # that imported one by name, whether or not the edit kept that import.
    exporters: set[tuple[str, str, str, str]] = set()
    for qn in gone:
        definition = before.definitions.get(qn)
        module = _module_of(qn)
        # A method or nested function has its parent among the same file's
        # definitions, and only a module-level name can be in `__all__`.
        if definition is None or not module or module in before.definitions:
            continue
        exporters.add((module, definition.path, definition.name, qn))
    for binding in (*before.bindings, *after.bindings):
        if binding.symbol in gone:
            exporters.add(
                (binding.importer, binding.importer_path, binding.bound, binding.symbol)
            )
    out: list[DanglingImporter] = []
    for module, path, name, target in sorted(exporters):
        if still.binds(module, path, name):
            continue
        text = still.source(path)
        if text is None:
            continue
        out.extend(
            DanglingImporter(
                importer=module,
                path=path,
                line=line,
                col=col,
                kind=cs.DanglingImportKind.ALL,
                name=name,
                target=target,
                renamed_to=renamed_to.get(target),
            )
            for line, col in _dunder_all_entries(text, name)
        )
    return out


def _gone_modules(
    before: Snapshot, after: Snapshot, repo_root: Path | None
) -> dict[str, str]:
    """The modules at the touched paths the edit took away: qn -> old path.

    A Python module turned into a package keeps its qualified name, so it is
    not gone; nor is a package whose `__init__.py` went while its directory
    stayed, which Python still imports as a namespace package (PEP 420).
    """
    now = {qn for qn, _path in after.modules}
    return {
        qn: path
        for qn, path in before.modules
        if qn not in now and not _namespace_package_left(repo_root, path)
    }


def _namespace_package_left(repo_root: Path | None, path: str) -> bool:
    module = Path(path)
    return (
        repo_root is not None
        and module.name == cs.INIT_PY
        and (repo_root / module.parent).is_dir()
    )


def _index_took_over(qn: str, path: str, now: set[str]) -> bool:
    """A JS/TS file turned into a directory whose `index` the same
    extensionless specifier now resolves to (`./util` -> `util/index.ts`)."""
    return (
        _language(path) in cs.JS_TS_LANGUAGES
        and f"{qn}{cs.SEPARATOR_DOT}{cs.JS_INDEX_STEM}" in now
    )


# The module specifier of the JS/TS statement a search starts at: `from
# "./x"`, a bare `import "./x"`, `require("./x")` or `import("./x")`.
_JS_SPECIFIER = re.compile(
    r"""(?:\bfrom|\bimport|\brequire\s*\(|\bimport\s*\()\s*(['"])([^'"\n]*)\1"""
)


def _names_a_file(repo_root: Path | None, binding: ImportBinding) -> bool:
    """Whether the JS/TS statement behind `binding` spells a file extension.

    `"./util.js"` or `"./util.ts"` names the file alone, never a directory's
    `index`, but the graph records it without the extension, so the
    statement itself is read.
    """
    if repo_root is None or binding.line is None:
        return False
    try:
        text = (repo_root / binding.importer_path).read_text(encoding=cs.ENCODING_UTF8)
    except (OSError, UnicodeDecodeError):
        return False
    lines = text.splitlines(keepends=True)
    if not 0 < binding.line <= len(lines):
        return False
    row = lines[binding.line - 1]
    # The edge's column counts bytes.
    col = len(
        row.encode(cs.ENCODING_UTF8)[: binding.col or 0].decode(
            cs.ENCODING_UTF8, errors="ignore"
        )
    )
    start = sum(len(line) for line in lines[: binding.line - 1]) + col
    match = _JS_SPECIFIER.search(text, start)
    return match is not None and Path(match.group(2)).suffix in cs.JS_TS_ALL_EXTENSIONS


def _package_still_binds(
    binding: ImportBinding,
    path: str,
    still: _AfterBindings,
    broken: set[tuple[str, str]],
) -> bool:
    """`from pkg import util` still works when `pkg` itself binds `util`.

    Python takes the name from the package before it looks for the
    submodule, so a package that re-exports the moved module (`from .text
    import util`) keeps the import working. `import pkg.util` needs the
    submodule itself. A package whose own import of the module is broken
    binds nothing, whatever its source still says.
    """
    package, _dot, name = binding.module.rpartition(cs.SEPARATOR_DOT)
    if (
        not package
        or binding.imported_name != name
        or binding.importer == package
        or (package, name) in broken
        or _language(path) != cs.SupportedLanguage.PYTHON
    ):
        return False
    module = Path(path)
    directory = module.parent.parent if module.name == cs.INIT_PY else module.parent
    return still.binds(package, (directory / cs.INIT_PY).as_posix(), name)


def _modules_by_path(modules: frozenset[tuple[str, str]]) -> dict[str, set[str]]:
    # A Rust file holds its inline `mod` blocks too, each a Module carrying
    # the file's path.
    out: dict[str, set[str]] = {}
    for qn, path in modules:
        out.setdefault(path, set()).add(qn)
    return out


def _owning_module(qn: str, modules: set[str]) -> str | None:
    """The innermost of a file's modules that `qn` is defined in."""
    owners = [m for m in modules if qn.startswith(f"{m}{cs.SEPARATOR_DOT}")]
    if owners:
        return max(owners, key=len)
    return next(iter(modules)) if len(modules) == 1 else None


def _module_destinations(
    before: Snapshot, after: Snapshot, symbols: SymbolDelta, gone: dict[str, str]
) -> dict[str, str]:
    """Where each moved module went, when that is unambiguous.

    The rename pass already paired the definitions that moved with it; a
    module defining nothing (top-level statements only) is paired with the
    one new module that has its file name, or, among a file's several
    modules, the one with its own name.
    """
    module_before = _modules_by_path(before.modules)
    module_after = _modules_by_path(after.modules)
    targets: dict[str, set[str]] = {}
    for renamed in symbols["renamed"]:
        old = before.definitions.get(renamed["old"])
        new = after.definitions.get(renamed["new"])
        if old is None or new is None:
            continue
        source = _owning_module(renamed["old"], module_before.get(old.path, set()))
        target = _owning_module(renamed["new"], module_after.get(new.path, set()))
        if source in gone and target:
            targets.setdefault(source, set()).add(target)
    existing = {qn for qn, _path in before.modules}
    added = [(path, qn) for qn, path in after.modules if qn not in existing]
    out: dict[str, str] = {}
    for qn, path in gone.items():
        found = targets.get(qn) or {
            new_qn
            for new_path, new_qn in added
            if Path(new_path).name == Path(path).name
        }
        if len(found) > 1:
            own = qn.rpartition(cs.SEPARATOR_DOT)[2]
            found = {f for f in found if f.rpartition(cs.SEPARATOR_DOT)[2] == own}
        if len(found) == 1:
            out[qn] = next(iter(found))
    return out


def _module_findings(
    before: Snapshot,
    after: Snapshot,
    symbols: SymbolDelta,
    found: list[DanglingImporter],
    still: _AfterBindings,
    repo_root: Path | None,
) -> list[DanglingImporter]:
    """Import statements naming a module the edit deleted or moved.

    `import pkg.signals`, `from pkg import util`, `export * from "./util"`
    and `import * as u` hold the module itself, not a name in it, so no
    removed symbol leads to them (issue #3266). As with a symbol, an importer
    the edit left alone still holds the statement the base graph recorded,
    and one it touched is read after the edit. A statement already listed
    for a gone name it imports is not listed again. An extensionless JS/TS
    specifier the file's new directory `index` answers still resolves.
    """
    gone = _gone_modules(before, after, repo_root)
    if not gone:
        return []
    now = {qn for qn, _path in after.modules}
    moved_to = _module_destinations(before, after, symbols, gone)
    listed = {
        (d["path"], d["line"], d["col"])
        for d in found
        if d["kind"] == cs.DanglingImportKind.IMPORT
    }
    candidates = [
        b
        for b in (
            *(b for b in before.module_bindings if b.importer_path not in after.paths),
            *(b for b in after.module_bindings if b.importer_path in after.paths),
        )
        if b.module in gone and (b.importer_path, b.line, b.col) not in listed
    ]
    broken = {(b.importer, b.bound) for b in candidates}
    return [
        DanglingImporter(
            importer=binding.importer,
            path=binding.importer_path,
            line=binding.line,
            col=binding.col,
            kind=cs.DanglingImportKind.MODULE,
            name=binding.bound,
            target=binding.module,
            renamed_to=moved_to.get(binding.module),
        )
        for binding in candidates
        if not (
            _index_took_over(binding.module, gone[binding.module], now)
            and not _names_a_file(repo_root, binding)
        )
        and not _package_still_binds(binding, gone[binding.module], still, broken)
    ]


def _dangling_importers(
    before: Snapshot,
    after: Snapshot,
    symbols: SymbolDelta,
    repo_root: Path | None,
    load: _ModuleLoader,
) -> list[DanglingImporter]:
    """Import statements and `__all__` entries naming a removed symbol.

    `dangling_callers` needs a call or reference site, and a package
    `__init__` that only re-exports a name has none, so deleting the name
    left the package failing at import time with nothing reported (issue
    #2516). The IMPORTS edge records the name it binds; an entry is listed
    when that name, or an `__all__` string exporting it, points at a symbol
    the edit removed or renamed and nothing still binds it in its place. An
    import of a module the edit deleted or moved is listed as well (#3266).
    """
    gone = set(symbols["removed"]) | {r["old"] for r in symbols["renamed"]}
    still = _AfterBindings(after, gone, load, repo_root)
    found: list[DanglingImporter] = []
    if gone:
        renamed_to = {r["old"]: r["new"] for r in symbols["renamed"]}
        found = _import_findings(before, after, gone, renamed_to, still)
        if repo_root is not None:
            found.extend(_all_findings(before, after, gone, renamed_to, still))
    found.extend(_module_findings(before, after, symbols, found, still, repo_root))
    unique = {
        (d["kind"], d["path"], d["line"], d["col"], d["name"], d["target"]): d
        for d in found
    }
    return sorted(
        unique.values(),
        key=lambda d: (d["path"], d["line"] or 0, d["col"] or 0, d["kind"], d["name"]),
    )


# --- signature changes --------------------------------------------------------


# The receivers that bind a method: a call through anything else that passes
# `self` itself is an unbound call through the class (issue #2899).
_PY_BOUND_RECEIVERS = frozenset({cs.PY_KEYWORD_SELF, cs.PY_KEYWORD_CLS})


@lru_cache(maxsize=cs.DELTA_PARSED_SOURCES_KEPT)
def _python_tree(path: str, mtime_ns: int, size: int) -> Tree | None:
    """One parse per version of a source file, shared by every site in it."""
    parser = load_parsers()[0].get(cs.SupportedLanguage.PYTHON)
    if parser is None:
        return None
    try:
        return parser.parse(Path(path).read_bytes())
    except OSError:
        return None


def _python_source_tree(path: Path) -> Tree | None:
    # A stub (`.pyi`) is Python source too: a call can resolve to a function
    # only a stub defines (Greptile, PR #2946).
    if path.suffix not in cs.PY_EXTENSIONS:
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    return _python_tree(str(path), stat.st_mtime_ns, stat.st_size)


def _node_text(node: Node | None) -> str:
    if node is None or node.text is None:
        return ""
    return node.text.decode(cs.ENCODING_UTF8, errors="replace")


def _function_of(root: Node, name: str, start_line: int) -> Node | None:
    """The def named `name` starting on `start_line` (its decorators' line,
    for a decorated def)."""
    stack = [root]
    while stack:
        node = stack.pop()
        if node.end_point[0] + 1 < start_line or node.start_point[0] + 1 > start_line:
            continue
        if node.type == cs.TS_PY_FUNCTION_DEFINITION:
            name_node = node.child_by_field_name(cs.TS_FIELD_NAME)
            parent = node.parent
            starts = {node.start_point[0] + 1}
            if parent is not None and parent.type == cs.TS_PY_DECORATED_DEFINITION:
                starts.add(parent.start_point[0] + 1)
            if (
                name_node is not None
                and _node_text(name_node) == name
                and start_line in starts
            ):
                return node
        stack.extend(node.named_children)
    return None


def _definition_node(definition: Definition, repo_root: Path) -> Node | None:
    tree = _python_source_tree(repo_root / definition.path)
    if tree is None:
        return None
    return _function_of(tree.root_node, definition.name, definition.start_line)


def _is_star_args(parameter: Node) -> bool:
    # `*rest` or `*rest: int`; a bare `*` is a keyword separator, and
    # `**opts` takes keywords, not positionals.
    if parameter.type == cs.TS_PY_LIST_SPLAT_PATTERN:
        return True
    return parameter.type == cs.TS_PY_TYPED_PARAMETER and any(
        child.type == cs.TS_PY_LIST_SPLAT_PATTERN for child in parameter.named_children
    )


def _is_variadic(definition: Definition, repo_root: Path | None) -> bool:
    """Whether the Python definition's header declares `*args`.

    `positional_params` ends at the star (CPython counts nothing after it),
    so the stored list alone cannot tell `f(a)` from `f(a, *rest)`; the
    header is read back so a variadic callee is never reported as
    receiving too many arguments. Read from the syntax tree, not the text up
    to the first `)`, which a default such as `b=dict()` closes early, so
    `*rest` after it was never seen (issue #2899).
    """
    if repo_root is None or not definition.path or definition.start_line < 1:
        return False
    node = _definition_node(definition, repo_root)
    parameters = (
        node.child_by_field_name(cs.TS_FIELD_PARAMETERS) if node is not None else None
    )
    return parameters is not None and any(
        _is_star_args(parameter) for parameter in parameters.named_children
    )


class _PySignature(NamedTuple):
    """A Python def's header, as a caller must satisfy it (issues #2853, #2845)."""

    positional: tuple[str, ...]
    positional_only: frozenset[str]
    keyword_only: tuple[str, ...]
    required: frozenset[str]
    var_positional: bool
    var_keyword: bool
    # Defined in a class and not a staticmethod: a bound call fills the
    # first positional (`self` / `cls`) itself.
    receiver: bool


def _decorators(function: Node) -> list[str]:
    parent = function.parent
    if parent is None or parent.type != cs.TS_PY_DECORATED_DEFINITION:
        return []
    return [
        _node_text(child).lstrip(cs.DECORATOR_AT).strip()
        for child in parent.named_children
        if child.type == cs.TS_PY_DECORATOR
    ]


def _parameter_name(parameter: Node) -> tuple[str, bool] | None:
    """(name, has a default) of a plain parameter, or None for anything else."""
    match parameter.type:
        case cs.TS_PY_IDENTIFIER:
            return _node_text(parameter), False
        case cs.TS_PY_DEFAULT_PARAMETER | cs.TS_PY_TYPED_DEFAULT_PARAMETER:
            name = parameter.child_by_field_name(cs.TS_FIELD_NAME)
            return (_node_text(name), True) if name is not None else None
        case cs.TS_PY_TYPED_PARAMETER:
            name = next(
                (c for c in parameter.named_children if c.type == cs.TS_PY_IDENTIFIER),
                None,
            )
            return (_node_text(name), False) if name is not None else None
    return None


def _is_star_kwargs(parameter: Node) -> bool:
    if parameter.type == cs.TS_PY_DICTIONARY_SPLAT_PATTERN:
        return True
    return parameter.type == cs.TS_PY_TYPED_PARAMETER and any(
        child.type == cs.TS_PY_DICTIONARY_SPLAT_PATTERN
        for child in parameter.named_children
    )


def _python_signature(
    definition: Definition, repo_root: Path | None
) -> _PySignature | None:
    """The header of a Python def, read back from its syntax tree.

    None when it cannot be read, or when a decorator other than the
    signature-preserving ones wraps it: `@click.command`, `@overload` or a
    fixture may stand between the call and the header, so judging the call
    against the header would be a guess.
    """
    if repo_root is None or not definition.path or definition.start_line < 1:
        return None
    tree = _python_source_tree(repo_root / definition.path)
    function = (
        _function_of(tree.root_node, definition.name, definition.start_line)
        if tree
        else None
    )
    parameters = (
        function.child_by_field_name(cs.TS_FIELD_PARAMETERS) if function else None
    )
    if function is None or parameters is None:
        return None
    decorators = _decorators(function)
    if any(d not in cs.PY_SIGNATURE_PRESERVING_DECORATORS for d in decorators):
        return None
    return _signature_of(
        parameters,
        receiver=_defined_in_class(function) and cs.PY_STATICMETHOD not in decorators,
    )


def _defined_in_class(function: Node) -> bool:
    """Whether the def sits directly in a class body (decorated or not)."""
    container = function.parent
    if container is not None and container.type == cs.TS_PY_DECORATED_DEFINITION:
        container = container.parent
    return (
        container is not None
        and container.type == cs.TS_PY_BLOCK
        and container.parent is not None
        and container.parent.type == cs.TS_PY_CLASS_DEFINITION
    )


def _signature_of(parameters: Node, receiver: bool) -> _PySignature:
    """The `_PySignature` a def's `parameters` node spells out."""
    positional: list[str] = []
    keyword_only: list[str] = []
    positional_only: set[str] = set()
    required: set[str] = set()
    var_positional = var_keyword = after_star = False
    for parameter in parameters.named_children:
        if parameter.type == cs.TS_PY_POSITIONAL_SEPARATOR:
            positional_only.update(positional)
        elif parameter.type == cs.TS_PY_KEYWORD_SEPARATOR:
            after_star = True
        elif _is_star_args(parameter):
            var_positional = after_star = True
        elif _is_star_kwargs(parameter):
            var_keyword = True
        elif (named := _parameter_name(parameter)) is not None:
            name, has_default = named
            (keyword_only if after_star else positional).append(name)
            if not has_default:
                required.add(name)
    return _PySignature(
        positional=tuple(positional),
        positional_only=frozenset(positional_only),
        keyword_only=tuple(keyword_only),
        required=frozenset(required),
        var_positional=var_positional,
        var_keyword=var_keyword,
        receiver=receiver,
    )


def _signature_verdict(
    site: CallSite, signature: _PySignature, bound: bool
) -> str | None:
    """A definite verdict the header alone settles, or None.

    `unexpected_keyword`: a keyword naming nothing the def accepts by
    keyword (a positional-only name included), with no `**kwargs` to take
    it, is a certain `TypeError` (issue #2853). `too_few`: a required
    parameter no positional and no keyword fills is one too, unless a
    `**opts` at the site may carry it, or a `*rest` a positional one (issue
    #2845).
    """
    positional = (
        signature.positional[1:]
        if bound and signature.receiver and signature.positional
        else signature.positional
    )
    by_keyword = {
        name for name in positional if name not in signature.positional_only
    } | set(signature.keyword_only)
    if not signature.var_keyword and any(
        name not in by_keyword for name in site.kwarg_names
    ):
        return cs.DELTA_ARITY_UNEXPECTED_KEYWORD
    if site.star_kwargs or site.arg_count is None:
        return None
    written = site.arg_count - len(site.kwarg_names)
    # Only a keyword the def accepts by name fills a parameter: one naming a
    # positional-only parameter lands in `**kw` and leaves it unfilled
    # (Greptile, PR #2947).
    supplied = set(positional[:written]) | (set(site.kwarg_names) & by_keyword)
    expected = (set(positional) | set(signature.keyword_only)) & signature.required
    if site.star_args:
        # A `*rest` may fill any positional, but never a keyword-only
        # parameter (CodeRabbit, PR #2947).
        expected &= set(signature.keyword_only)
    return cs.DELTA_ARITY_TOO_FEW if expected - supplied else None


def _call_starting_at(root: Node, row: int, col: int) -> Node | None:
    # A member call's site starts at its name, `__init__` in
    # `Base.__init__(self, a)`, not where the call node starts (issue #3166);
    # a graph indexed before that recorded the node's start, so both name it.
    # Local import: the parsers package pulls in every language processor.
    from .parsers.utils import call_site_start

    point = (row, col)
    node: Node | None = root.descendant_for_point_range(point, point)
    while node is not None:
        if node.type == cs.TS_PY_CALL and point in (
            node.start_point,
            call_site_start(node),
        ):
            return node
        node = node.parent
    return None


def _passes_self_explicitly(
    site: CallSite, definition: Definition, repo_root: Path | None
) -> bool:
    """`Base.__init__(self, a)`: a method called through its class, with the
    receiver written as the first argument rather than bound (issue #2899).

    The site records only its counts, so the call is read back: a receiver
    that names a class, and a first positional argument that is `self`. A
    receiver names a class when it is the method's own class or is spelled
    as one (CapWords); `tool.m(self, x)` through an instance binds `tool`
    and passes `self` as well (Greptile, PR #2946).
    """
    if repo_root is None or site.line is None or site.col is None:
        return False
    tree = _python_source_tree(repo_root / site.caller_path)
    if tree is None:
        return False
    call = _call_starting_at(tree.root_node, site.line - 1, site.col)
    function = call.child_by_field_name(cs.TS_FIELD_FUNCTION) if call else None
    if function is None or function.type != cs.TS_PY_ATTRIBUTE:
        return False
    receiver = function.child_by_field_name(cs.TS_FIELD_OBJECT)
    if (
        receiver is None
        or receiver.type == cs.TS_PY_CALL
        or _node_text(receiver) in _PY_BOUND_RECEIVERS
    ):
        return False
    named = _node_text(receiver).rsplit(cs.SEPARATOR_DOT, 1)[-1]
    owner = definition.qualified_name.rsplit(cs.SEPARATOR_DOT, 2)[-2:-1]
    if not (named[:1].isupper() or named in owner):
        return False
    arguments = call.child_by_field_name(cs.TS_FIELD_ARGUMENTS) if call else None
    first = next(
        (
            argument
            for argument in (arguments.named_children if arguments else [])
            if argument.type not in (cs.TS_PY_KEYWORD_ARGUMENT, cs.TS_COMMENT)
        ),
        None,
    )
    return (
        first is not None
        and first.type == cs.TS_PY_IDENTIFIER
        and _node_text(first) == cs.PY_KEYWORD_SELF
        and not _is_classmethod(definition, repo_root)
    )


def _is_classmethod(definition: Definition, repo_root: Path) -> bool:
    # `@classmethod` binds `cls` even through the class, so `Base.m(self,
    # x)` passes it on top of `self` (Greptile, PR #2946).
    node = _definition_node(definition, repo_root)
    decorated = node.parent if node is not None else None
    return (
        decorated is not None
        and decorated.type == cs.TS_PY_DECORATED_DEFINITION
        and any(
            child.type == cs.TS_PY_DECORATOR
            and _node_text(child)
            .lstrip(cs.DECORATOR_AT)
            .strip()
            .rsplit(cs.SEPARATOR_DOT, 1)[-1]
            in cs.CLASSMETHOD_DECORATORS
            for child in decorated.children
        )
    )


# A call site written for the calling convention a definition left
# (issue #3259); `ok` and `unknown` are no finding.
_CONVENTION_FINDINGS = frozenset(
    {
        cs.DELTA_CONVENTION_CALLS_ACCESSOR,
        cs.DELTA_CONVENTION_READS_METHOD,
        cs.DELTA_CONVENTION_NEEDS_INSTANCE,
        cs.DELTA_CONVENTION_NEEDS_CLASS,
        cs.DELTA_CONVENTION_REBOUND,
        cs.DELTA_CONVENTION_INACCESSIBLE,
    }
)
# Bindings that name the function the call runs. Absent is the legacy exact.
_DEFINITE_RESOLUTIONS = frozenset(
    {"", cs.EdgeResolution.EXACT.value, cs.EdgeResolution.TRACE_CONFIRMED.value}
)


def _is_receiver(entry: str, language: cs.SupportedLanguage | None) -> bool:
    """Whether `entry` is the receiver marker of the definition's language.

    Only Rust writes `self` and only C# writes `this name`: elsewhere, or
    where the language is unknown, `self` is an ordinary parameter stored as
    written, and counting it out would shrink the bounds by one.
    """
    if language == cs.SupportedLanguage.RUST:
        return entry == cs.POSITIONAL_RECEIVER_SELF
    if language == cs.SupportedLanguage.CSHARP:
        return entry.startswith(cs.POSITIONAL_RECEIVER_THIS_PREFIX)
    return False


class _DeclaredBounds(NamedTuple):
    """A declared list as counts: what a call must and may pass."""

    receiver: bool
    fixed: int
    fewest: int
    most: int | None


def _declared_bounds(
    declared: tuple[str, ...], language: cs.SupportedLanguage | None
) -> _DeclaredBounds:
    """The counts of the parameters a call fills, the receiver left out.

    A default before a required parameter still has to be passed to reach
    it, so the fewest runs to the last required one; a rest parameter
    lifts the most.
    """
    receiver = bool(declared) and _is_receiver(declared[0], language)
    params = declared[1:] if receiver else declared
    fixed = [p for p in params if not p.startswith(cs.POSITIONAL_REST_PREFIX)]
    fewest = max(
        (
            index + 1
            for index, entry in enumerate(fixed)
            if not entry.endswith(cs.POSITIONAL_OPTIONAL_SUFFIX)
        ),
        default=0,
    )
    most = None if len(fixed) < len(params) else len(fixed)
    return _DeclaredBounds(receiver, len(fixed), fewest, most)


def _declaring_type(definition: Definition) -> str:
    # `proj.Util.Util.Ext(string, int)`: a C# method's qn ends in its
    # parameter types, which may hold dots of their own.
    qualified = definition.qualified_name.partition(cs.CHAR_PAREN_OPEN)[0]
    segments = qualified.split(cs.SEPARATOR_DOT)
    return segments[-2] if len(segments) > 1 else ""


def _receiver_passed(site: CallSite, definition: Definition) -> bool | None:
    """Whether the call puts the receiver in its argument list; None if the
    written call does not say.

    Rust passes it on a path call (`S::m(s, 1)`, `Self::m(self)`) and never
    on `s.m(1)`. A C# extension method takes it as the first argument when
    called bare under `using static` or through its own class
    (`Util.Ext(s, 1)`), and from a value otherwise: ingestion records ""
    for a local, parameter, field or property of that name. Another name
    binds nothing visible at the call (an inherited member, an alias), so
    the call form stays undecided.
    """
    qualifier = site.call_qualifier
    if _language(definition.path) == cs.SupportedLanguage.CSHARP:
        if qualifier is None or qualifier == _declaring_type(definition):
            return True
        return False if qualifier == "" else None
    return bool(qualifier) if qualifier is not None else None


def _filled_counts(
    passed: int, site: CallSite, definition: Definition, receiver: bool
) -> tuple[int, int]:
    """The parameters the site fills, once per call form it may be.

    Always a pair: a site whose form is known repeats its one count, which
    the caller's set of verdicts collapses.
    """
    if not receiver:
        return passed, passed
    explicit = _receiver_passed(site, definition)
    if explicit is None:
        return passed, passed - 1
    filled = passed - 1 if explicit else passed
    return filled, filled


def _rejected(
    rule: frozenset[cs.SupportedLanguage], site: CallSite, definition: Definition
) -> bool:
    # Both ends: nothing checks a JavaScript caller of a TypeScript callee.
    return _language(site.caller_path) in rule and _language(definition.path) in rule


def _count_verdict(
    filled: int, bounds: _DeclaredBounds, site: CallSite, definition: Definition
) -> str:
    if filled >= bounds.fewest and (bounds.most is None or filled <= bounds.most):
        return cs.DELTA_ARITY_OK
    # Bound by name alone, the edge may lead to a same-named function the
    # call never runs, whose count proves nothing about this one.
    if site.resolution not in _DEFINITE_RESOLUTIONS:
        return cs.DELTA_ARITY_UNKNOWN
    if filled < bounds.fewest:
        if _rejected(cs.ARITY_REJECTS_MISSING, site, definition):
            return cs.DELTA_ARITY_TOO_FEW
        return cs.DELTA_ARITY_POSSIBLY_MISSING
    if _rejected(cs.ARITY_REJECTS_SURPLUS, site, definition):
        return cs.DELTA_ARITY_TOO_MANY
    return cs.DELTA_ARITY_OK


def _declared_arity_verdict(site: CallSite, definition: Definition) -> tuple[int, str]:
    """A site's verdict against a signature that declares its optionality.

    Unlike Python's, these lists say which parameters may be left out, so
    fewer arguments than the required ones is a finding where the language
    rejects the call (issue #2517). A call that may or may not pass the
    receiver is judged both ways and keeps a verdict only if they agree.
    """
    declared = definition.positional_params
    if declared is None:
        return -1, cs.DELTA_ARITY_UNKNOWN
    bounds = _declared_bounds(declared, _language(definition.path))
    passed = site.arg_count
    if passed is None or site.spread_args:
        return bounds.fixed, cs.DELTA_ARITY_UNKNOWN
    verdicts = {
        _count_verdict(filled, bounds, site, definition)
        for filled in _filled_counts(passed, site, definition, bounds.receiver)
    }
    return bounds.fixed, (
        verdicts.pop() if len(verdicts) == 1 else cs.DELTA_ARITY_UNKNOWN
    )


def _arity_verdict(
    site: CallSite, definition: Definition, repo_root: Path | None
) -> tuple[int, str]:
    if _language(definition.path) in cs.DECLARED_ARITY_LANGUAGES:
        return _declared_arity_verdict(site, definition)
    declared_count, verdict = _python_count_verdict(site, definition, repo_root)
    if verdict == cs.DELTA_ARITY_TOO_MANY:
        return declared_count, verdict
    # A guessed edge may lead to a same-named def the call never runs, whose
    # header proves nothing about this call (CodeRabbit, PR #2947).
    if site.resolution not in _DEFINITE_RESOLUTIONS:
        return declared_count, verdict
    signature = _python_signature(definition, repo_root)
    if signature is None:
        return declared_count, verdict
    bound = definition.label in _METHOD_LABELS and not (
        (
            site.arg_count is not None
            and site.arg_count > len(site.kwarg_names)
            and _passes_self_explicitly(site, definition, repo_root)
        )
        or _passes_receiver_by_keyword(site, signature)
    )
    return declared_count, (_signature_verdict(site, signature, bound) or verdict)


def _passes_receiver_by_keyword(site: CallSite, signature: _PySignature) -> bool:
    """`Base.m(self=self, x=x)`: the receiver supplied by keyword.

    A bound call naming its own receiver is a `TypeError` (multiple values
    for it), so a site that names it is an unbound call through the class
    (Greptile, PR #2947).
    """
    return (
        signature.receiver
        and bool(signature.positional)
        and signature.positional[0] in site.kwarg_names
    )


def _python_count_verdict(
    site: CallSite, definition: Definition, repo_root: Path | None
) -> tuple[int, str]:
    declared = definition.positional_params
    if declared is None:
        return -1, cs.DELTA_ARITY_UNKNOWN
    if site.arg_count is None:
        return len(declared), cs.DELTA_ARITY_UNKNOWN
    # An unbound call through the class supplies `self` itself, so it is
    # judged as a plain function call against every declared parameter.
    is_method = definition.label in _METHOD_LABELS and not (
        site.arg_count > len(site.kwarg_names)
        and _passes_self_explicitly(site, definition, repo_root)
    )
    # `arg_count` counts keyword arguments too (issue #1522); only the
    # positionals plus the keywords naming a declared positional parameter
    # fill the declared list. A keyword naming nothing declared is neutral:
    # it may be a keyword-only parameter or `**kwargs`, which the stored
    # positional list cannot see, and a wrong name is not an arity fault.
    positional = site.arg_count - len(site.kwarg_names)
    matched = sum(1 for name in site.kwarg_names if name in declared)
    passed = positional + matched + (1 if is_method else 0)
    # `diagnose_arity` owns the receiver arithmetic (`self` counts for
    # CPython but is not caller-supplied); here the "message" is the site.
    verdict = diagnose_arity(
        ArityError(callee=definition.name, expected=passed, actual=passed),
        declared,
        is_method,
    )
    declared_count = verdict.declared_count - (1 if is_method else 0)
    if positional + (1 if is_method else 0) > verdict.declared_count:
        if _is_variadic(definition, repo_root):
            return declared_count, cs.DELTA_ARITY_OK
        return declared_count, cs.DELTA_ARITY_TOO_MANY
    # `*rest` adds positionals the graph cannot count, so the written ones
    # are a floor: over the declared list they are too many whatever `rest`
    # holds (above), but at or under it nothing says whether the call fits
    # (issue #2635). `**opts` adds no positional and needs no such care.
    if site.star_args:
        return declared_count, cs.DELTA_ARITY_UNKNOWN
    if verdict.confirmed:
        return declared_count, cs.DELTA_ARITY_OK
    if passed > verdict.declared_count:
        return declared_count, cs.DELTA_ARITY_OK
    return declared_count, cs.DELTA_ARITY_POSSIBLY_MISSING


def _site_finding(
    site: CallSite, definition: Definition, repo_root: Path | None
) -> ArityAtSite:
    declared_count, verdict = _arity_verdict(site, definition, repo_root)
    if site.resolution in cs.DELTA_GUESSED_RESOLUTIONS and verdict != cs.DELTA_ARITY_OK:
        # The callee is a guess from the name alone, or one of several
        # same-named candidates: the site may not call it at all, so a
        # failure against it says nothing certain (issue #2639). A count
        # that fits stays `ok`, as the declared-arity path answers it.
        verdict = cs.DELTA_ARITY_UNKNOWN
    return ArityAtSite(
        caller=site.caller,
        path=site.caller_path,
        line=site.line,
        col=site.col,
        arg_count=site.arg_count,
        kwarg_names=list(site.kwarg_names),
        declared_count=declared_count,
        verdict=verdict,
        callee=site.callee,
        resolution=site.resolution or cs.EdgeResolution.EXACT.value,
    )


def _site_order(finding: ArityAtSite) -> tuple[str, int, int]:
    return (finding["path"], finding["line"] or 0, finding["col"] or 0)


def _arity_findings(after: Snapshot, repo_root: Path | None) -> list[ArityAtSite]:
    """Call sites in the re-parsed files the callee's language rejects.

    The definitive verdicts only: a Python site passing fewer positional
    arguments may be relying on defaults the graph does not record, so only
    a signature that declares its optionality yields `too_few`.
    """
    out: list[ArityAtSite] = []
    for site in after.sites:
        callee = after.definitions.get(site.callee) or after.callees.get(site.callee)
        if (
            callee is None
            or site.caller_path not in after.paths
            or site.rel != cs.RelationshipType.CALLS.value
        ):
            continue
        finding = _site_finding(site, callee, repo_root)
        if finding["verdict"] in cs.DELTA_ARITY_DEFINITE:
            out.append(finding)
    return sorted(out, key=_site_order)


def _remote_callers(
    fetch_all: QueryFn, project_name: str, handlers: list[str]
) -> dict[str, list[RemoteCaller]]:
    """Per changed definition, the call sites in OTHER projects reaching an
    endpoint it exposes; one read per shape, only when something changed."""
    found: dict[str, list[RemoteCaller]] = {}
    if not handlers:
        return found
    # Each query is DISTINCT within itself; a caller the two shapes both
    # return is one caller (bot review on PR #1978).
    seen: set[tuple[str, str, str, str, str, str]] = set()
    for query in (
        cq.CYPHER_DELTA_REMOTE_CALLERS_OF,
        cq.CYPHER_DELTA_REMOTE_DIRECT_CALLERS_OF,
    ):
        for row in fetch_all(
            query,
            {cs.KEY_QNS: handlers, cs.KEY_PROJECT_PREFIX: _prefix(project_name)},
        ):
            handler = _text(row.get(cs.KEY_HANDLER))
            caller = RemoteCaller(
                qualified_name=_text(row.get(cs.KEY_QUALIFIED_NAME)),
                label=_text(row.get(cs.KEY_LABEL)),
                path=_text(row.get(cs.KEY_PATH)),
                url=_text(row.get(cs.KEY_URL)),
                endpoint=_text(row.get(cs.KEY_ENDPOINT)),
            )
            key = (
                handler,
                caller["qualified_name"],
                caller["label"],
                caller["path"],
                caller["url"],
                caller["endpoint"],
            )
            if handler and key not in seen:
                seen.add(key)
                found.setdefault(handler, []).append(caller)
    for rows in found.values():
        rows.sort(key=lambda r: (r["qualified_name"], r["url"], r["path"]))
    return found


def _signature_changes(
    before: Snapshot,
    after: Snapshot,
    symbols: SymbolDelta,
    repo_root: Path | None,
    fetch_all: QueryFn | None = None,
    project_name: str = "",
) -> list[SignatureChange]:
    out: list[SignatureChange] = []
    changed = [
        qn
        for qn in symbols["changed"]
        if _params_moved(before.definitions[qn], after.definitions[qn])
        or _async_change(before.definitions[qn], after.definitions[qn]) is not None
    ]
    # A handler that only turned `async` or back serves the same route with
    # the same parameters, so its remote callers are not broken by the flip
    # (Greptile, PR #2951); only a parameter change is looked up for them.
    remote = (
        _remote_callers(
            fetch_all,
            project_name,
            [
                qn
                for qn in changed
                if _params_moved(before.definitions[qn], after.definitions[qn])
            ],
        )
        if fetch_all is not None
        else {}
    )
    for qn in changed:
        old, new = before.definitions[qn], after.definitions[qn]
        async_change = _async_change(old, new)
        judged = _judged_flip(old, new, async_change, repo_root)
        sites = [
            _flipped_site(
                _site_finding(site, new, repo_root),
                new,
                judged,
                _site_call(site, repo_root),
            )
            for site in after.sites
            if site.callee == qn and site.rel == cs.RelationshipType.CALLS.value
        ]
        out.append(
            SignatureChange(
                qualified_name=qn,
                path=new.path,
                before=list(old.positional_params) if old.positional_params else None,
                after=list(new.positional_params) if new.positional_params else None,
                sites=sorted(sites, key=_site_order),
                async_change=async_change,
                remote_callers=remote.get(qn, []),
            )
        )
    return out


# Nodes that use a call's value where it stands, so a coroutine there is
# never run (issue #2860); an attribute or subscript reads its object, and a
# `for` loop or clause iterates its iterable (CodeRabbit, PR #2951).
_PY_SYNC_VALUE_READERS = frozenset(
    {
        cs.TS_PY_EXPRESSION_STATEMENT,
        cs.TS_PY_BINARY_OPERATOR,
        cs.TS_PY_COMPARISON_OPERATOR,
        cs.TS_PY_BOOLEAN_OPERATOR,
        cs.TS_PY_NOT_OPERATOR,
        cs.TS_PY_UNARY_OPERATOR,
        cs.TS_PY_IF_CLAUSE,
    }
)
_PY_READ_OBJECT_FIELDS = {
    cs.TS_PY_ATTRIBUTE: cs.TS_FIELD_OBJECT,
    cs.TS_PY_SUBSCRIPT: cs.FIELD_VALUE,
    cs.TS_PY_FOR_STATEMENT: cs.TS_FIELD_RIGHT,
    cs.TS_PY_FOR_IN_CLAUSE: cs.TS_FIELD_RIGHT,
    cs.TS_PY_IF_STATEMENT: cs.TS_FIELD_CONDITION,
    cs.TS_PY_ELIF_CLAUSE: cs.TS_FIELD_CONDITION,
    cs.TS_PY_WHILE_STATEMENT: cs.TS_FIELD_CONDITION,
}
# These tests have no field name. Skip comments when counting expressions
# so the assert message and the two possible return values stay unjudged.
_PY_TEST_POSITION = {
    cs.TS_PY_ASSERT_STATEMENT: 0,
    cs.TS_PY_CONDITIONAL_EXPRESSION: 1,
}
# Members a coroutine or an async generator has: a now-async call read
# through one (`await stream().__anext__()`) may be a caller migrated with
# the def, while any other member is an `AttributeError` (Greptile, PR #2951).
_PY_AWAITABLE_MEMBERS = frozenset(dir(CoroutineType)) | frozenset(
    dir(AsyncGeneratorType)
)


def _wrapped(definition: Definition) -> bool:
    """Whether a decorator other than the signature-preserving ones wraps a
    def. A sync/async adapter there decides how a call runs, whatever the
    def's own keyword, so a flip under one is listed, not judged (Greptile
    review on PR #2951), as `_python_signature` leaves such a header unread.
    """
    return any(
        decorator.lstrip(cs.DECORATOR_AT).strip()
        not in cs.PY_SIGNATURE_PRESERVING_DECORATORS
        for decorator in definition.decorators or ()
    )


def _judged_flip(
    old: Definition,
    new: Definition,
    async_change: str | None,
    repo_root: Path | None,
) -> str | None:
    """The flip a def's calls are judged by, or None where it is listed
    (`async_change`) but not judged: under a wrapper, or where a def that
    stopped being `async` may still return an awaitable. `def fetch():
    return inner()` keeps `await fetch()` working when `inner` is async
    (Greptile, PR #2951)."""
    if async_change is None or _wrapped(old) or _wrapped(new):
        return None
    if async_change == cs.DELTA_ASYNC_REMOVED and not _returns_plain_values(
        new, repo_root
    ):
        return None
    return async_change


# Values no `await` can take: a now-sync def returning only these makes
# `await fetch()` fail.
_PY_PLAIN_VALUES = frozenset(
    {
        cs.TS_PY_NONE,
        cs.TS_PY_TRUE,
        cs.TS_PY_FALSE,
        cs.TS_PY_INTEGER,
        cs.TS_PY_FLOAT,
        cs.TS_PY_STRING,
        cs.TS_PY_CONCATENATED_STRING,
        cs.TS_PY_LIST,
        cs.TS_PY_TUPLE,
        cs.TS_PY_DICTIONARY,
        cs.TS_PY_SET,
    }
)
# Scopes whose `return` is not the def's own.
_PY_NESTED_SCOPES = frozenset(
    {cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_LAMBDA, cs.TS_PY_CLASS_DEFINITION}
)


def _returns_plain_values(definition: Definition, repo_root: Path | None) -> bool:
    """Whether every `return` of a def gives nothing or a literal, read back
    from its source; False where it cannot be read."""
    function = (
        _definition_node(definition, repo_root) if repo_root is not None else None
    )
    body = function.child_by_field_name(cs.FIELD_BODY) if function else None
    if body is None:
        return False
    stack = list(body.named_children)
    while stack:
        node = stack.pop()
        if node.type == cs.TS_PY_RETURN_STATEMENT:
            value = node.named_children[0] if node.named_children else None
            if value is not None and value.type not in _PY_PLAIN_VALUES:
                return False
        elif node.type not in _PY_NESTED_SCOPES:
            stack.extend(node.named_children)
    return True


def _async_change(old: Definition, new: Definition) -> str | None:
    # A side that recorded no modifiers is not compared, as for
    # `_attributes_moved`.
    if old.modifiers is None or new.modifiers is None or old.is_async == new.is_async:
        return None
    return cs.DELTA_ASYNC_ADDED if new.is_async else cs.DELTA_ASYNC_REMOVED


def _flipped_site(
    finding: ArityAtSite,
    definition: Definition,
    async_change: str | None,
    call: Node | None,
) -> ArityAtSite:
    # A call written for the old kind of a Python def fails (issue #2860):
    # its value read synchronously once the def turned `async` (a coroutine
    # whose body never runs), or awaited once it stopped being so. How the
    # call is written decides it, so a caller already migrated is fine and
    # one handing the value on (returned, assigned, `asyncio.run(...)`) is
    # left to the change's `async_change` hint (Greptile, PR #2951). An
    # arity verdict that already fails is the more precise word. Elsewhere
    # (a JS Promise still runs) the flip is listed, not judged.
    if (
        async_change is None
        or call is None
        or Path(definition.path).suffix != cs.EXT_PY
        or finding["verdict"] in cs.DELTA_ARITY_DEFINITE
        or finding["resolution"] in cs.DELTA_GUESSED_RESOLUTIONS
    ):
        return finding
    if async_change == cs.DELTA_ASYNC_ADDED:
        parent, child = _value_receiver(call)
        breaks = not _awaits(parent) and _read_synchronously(parent, child)
    else:
        breaks = _awaits(_value_parent(call)[0])
    if not breaks:
        return finding
    flipped = finding.copy()
    flipped["verdict"] = cs.DELTA_ARITY_ASYNC_CHANGED
    return flipped


def _site_call(site: CallSite, repo_root: Path | None) -> Node | None:
    """The call a Python site records, read back from its source, or None."""
    if (
        repo_root is None
        or site.line is None
        or site.col is None
        or Path(site.caller_path).suffix != cs.EXT_PY
    ):
        return None
    tree = _python_source_tree(repo_root / site.caller_path)
    if tree is None:
        return None
    return _call_starting_at(tree.root_node, site.line - 1, site.col)


def _value_parent(call: Node) -> tuple[Node | None, Node]:
    """The node that receives a call's value, past any parentheses, and the
    child of it the value arrives through."""
    child = call
    parent = call.parent
    while parent is not None and parent.type == cs.TS_PY_PARENTHESIZED_EXPRESSION:
        child, parent = parent, parent.parent
    return parent, child


def _value_receiver(call: Node) -> tuple[Node | None, Node]:
    """Where a call's value is used: past parentheses, and past a boolean
    operator that gives it as its own value. A coroutine is always true, so
    `fetch() or x`, `x or fetch()` and `x and fetch()` hand it on, while
    `fetch() and x` tests it and gives `x` (Greptile, PR #2951)."""
    parent, child = _value_parent(call)
    while parent is not None and parent.type == cs.TS_PY_BOOLEAN_OPERATOR:
        operator = parent.child_by_field_name(cs.FIELD_OPERATOR)
        left = parent.child_by_field_name(cs.TS_FIELD_LEFT)
        if (
            operator is not None
            and _node_text(operator) == cs.PY_OP_AND
            and left is not None
            and left.id == child.id
        ):
            break
        parent, child = _value_parent(parent)
    return parent, child


def _awaits(parent: Node | None) -> bool:
    return parent is not None and parent.type == cs.TS_PY_AWAIT


def _read_synchronously(parent: Node | None, child: Node) -> bool:
    """Whether the value is used on the spot: discarded as a statement, an
    operand, a condition, the object of an attribute or subscript read, or
    the iterable of a `for`. An `async for` takes an async iterable, which
    an async generator gives, so it is left to the hint, as is a member
    the new value also has."""
    if parent is None:
        return False
    if parent.type in _PY_SYNC_VALUE_READERS:
        return True
    if (position := _PY_TEST_POSITION.get(parent.type)) is not None:
        expressions = [c for c in parent.named_children if not c.is_extra]
        return position < len(expressions) and expressions[position].id == child.id
    field = _PY_READ_OBJECT_FIELDS.get(parent.type)
    target = parent.child_by_field_name(field) if field else None
    return (
        target is not None
        and target.id == child.id
        and not any(c.type == cs.TS_PY_ASYNC for c in parent.children)
        and not _reads_awaitable_member(parent)
    )


def _reads_awaitable_member(parent: Node) -> bool:
    member = (
        parent.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)
        if parent.type == cs.TS_PY_ATTRIBUTE
        else None
    )
    return member is not None and _node_text(member) in _PY_AWAITABLE_MEMBERS


# --- calling conventions ------------------------------------------------------


class _Convention(NamedTuple):
    """How a method is called, as its decorators and modifiers say."""

    accessor: bool
    # The receiver a call binds: an instance (a plain method), the class (a
    # Python class method) or none (a static method).
    binds: str
    visibility: int | None


def _decorator_names(decorators: Iterable[str]) -> frozenset[str]:
    # `@functools.cached_property` and `@property` both name `..property`.
    return frozenset(
        decorator.lstrip(cs.DECORATOR_AT)
        .split(cs.CHAR_PAREN_OPEN, 1)[0]
        .rsplit(cs.SEPARATOR_DOT, 1)[-1]
        .strip()
        for decorator in decorators
    )


def _convention(definition: Definition) -> _Convention | None:
    """A definition's calling convention; None where nothing records it."""
    language = _language(definition.path)
    if (
        language not in cs.CONVENTION_LANGUAGES
        or definition.decorators is None
        or definition.modifiers is None
    ):
        return None
    if language == cs.SupportedLanguage.PYTHON:
        names = _decorator_names(definition.decorators)
        if names & cs.STATIC_DECORATORS:
            binds = cs.DELTA_RECEIVER_NONE
        elif names & cs.CLASSMETHOD_DECORATORS:
            binds = cs.DELTA_RECEIVER_CLASS
        else:
            binds = cs.DELTA_RECEIVER_INSTANCE
        return _Convention(bool(names & cs.PROPERTY_DECORATORS), binds, None)
    modifiers = frozenset(definition.modifiers)
    ranks = cs.VISIBILITY_RANKS.get(language, {})
    ranked = [ranks[modifier] for modifier in modifiers if modifier in ranks]
    return _Convention(
        accessor=bool(
            modifiers & {cs.TS_GET_ACCESSOR_KEYWORD, cs.TS_SET_ACCESSOR_KEYWORD}
        ),
        binds=cs.DELTA_RECEIVER_NONE
        if cs.TS_STATIC in modifiers
        else cs.DELTA_RECEIVER_INSTANCE,
        visibility=min(ranked) if ranked else cs.VISIBILITY_DEFAULT.get(language),
    )


def _convention_moves(old: _Convention, new: _Convention) -> list[str]:
    moves: list[str] = []
    if old.accessor != new.accessor:
        moves.append(
            cs.DELTA_CONVENTION_BECAME_ACCESSOR
            if new.accessor
            else cs.DELTA_CONVENTION_NO_LONGER_ACCESSOR
        )
    if old.binds != new.binds:
        if old.binds == cs.DELTA_RECEIVER_NONE:
            moves.append(cs.DELTA_CONVENTION_NO_LONGER_STATIC)
        if old.binds == cs.DELTA_RECEIVER_CLASS:
            moves.append(cs.DELTA_CONVENTION_NO_LONGER_CLASSMETHOD)
        if new.binds == cs.DELTA_RECEIVER_NONE:
            moves.append(cs.DELTA_CONVENTION_BECAME_STATIC)
        if new.binds == cs.DELTA_RECEIVER_CLASS:
            moves.append(cs.DELTA_CONVENTION_BECAME_CLASSMETHOD)
    if (
        old.visibility is not None
        and new.visibility is not None
        and new.visibility < old.visibility
    ):
        moves.append(cs.DELTA_CONVENTION_VISIBILITY_NARROWED)
    return moves


class _SiteForm(NamedTuple):
    """How a call site is written: whether it calls the member, and the
    receiver it names (None where that cannot be read)."""

    called: bool
    receiver: str | None


class _SourceTrees:
    """Each caller's file parsed once, as it stands in the working tree."""

    def __init__(self, repo_root: Path | None) -> None:
        self._repo_root = repo_root
        self._parsers: Mapping[cs.SupportedLanguage, Parser] | None = None
        self._roots: dict[str, Node | None] = {}
        self._sources: dict[str, bytes | None] = {}
        self._py_asts: dict[str, ast.Module | None] = {}

    def source(self, path: str) -> bytes | None:
        if path not in self._sources:
            if self._repo_root is None:
                self._sources[path] = None
            else:
                try:
                    self._sources[path] = (self._repo_root / path).read_bytes()
                except OSError:
                    self._sources[path] = None
        return self._sources[path]

    def python_ast(self, path: str) -> ast.Module | None:
        if path not in self._py_asts:
            raw = self.source(path)
            if raw is None:
                self._py_asts[path] = None
            else:
                try:
                    self._py_asts[path] = ast.parse(raw)
                except (SyntaxError, ValueError):
                    self._py_asts[path] = None
        return self._py_asts[path]

    def root(self, path: str) -> Node | None:
        if path not in self._roots:
            self._roots[path] = self._parse(path)
        return self._roots[path]

    def _parse(self, path: str) -> Node | None:
        language = _language(path)
        if self._repo_root is None or language is None:
            return None
        parsers = self._parsers
        if parsers is None:
            parsers, _queries = load_parsers()
            self._parsers = parsers
        parser = parsers.get(language)
        if parser is None:
            return None
        source = self.source(path)
        if source is None:
            return None
        return parser.parse(
            grammar_bytes(source, language, self._repo_root / path)
        ).root_node


# The member access `receiver.member` per language, by the node type and the
# field naming the member. A Java method invocation is the call itself.
_MEMBER_FIELDS: dict[cs.SupportedLanguage, dict[str, str]] = {
    cs.SupportedLanguage.PYTHON: {cs.TS_PY_ATTRIBUTE: cs.TS_PY_FIELD_ATTRIBUTE},
    cs.SupportedLanguage.JS: {cs.TS_MEMBER_EXPRESSION: cs.FIELD_PROPERTY},
    cs.SupportedLanguage.TS: {cs.TS_MEMBER_EXPRESSION: cs.FIELD_PROPERTY},
    cs.SupportedLanguage.TSX: {cs.TS_MEMBER_EXPRESSION: cs.FIELD_PROPERTY},
    cs.SupportedLanguage.JAVA: {
        cs.TS_METHOD_INVOCATION: cs.FIELD_NAME,
        cs.TS_FIELD_ACCESS: cs.FIELD_FIELD,
    },
}
_CALL_TYPES = frozenset({cs.TS_PY_CALL, cs.TS_CALL_EXPRESSION})
_CONSTRUCTION_TYPES = frozenset(
    {cs.TS_NEW_EXPRESSION, cs.TS_OBJECT_CREATION_EXPRESSION}
)


def _member_access(
    root: Node, site: CallSite, name: str, fields: dict[str, str]
) -> Node | None:
    """The one access to `name` the site's recorded position starts.

    A member call is recorded at its name (issue #3166): the access whose
    member starts there. A graph indexed before that recorded the call's
    first character, which every enclosing link of a chain shares
    (`Cart().total()`), so the access is also found among the nodes
    starting there; two such accesses to the same name are ambiguous.
    """
    assert site.line is not None
    assert site.col is not None
    point = (site.line - 1, site.col)
    node: Node | None = root.descendant_for_point_range(point, point)
    found: list[Node] = []
    while node is not None:
        field = fields.get(node.type)
        member = node.child_by_field_name(field) if field is not None else None
        if (
            member is not None
            and _node_text(member) == name
            and point in (node.start_point, member.start_point)
        ):
            found.append(node)
        node = node.parent
    return found[0] if len(found) == 1 else None


def _is_called(access: Node) -> bool:
    if access.type == cs.TS_METHOD_INVOCATION:
        return True
    # A call's only child that can be a member access is its callee.
    parent = access.parent
    return parent is not None and parent.type in _CALL_TYPES


def _own_receiver(caller: Definition | None) -> str | None:
    """What Java's `this`, or its implicit receiver, is inside `caller`: the
    class in a static method (where Java has no `this`), an instance in any
    other."""
    convention = _convention(caller) if caller is not None else None
    if convention is None:
        return None
    if convention.binds == cs.DELTA_RECEIVER_NONE:
        return cs.DELTA_RECEIVER_CLASS
    return cs.DELTA_RECEIVER_INSTANCE


def _js_this(root: Node, this: Node) -> str | None:
    # An arrow takes `this` from where it is written, though the graph makes
    # it a definition of its own: in a static method it is the class (bot
    # review on PR #3311). A plain function's own `this` is neither. The
    # parsers package is deferred: the CLI imports this module at startup.
    from .parsers.js_ts.utils import this_names_class_at

    names_class = this_names_class_at(root, this.start_byte)
    if names_class is None:
        return None
    return cs.DELTA_RECEIVER_CLASS if names_class else cs.DELTA_RECEIVER_INSTANCE


def _constructs(call: Node, class_name: str) -> bool:
    # `Cart()` builds an instance of the class it names.
    return _node_text(call.child_by_field_name(cs.FIELD_FUNCTION)) == class_name


def _python_local(name: Node, class_name: str) -> str | None:
    # `c = Cart()` then `c.tax(3)`: a name its def binds once, from the
    # class's own construction, holds an instance wherever it is read (PR
    # #3311 review). The parsers package is deferred, as for `_js_this`.
    from .parsers.py.ast_analyzer import sole_bound_call

    call = sole_bound_call(name)
    if call is not None and _constructs(call, class_name):
        return cs.DELTA_RECEIVER_INSTANCE
    return None


def _receiver(
    access: Node,
    root: Node,
    class_name: str,
    language: cs.SupportedLanguage,
    caller: Definition | None,
) -> str | None:
    """The receiver the access names; None where it cannot be told apart,
    such as a variable that may hold an instance or an alias of the class."""
    target = access.child_by_field_name(cs.FIELD_OBJECT)
    if target is None:
        # `total()` inside a Java class: the implicit receiver.
        if language == cs.SupportedLanguage.JAVA:
            return _own_receiver(caller)
        return None
    text = _node_text(target)
    if target.type == cs.TS_IDENTIFIER:
        if text == class_name:
            return cs.DELTA_RECEIVER_CLASS
        if language == cs.SupportedLanguage.PYTHON:
            return {
                cs.PY_KEYWORD_SELF: cs.DELTA_RECEIVER_INSTANCE,
                cs.PY_KEYWORD_CLS: cs.DELTA_RECEIVER_CLASS,
            }.get(text) or _python_local(target, class_name)
        return None
    if target.type == cs.TS_THIS:
        if language in cs.JS_TS_LANGUAGES:
            return _js_this(root, target)
        return _own_receiver(caller)
    if target.type in _CONSTRUCTION_TYPES:
        return cs.DELTA_RECEIVER_INSTANCE
    if target.type == cs.TS_PY_CALL and _constructs(target, class_name):
        return cs.DELTA_RECEIVER_INSTANCE
    return None


def _site_form(
    trees: _SourceTrees, site: CallSite, definition: Definition, after: Snapshot
) -> _SiteForm | None:
    language = _language(site.caller_path)
    fields = _MEMBER_FIELDS.get(language) if language is not None else None
    if fields is None or language is None or site.line is None or site.col is None:
        return None
    root = trees.root(site.caller_path)
    if root is None:
        return None
    access = _member_access(root, site, definition.name, fields)
    if access is None:
        return None
    return _SiteForm(
        called=_is_called(access),
        receiver=_receiver(
            access,
            root,
            _declaring_type(definition),
            language,
            after.definitions.get(site.caller) or after.callers.get(site.caller),
        ),
    )


def _accessor_verdict(
    old: _Convention, new: _Convention, form: _SiteForm | None
) -> str:
    if old.accessor == new.accessor:
        return cs.DELTA_ARITY_OK
    if form is None:
        return cs.DELTA_ARITY_UNKNOWN
    # A read of what was a method may be a callback handed on, and a call
    # of what was a property calls whatever it returned: neither is read.
    if new.accessor:
        return (
            cs.DELTA_CONVENTION_CALLS_ACCESSOR
            if form.called
            else cs.DELTA_ARITY_UNKNOWN
        )
    return cs.DELTA_ARITY_UNKNOWN if form.called else cs.DELTA_CONVENTION_READS_METHOD


def _bound(binds: str, receiver: str) -> bool:
    """Whether a Python call through `receiver` passes one: a class method
    always binds, a static method never, a plain method only through an
    instance (through the class it is a plain function)."""
    if binds == cs.DELTA_RECEIVER_INSTANCE:
        return receiver == cs.DELTA_RECEIVER_INSTANCE
    return binds == cs.DELTA_RECEIVER_CLASS


def _passed_params(params: tuple[str, ...], bound: bool) -> tuple[str, ...] | None:
    # The parameters the call's own arguments fill; None if a bound
    # receiver finds no parameter to take it.
    if not bound:
        return params
    return params[1:] if params else None


def _python_binding_verdict(
    old_def: Definition,
    new_def: Definition,
    old: _Convention,
    new: _Convention,
    form: _SiteForm | None,
) -> str:
    """A receiver bound where it was not, or no longer bound, moves every
    argument one parameter over, which breaks or silently changes the call.
    A refactor that drops `self` as it adds `@staticmethod` keeps the
    parameters the arguments fill, and the call with them."""
    receiver = form.receiver if form is not None else None
    if (
        receiver is None
        or old_def.positional_params is None
        or new_def.positional_params is None
    ):
        return cs.DELTA_ARITY_UNKNOWN
    before = _passed_params(old_def.positional_params, _bound(old.binds, receiver))
    after = _passed_params(new_def.positional_params, _bound(new.binds, receiver))
    if before == after:
        return cs.DELTA_ARITY_OK
    if old_def.positional_params == new_def.positional_params:
        return cs.DELTA_CONVENTION_REBOUND
    # The parameters moved as well: `signature_changes` judges the count.
    return cs.DELTA_ARITY_UNKNOWN


def _binding_verdict(
    old_def: Definition,
    new_def: Definition,
    old: _Convention,
    new: _Convention,
    form: _SiteForm | None,
) -> str:
    if old.binds == new.binds:
        return cs.DELTA_ARITY_OK
    language = _language(new_def.path)
    if language == cs.SupportedLanguage.PYTHON:
        return _python_binding_verdict(old_def, new_def, old, new, form)
    receiver = form.receiver if form is not None else None
    if new.binds == cs.DELTA_RECEIVER_NONE:
        if language not in cs.STATIC_REJECTS_INSTANCE_CALL:
            return cs.DELTA_ARITY_OK
        if receiver is None:
            return cs.DELTA_ARITY_UNKNOWN
        return (
            cs.DELTA_CONVENTION_NEEDS_CLASS
            if receiver == cs.DELTA_RECEIVER_INSTANCE
            else cs.DELTA_ARITY_OK
        )
    if receiver is None:
        return cs.DELTA_ARITY_UNKNOWN
    return (
        cs.DELTA_CONVENTION_NEEDS_INSTANCE
        if receiver == cs.DELTA_RECEIVER_CLASS
        else cs.DELTA_ARITY_OK
    )


def _owner(definition: Definition) -> str:
    return definition.qualified_name.partition(cs.CHAR_PAREN_OPEN)[0].rpartition(
        cs.SEPARATOR_DOT
    )[0]


def _visibility_verdict(
    site: CallSite, definition: Definition, old: _Convention, new: _Convention
) -> str:
    if old.visibility is None or new.visibility is None:
        return cs.DELTA_ARITY_OK
    if new.visibility >= old.visibility:
        return cs.DELTA_ARITY_OK
    owner = _owner(definition) + cs.SEPARATOR_DOT
    if site.caller.partition(cs.CHAR_PAREN_OPEN)[0].startswith(owner):
        return cs.DELTA_ARITY_OK
    if new.visibility > cs.VISIBILITY_PRIVATE:
        # `protected` still reaches a subclass, and in Java the package.
        return cs.DELTA_ARITY_UNKNOWN
    if (
        _language(definition.path) == cs.SupportedLanguage.JAVA
        and site.caller_path == definition.path
    ):
        # Another class nested in the same top-level class keeps access.
        return cs.DELTA_ARITY_UNKNOWN
    return cs.DELTA_CONVENTION_INACCESSIBLE


def _convention_verdict(
    site: CallSite,
    old_def: Definition,
    new_def: Definition,
    old: _Convention,
    new: _Convention,
    form: _SiteForm | None,
) -> str:
    # Bound by name alone, the edge may lead to a same-named method the
    # call never runs.
    if site.resolution not in _DEFINITE_RESOLUTIONS:
        return cs.DELTA_ARITY_UNKNOWN
    verdicts = (
        _accessor_verdict(old, new, form),
        _binding_verdict(old_def, new_def, old, new, form),
        _visibility_verdict(site, new_def, old, new),
    )
    for verdict in verdicts:
        if verdict in _CONVENTION_FINDINGS:
            return verdict
    if cs.DELTA_ARITY_UNKNOWN in verdicts:
        return cs.DELTA_ARITY_UNKNOWN
    return cs.DELTA_ARITY_OK


def _attributes(definition: Definition) -> list[str]:
    return [*(definition.decorators or ()), *(definition.modifiers or ())]


def _moved_site(
    site: CallSite,
    name: str,
    before: Snapshot,
    after: Snapshot,
    trees: _SourceTrees,
) -> CallSite | None:
    """A site drawn before the edit of its file, where it now stands.

    Its caller kept its shape, so the site moved with the caller's first
    line; it still stands only if the edited source accesses `name` there.
    """
    old_caller = before.definitions.get(site.caller)
    new_caller = after.definitions.get(site.caller)
    language = _language(site.caller_path)
    fields = _MEMBER_FIELDS.get(language) if language is not None else None
    if (
        old_caller is None
        or new_caller is None
        or old_caller.fingerprint != new_caller.fingerprint
        or fields is None
        or site.line is None
        or site.col is None
    ):
        return None
    moved = site._replace(
        line=site.line + new_caller.start_line - old_caller.start_line
    )
    root = trees.root(site.caller_path)
    if root is None or _member_access(root, moved, name, fields) is None:
        return None
    return moved


def _through_own_receiver(site: CallSite, name: str, trees: _SourceTrees) -> bool:
    """Whether the call goes through its caller's own `this` (Python's
    `self` or `cls`, Java's implicit receiver), which names the caller's
    class wherever the class is not changed."""
    language = _language(site.caller_path)
    fields = _MEMBER_FIELDS.get(language) if language is not None else None
    if fields is None or site.line is None or site.col is None:
        return False
    root = trees.root(site.caller_path)
    access = _member_access(root, site, name, fields) if root is not None else None
    if access is None:
        return False
    target = access.child_by_field_name(cs.FIELD_OBJECT)
    if target is None:
        return language == cs.SupportedLanguage.JAVA
    if target.type == cs.TS_THIS:
        return True
    return (
        language == cs.SupportedLanguage.PYTHON
        and target.type == cs.TS_IDENTIFIER
        and _node_text(target) in (cs.PY_KEYWORD_SELF, cs.PY_KEYWORD_CLS)
    )


def _reaches(site: CallSite, qn: str, accessor: bool) -> bool:
    # A JS/TS getter read is a REFERENCES edge: the read runs the getter but
    # is no call, and the edit breaks it all the same (bot review on PR #3311).
    if site.callee != qn:
        return False
    return site.rel == cs.RelationshipType.CALLS.value or (
        accessor and site.rel == cs.RelationshipType.REFERENCES.value
    )


def _py_binds_other_than(node: ast.AST, name: str) -> bool:
    if isinstance(node, ast.Name):
        return node.id == name and isinstance(node.ctx, ast.Store | ast.Del)
    if isinstance(node, ast.arg):
        return node.arg == name
    if isinstance(
        node,
        ast.FunctionDef
        | ast.AsyncFunctionDef
        | ast.ExceptHandler
        | ast.MatchAs
        | ast.MatchStar,
    ):
        return node.name == name
    return isinstance(node, ast.MatchMapping) and node.rest == name


def _py_top_level_import_matches(parsed: ast.Module, name: str, line: int) -> bool:
    matched = [
        stmt
        for stmt in parsed.body
        if isinstance(stmt, ast.Import | ast.ImportFrom)
        and stmt.lineno <= line <= (stmt.end_lineno or stmt.lineno)
        and any(
            (alias.asname or alias.name.split(cs.SEPARATOR_DOT)[0]) == name
            for alias in stmt.names
        )
    ]
    return len(matched) == 1


def _py_top_level_class_matches(parsed: ast.Module, name: str, line: int) -> bool:
    matched = [
        stmt
        for stmt in parsed.body
        if isinstance(stmt, ast.ClassDef) and stmt.name == name and stmt.lineno == line
    ]
    return len(matched) == 1


_PY_COMP_NODES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _py_spans_line(node: ast.AST, site_line: int) -> bool:
    start = getattr(node, "lineno", None)
    end = getattr(node, "end_lineno", None)
    return isinstance(start, int) and isinstance(end, int) and start <= site_line <= end


def _py_walrus_targets(node: ast.AST) -> Iterator[ast.AST]:
    for child in ast.walk(node):
        if isinstance(child, ast.NamedExpr):
            yield child.target


def _py_enclosing_child_scope(
    body: list[ast.stmt], site_line: int
) -> ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | None:
    for stmt in body:
        if isinstance(
            stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        ) and _py_spans_line(stmt, site_line):
            return stmt
    return None


def _py_function_header_nodes(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[ast.AST]:
    return [
        *node.decorator_list,
        *node.args.defaults,
        *(d for d in node.args.kw_defaults if d is not None),
    ]


def _py_scope_children(
    node: ast.AST, site_line: int
) -> tuple[bool, list[ast.AST], bool]:
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        children = _py_function_header_nodes(node)
        if _py_spans_line(node, site_line):
            children.extend([node.args, *node.body])
        return True, children, True
    if isinstance(node, ast.ClassDef):
        children: list[ast.AST] = [*node.decorator_list, *node.bases, *node.keywords]
        if _py_spans_line(node, site_line):
            nested = _py_enclosing_child_scope(node.body, site_line)
            children.extend([nested] if nested is not None else node.body)
        return True, children, True
    if isinstance(node, ast.Lambda):
        children = [
            *node.args.defaults,
            *(d for d in node.args.kw_defaults if d is not None),
        ]
        if _py_spans_line(node, site_line):
            children.extend([node.args, node.body])
        return True, children, False
    return False, [], True


def _py_affecting_nodes(root: ast.AST, site_line: int) -> Iterator[ast.AST]:
    stack: list[ast.AST] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, _PY_COMP_NODES):
            if _py_spans_line(node, site_line):
                stack.extend(ast.iter_child_nodes(node))
            else:
                yield from _py_walrus_targets(node)
            continue
        handled, children, yield_self = _py_scope_children(node, site_line)
        if handled:
            if yield_self:
                yield node
            stack.extend(children)
            continue
        if isinstance(node, ast.AnnAssign) and node.value is None:
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _py_has_global_mutation(parsed: ast.Module, name: str) -> bool:
    return any(
        isinstance(node, ast.Global) and name in node.names for node in ast.walk(parsed)
    )


def _py_alias_effect(node: ast.alias, name: str) -> str | None:
    if node.name == "*":
        return "conflict"
    if (node.asname or node.name.split(cs.SEPARATOR_DOT)[0]) == name:
        return "import"
    return None


def _py_count_affecting_bindings(
    parsed: ast.Module, name: str, site_line: int
) -> tuple[int, int] | None:
    imports = 0
    classes = 0
    for node in _py_affecting_nodes(parsed, site_line):
        if isinstance(node, ast.alias):
            effect = _py_alias_effect(node, name)
            if effect == "conflict":
                return None
            if effect == "import":
                imports += 1
        elif isinstance(node, ast.ClassDef) and node.name == name:
            classes += 1
        elif _py_binds_other_than(node, name):
            return None
    return imports, classes


def _py_name_is_uniquely_bound(
    parsed: ast.Module,
    name: str,
    site_line: int,
    *,
    class_line: int | None = None,
    import_line: int | None = None,
) -> bool:
    if class_line is not None and not _py_top_level_class_matches(
        parsed, name, class_line
    ):
        return False
    if import_line is not None and not _py_top_level_import_matches(
        parsed, name, import_line
    ):
        return False
    if _py_has_global_mutation(parsed, name):
        return False
    counts = _py_count_affecting_bindings(parsed, name, site_line)
    if counts is None:
        return False
    imports, classes = counts
    return imports == int(import_line is not None) and classes == int(
        class_line is not None
    )


def _py_imported_class_targets(
    caller_path: str,
    definition: Definition,
    class_name: str,
    site_line: int,
    before: Snapshot,
    after: Snapshot,
    parsed: ast.Module,
) -> set[str]:
    targets: set[str] = set()
    prior_named = {
        (b.module_path, b.imported_name, b.bound)
        for b in before.bindings
        if b.importer_path == caller_path
    }
    for b in after.bindings:
        if (
            b.importer_path == caller_path
            and b.module_path == definition.path
            and b.imported_name == class_name
            and (b.module_path, b.imported_name, b.bound) in prior_named
            and b.line is not None
            and _py_name_is_uniquely_bound(
                parsed, b.bound, site_line, import_line=b.line
            )
        ):
            targets.add(b.bound)
    prior_modules = {
        (b.module_path, b.bound)
        for b in before.module_bindings
        if b.importer_path == caller_path and not b.imported_name
    }
    for b in after.module_bindings:
        if (
            b.importer_path == caller_path
            and b.module_path == definition.path
            and not b.imported_name
            and (b.module_path, b.bound) in prior_modules
            and b.line is not None
            and _py_name_is_uniquely_bound(
                parsed, b.bound, site_line, import_line=b.line
            )
        ):
            targets.add(f"{b.bound}{cs.SEPARATOR_DOT}{class_name}")
    return targets


def _py_proven_class_targets(
    caller_path: str,
    definition: Definition,
    site_line: int,
    before: Snapshot,
    after: Snapshot,
    parsed: ast.Module,
) -> frozenset[str]:
    owner_qn = _owner(definition)
    class_name = _declaring_type(definition)
    if not class_name or owner_qn not in after.definitions:
        return frozenset()
    if caller_path != definition.path:
        return frozenset(
            _py_imported_class_targets(
                caller_path, definition, class_name, site_line, before, after, parsed
            )
        )
    owner_def = after.definitions[owner_qn]
    if _py_name_is_uniquely_bound(
        parsed, class_name, site_line, class_line=owner_def.start_line
    ):
        return frozenset({class_name})
    return frozenset()


def _reestablished_python_receiver(
    site: CallSite,
    definition: Definition,
    before: Snapshot,
    after: Snapshot,
    trees: _SourceTrees,
) -> bool:
    """Whether a carried-over Python site in an edited caller file still
    targets `definition`'s class through a proven class or construction
    receiver (e.g. `Cart().total`, `c = Cart(); c.total`, `cart.Cart().total`)."""
    if _language(site.caller_path) != cs.SupportedLanguage.PYTHON or site.line is None:
        return False
    fields = _MEMBER_FIELDS.get(cs.SupportedLanguage.PYTHON)
    root = trees.root(site.caller_path)
    parsed = trees.python_ast(site.caller_path)
    if fields is None or root is None or parsed is None:
        return False
    access = _member_access(root, site, definition.name, fields)
    target = access.child_by_field_name(cs.FIELD_OBJECT) if access is not None else None
    if target is None:
        return False
    targets = _py_proven_class_targets(
        site.caller_path, definition, site.line, before, after, parsed
    )
    if not targets:
        return False
    if target.type == cs.TS_PY_CALL:
        return _node_text(target.child_by_field_name(cs.FIELD_FUNCTION)) in targets
    if target.type == cs.TS_PY_ATTRIBUTE:
        return _node_text(target) in targets
    if target.type != cs.TS_IDENTIFIER:
        return False
    if _node_text(target) in targets:
        return True
    from .parsers.py.ast_analyzer import sole_bound_call

    call = sole_bound_call(target)
    return (
        call is not None
        and _node_text(call.child_by_field_name(cs.FIELD_FUNCTION)) in targets
    )


def _rebind_carried_site(
    site: CallSite,
    current: CallSite,
    qn: str,
    before: Snapshot,
    after: Snapshot,
    trees: _SourceTrees,
) -> tuple[CallSite, bool]:
    definition = after.definitions[qn]
    if _through_own_receiver(current, definition.name, trees):
        if _chain(site.caller, before.bases) != _chain(current.caller, after.bases):
            return current._replace(resolution=cs.EdgeResolution.HEURISTIC.value), False
        return current, site.resolution in _DEFINITE_RESOLUTIONS
    if site.caller_path not in after.paths:
        return current, False
    if site.resolution in _DEFINITE_RESOLUTIONS and _reestablished_python_receiver(
        current, definition, before, after, trees
    ):
        return current, True
    # A matching fingerprint can hide a receiver rename. An edited
    # call through an `any` parameter may have no new edge at all,
    # leaving only this old drawing to judge (#3635).
    return current._replace(resolution=cs.EdgeResolution.HEURISTIC.value), False


def _calls_into(
    qn: str,
    before: Snapshot,
    after: Snapshot,
    trees: _SourceTrees,
    accessor: tuple[bool, bool],
) -> list[CallSite]:
    """The call sites of `qn`, after the edit and before it.

    A caller still makes the call it made, though the re-bound graph may no
    longer draw it: a Python property read is a call edge only while it is
    a property, a getter read a reference only while it is a getter. A site
    in an edited file is recorded where it stood before the edit, so it is
    moved to where it stands now, also in the file that defines `qn` (bot
    review on PR #3311). `accessor` says whether `qn` was one before the
    edit and after it.
    """
    was_accessor, is_accessor = accessor
    drawn = [site for site in after.sites if _reaches(site, qn, is_accessor)]
    name = after.definitions[qn].name
    # A definite binding a call had still names what it runs while the call
    # is the call it was and goes through its caller's own `this`: that
    # names the caller's class, so the binding holds while no class above
    # it changed its bases. Once one did (`extends Cart` can now read
    # `extends Tart` though every method keeps its shape), the binding is
    # a guess: the call may now run another class's method. Any other
    # receiver can come to name something else through an edit the graph
    # keeps no trace of, a local renamed or a factory's new return type
    # (bot reviews on PR #3632), unless its receiver still names a proven
    # class or direct construction in the post-edit tree.
    unchanged: set[CallSite] = set()
    for site in before.sites:
        if not _reaches(site, qn, was_accessor):
            continue
        current = (
            _moved_site(site, name, before, after, trees)
            if site.caller_path in after.paths
            else site
        )
        if current is None:
            continue
        current, kept = _rebind_carried_site(site, current, qn, before, after, trees)
        if kept:
            unchanged.add(current)
        drawn.append(current)
    # One site per position: a call the edit left alone is drawn before and
    # after it, and a Python property read as a call and a reference both;
    # the call edge is the one judged. Of the two drawings of an unchanged
    # call, the definite binding is judged: the edit can cost the re-bound
    # edge its `exact` (`this.scale(2)` once `scale` turns static, issue
    # #3628), and the call reached `qn` as surely as before. Otherwise the
    # binding after the edit is (bot review on PR #3632).
    drawn.sort(
        key=lambda site: (
            site.rel != cs.RelationshipType.CALLS.value,
            site not in unchanged,
        )
    )
    sites: dict[tuple[str, str, int | None, int | None], CallSite] = {}
    for site in drawn:
        sites.setdefault((site.caller, site.caller_path, site.line, site.col), site)
    return list(sites.values())


def _convention_changes(
    before: Snapshot,
    after: Snapshot,
    symbols: SymbolDelta,
    repo_root: Path | None,
) -> list[ConventionChange]:
    """Changed methods whose decorators or modifiers changed how they are
    called, with a verdict per call site (issue #3259)."""
    trees = _SourceTrees(repo_root)
    out: list[ConventionChange] = []
    for qn in symbols["changed"]:
        old_def, new_def = before.definitions[qn], after.definitions[qn]
        old, new = _convention(old_def), _convention(new_def)
        moves = _convention_moves(old, new) if old and new else []
        if old is None or new is None or not moves:
            continue
        sites = [
            ConventionAtSite(
                caller=site.caller,
                path=site.caller_path,
                line=site.line,
                col=site.col,
                verdict=_convention_verdict(
                    site,
                    old_def,
                    new_def,
                    old,
                    new,
                    _site_form(trees, site, new_def, after),
                ),
            )
            for site in _calls_into(
                qn, before, after, trees, (old.accessor, new.accessor)
            )
        ]
        out.append(
            ConventionChange(
                qualified_name=qn,
                path=new_def.path,
                before=_attributes(old_def),
                after=_attributes(new_def),
                changes=moves,
                sites=sorted(
                    sites,
                    key=lambda s: (s["path"], s["line"] or 0, s["col"] or 0),
                ),
            )
        )
    return out


# --- new duplicates -----------------------------------------------------------


class _Shape(NamedTuple):
    qualified_name: str
    path: str
    start_line: int
    fingerprint: str
    nodes: int
    branches: frozenset[str]


def _shape(row: ResultRow) -> _Shape:
    return _Shape(
        qualified_name=_text(row.get(cs.KEY_QUALIFIED_NAME)),
        path=_text(row.get(cs.KEY_PATH)),
        start_line=_int(row.get(cs.KEY_START_LINE)),
        fingerprint=_text(row.get(cs.KEY_AST_FINGERPRINT)),
        nodes=_int(row.get(cs.KEY_AST_FINGERPRINT_NODES)),
        branches=frozenset(_strings(row.get(cs.KEY_AST_BRANCH_FINGERPRINTS))),
    )


def _match_duplicate_shapes(
    candidate: _Shape, other: _Shape, threshold: float
) -> tuple[str, float] | None:
    if other.qualified_name == candidate.qualified_name:
        return None
    if other.fingerprint == candidate.fingerprint:
        return cs.KIND_EXACT, 1.0
    if not candidate.branches or not other.branches:
        return None
    similarity = _jaccard(candidate.branches, other.branches)
    if similarity >= threshold:
        return cs.KIND_SIMILAR, similarity
    return None


def _best_duplicate_match(
    candidate: _Shape,
    shapes: list[_Shape],
    fresh_set: set[str],
    threshold: float,
) -> tuple[float, _Shape, str] | None:
    """The most similar prior shape `candidate` duplicates, if any."""
    best: tuple[float, _Shape, str] | None = None
    for other in shapes:
        found = _match_duplicate_shapes(candidate, other, threshold)
        # An existing symbol is the original; a fresh one is at best a
        # peer, reported once from the lexically earlier side.
        if found is None or (
            other.qualified_name in fresh_set
            and other.qualified_name < candidate.qualified_name
        ):
            continue
        kind, similarity = found
        if best is None or similarity > best[0]:
            best = (similarity, other, kind)
    return best


def _new_duplicate(
    candidate: _Shape, other: _Shape, kind: str, similarity: float
) -> NewDuplicate:
    return NewDuplicate(
        qualified_name=candidate.qualified_name,
        path=candidate.path,
        start_line=candidate.start_line,
        kind=kind,
        similarity=round(similarity, 3),
        original=DuplicateOriginal(
            qualified_name=other.qualified_name,
            path=other.path,
            start_line=other.start_line,
        ),
    )


def _new_duplicates(
    fetch_all: QueryFn,
    project_name: str,
    fresh: Iterable[str],
    longer_project_prefixes: tuple[str, ...] = (),
    threshold: float = cs.DUPLICATES_DEFAULT_THRESHOLD,
    min_nodes: int = cs.DUPLICATES_DEFAULT_MIN_NODES,
) -> list[NewDuplicate]:
    fresh_set = set(fresh)
    if not fresh_set:
        return []
    rows = [
        row
        for row in fetch_all(
            cq.CYPHER_DUPLICATE_FINGERPRINTS,
            {
                cs.KEY_PROJECT_PREFIX: _prefix(project_name),
                cs.KEY_LONGER_PROJECT_PREFIXES: list(longer_project_prefixes),
            },
        )
        if not _has_longer_project_owner(
            _text(row.get(cs.KEY_QUALIFIED_NAME)), longer_project_prefixes
        )
    ]
    shapes = [
        s for s in (_shape(r) for r in rows) if s.fingerprint and s.nodes >= min_nodes
    ]
    out: list[NewDuplicate] = []
    for candidate in shapes:
        if candidate.qualified_name not in fresh_set:
            continue
        best = _best_duplicate_match(candidate, shapes, fresh_set, threshold)
        if best is not None:
            similarity, other, kind = best
            out.append(_new_duplicate(candidate, other, kind, similarity))
    return sorted(out, key=lambda d: (d["path"], d["start_line"], d["qualified_name"]))


# --- import cycles ------------------------------------------------------------


class _TarjanState:
    """The bookkeeping Tarjan's algorithm carries between its two phases."""

    def __init__(self) -> None:
        self.index: dict[str, int] = {}
        self.low: dict[str, int] = {}
        self.on_stack: set[str] = set()
        self.stack: list[str] = []
        self.counter = 0

    def enter(self, node: str) -> None:
        """Number `node` and push it onto the current path."""
        self.index[node] = self.low[node] = self.counter
        self.counter += 1
        self.stack.append(node)
        self.on_stack.add(node)

    def pop_component(self, root: str) -> frozenset[str]:
        """Unwind the path down to `root`, which closes one SCC."""
        component: set[str] = set()
        while True:
            member = self.stack.pop()
            self.on_stack.discard(member)
            component.add(member)
            if member == root:
                return frozenset(component)


def _tarjan_descend(
    state: _TarjanState,
    graph: dict[str, frozenset[str]],
    work: list[tuple[str, Iterator[str]]],
    node: str,
    child: str,
) -> None:
    """Follow one edge: recurse into an unseen child, else relax the low-link."""
    if child not in state.index:
        state.enter(child)
        work.append((child, iter(sorted(graph.get(child, ())))))
    elif child in state.on_stack:
        state.low[node] = min(state.low[node], state.index[child])


def strongly_connected(graph: dict[str, frozenset[str]]) -> list[frozenset[str]]:
    """Tarjan's SCCs, iteratively (a module graph can be thousands deep)."""
    state = _TarjanState()
    out: list[frozenset[str]] = []
    for root in sorted(graph):
        if root in state.index:
            continue
        work: list[tuple[str, Iterator[str]]] = [
            (root, iter(sorted(graph.get(root, ()))))
        ]
        state.enter(root)
        while work:
            node, children = work[-1]
            child = next(children, None)
            if child is not None:
                _tarjan_descend(state, graph, work, node, child)
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                state.low[parent] = min(state.low[parent], state.low[node])
            if state.low[node] == state.index[node]:
                out.append(state.pop_component(node))
    return out


def _cycles(graph: dict[str, frozenset[str]]) -> set[frozenset[str]]:
    return {
        component
        for component in strongly_connected(graph)
        if len(component) > 1
        or any(member in graph.get(member, ()) for member in component)
    }


def import_cycles(graph: dict[str, frozenset[str]]) -> set[frozenset[str]]:
    """The cyclic strongly connected components of a module import graph.

    `move` checks a planned move against these before touching a file.
    """
    return _cycles(graph)


def _new_import_cycles(before: Snapshot, after: Snapshot) -> list[list[str]]:
    touched = {qn for qn, path in after.module_paths.items() if path in after.paths}
    touched |= {qn for qn, path in before.module_paths.items() if path in before.paths}
    fresh = _cycles(after.eager_imports) - _cycles(before.eager_imports)
    return sorted(sorted(component) for component in fresh if component & touched)


# --- tests reaching -----------------------------------------------------------


class _Reach(NamedTuple):
    depth: dict[str, int]
    through: dict[str, str]
    nodes: dict[_NodeId, PropertyDict]


class _GoneCaller(NamedTuple):
    """A caller still naming a symbol the edit renamed or removed."""

    target: str
    path: str


def _gone_caller_rows(
    fetch_all: QueryFn,
    prefix: str,
    gone_callers: Mapping[str, _GoneCaller],
    longer_project_prefixes: tuple[str, ...],
) -> list[ResultRow]:
    """The first hop the re-ingested graph can no longer show (issue #2903).

    A caller of a renamed or removed symbol lost its edge with the target, so
    no `CALLS` row leads to it any more; it is a caller at depth 1 through
    the old name all the same, and the tests behind it are the ones that now
    fail. Its node is looked up for the test check, and one the definition
    lookup does not return (a module-level call) keeps the caller's own path.
    """
    if not gone_callers:
        return []
    found = {
        _text(row.get(cs.KEY_QUALIFIED_NAME)): row
        for row in fetch_all(
            cq.CYPHER_DELTA_DEFINITIONS_BY_QN,
            {
                cs.KEY_PROJECT_PREFIX: prefix,
                cs.KEY_LONGER_PROJECT_PREFIXES: list(longer_project_prefixes),
                cs.KEY_QNS: sorted(gone_callers),
            },
        )
    }
    return [
        {
            **found.get(qn, {cs.KEY_PATH: gone.path}),
            cs.KEY_QUALIFIED_NAME: qn,
            cs.KEY_TO_QN: gone.target,
        }
        for qn, gone in sorted(gone_callers.items())
    ]


def _walk_callers(
    fetch_all: QueryFn,
    prefix: str,
    targets: set[str],
    longer_project_prefixes: tuple[str, ...],
    gone_callers: Mapping[str, _GoneCaller] | None = None,
) -> _Reach:
    """Multi-source backward BFS, one indexed query per hop.

    The cost is proportional to what is reached rather than to the project:
    a project-wide reverse call graph costs more to build than most deltas
    take in total.
    """
    depth = dict.fromkeys(targets, 0)
    through = {qn: qn for qn in targets}
    nodes: dict[_NodeId, PropertyDict] = {}
    frontier = sorted(targets)
    first_hop_extra = _gone_caller_rows(
        fetch_all, prefix, gone_callers or {}, longer_project_prefixes
    )
    for hop in range(1, cs.DELTA_REACH_MAX_DEPTH + 1):
        rows = [
            *(
                fetch_all(
                    cq.CYPHER_DELTA_CALLERS_OF,
                    {
                        cs.KEY_PROJECT_PREFIX: prefix,
                        cs.KEY_LONGER_PROJECT_PREFIXES: list(longer_project_prefixes),
                        cs.KEY_QNS: frontier,
                    },
                )
                if frontier
                else []
            ),
            *(first_hop_extra if hop == 1 else []),
        ]
        if not rows:
            break
        next_frontier: list[str] = []
        for row in sorted(
            rows,
            key=lambda r: (
                _text(r.get(cs.KEY_QUALIFIED_NAME)),
                _text(r.get(cs.KEY_TO_QN)),
            ),
        ):
            qn = _text(row.get(cs.KEY_QUALIFIED_NAME))
            if not qn or qn in depth:
                continue
            depth[qn] = hop
            through[qn] = _text(row.get(cs.KEY_TO_QN))
            nodes[(_text(row.get(cs.KEY_LABEL)), qn)] = _node_props(row)
            next_frontier.append(qn)
        frontier = next_frontier
    return _Reach(depth, through, nodes)


def _rust_inputs(
    fetch_all: QueryFn,
    prefix: str,
    reached: dict[_NodeId, PropertyDict],
    longer_project_prefixes: tuple[str, ...],
) -> tuple[set[str], dict[str, list[tuple[int, int]]]]:
    rust_paths = sorted(
        {
            str(props.get(cs.KEY_PATH))
            for props in reached.values()
            if str(props.get(cs.KEY_PATH, "")).endswith(cs.EXT_RS)
        }
    )
    if not rust_paths:
        return set(), {}
    modules: dict[_NodeId, PropertyDict] = {}
    for row in fetch_all(
        cq.CYPHER_DELTA_RUST_MODULES,
        {
            cs.KEY_PROJECT_PREFIX: prefix,
            cs.KEY_LONGER_PROJECT_PREFIXES: list(longer_project_prefixes),
        },
    ):
        qn = _text(row.get(cs.KEY_QUALIFIED_NAME))
        if qn:
            modules[(_text(row.get(cs.KEY_LABEL)), qn)] = _node_props(row)
    functions: dict[_NodeId, PropertyDict] = {}
    for row in fetch_all(
        cq.CYPHER_DELTA_RUST_TEST_FNS,
        {
            cs.KEY_PROJECT_PREFIX: prefix,
            cs.KEY_LONGER_PROJECT_PREFIXES: list(longer_project_prefixes),
            cs.CYPHER_PARAM_PATHS: rust_paths,
        },
    ):
        qn = _text(row.get(cs.KEY_QUALIFIED_NAME))
        if qn:
            functions[(_text(row.get(cs.KEY_LABEL)), qn)] = _node_props(row)
    return _rust_test_modules_from_nodes(modules), _rust_test_fn_spans(functions)


def _tests_reaching(
    fetch_all: QueryFn,
    project_name: str,
    targets: Iterable[str],
    longer_project_prefixes: tuple[str, ...] | None = None,
    gone_callers: Mapping[str, _GoneCaller] | None = None,
) -> list[TestReach]:
    prefix = _prefix(project_name)
    longer_prefixes = (
        _longer_project_prefixes(fetch_all, project_name)
        if longer_project_prefixes is None
        else longer_project_prefixes
    )
    reach = _walk_callers(
        fetch_all, prefix, set(targets), longer_prefixes, gone_callers
    )
    rust_modules, rust_spans = _rust_inputs(
        fetch_all, prefix, reach.nodes, longer_prefixes
    )
    out: list[TestReach] = []
    for (_label, raw_qn), props in reach.nodes.items():
        qn = str(raw_qn)
        path = str(props.get(cs.KEY_PATH) or "")
        if _is_test_symbol(props, qn, path, rust_modules, rust_spans):
            out.append(
                TestReach(
                    qualified_name=qn,
                    path=path or None,
                    depth=reach.depth[qn],
                    through=reach.through[qn],
                )
            )
    return sorted(out, key=lambda r: (r["depth"], r["qualified_name"]))


# --- the delta ----------------------------------------------------------------


# A site links its callee by a call or by a reference to it, and which one a
# site is recorded as can follow its spelling alone: `{ pad }` references
# `pad`, `{ pad: padLeft }` calls `padLeft` (issue #3252). An edit keeps
# a link whichever kind it lands as, so the count takes both.
_INBOUND_LINKS = frozenset(
    {cs.RelationshipType.CALLS.value, cs.RelationshipType.REFERENCES.value}
)


def _inbound_calls(snap: Snapshot) -> int:
    return sum(
        1
        for site in snap.sites
        if site.rel in _INBOUND_LINKS and site.callee in snap.definitions
    )


def structural_delta(
    fetch_all: QueryFn,
    project_name: str,
    before: Snapshot,
    after: Snapshot,
    report: ReingestReport | None = None,
    repo_root: Path | None = None,
    declared_renames: frozenset[tuple[str, str]] = frozenset(),
    *,
    longer_project_prefixes: tuple[str, ...] | None = None,
    reshaped_renames: frozenset[tuple[str, str]] = frozenset(),
    base_source: Callable[[str], bytes | None] | None = None,
) -> StructuralDelta:
    """Diff two snapshots of the same paths, then look up what they touch.

    `declared_renames` are pairs the CALLER applied and therefore knows. They
    are needed only where the snapshots cannot show identity -- an empty
    container -- and are empty for a plain write, which really is inferring.
    `reshaped_renames` are pairs whose body the caller rewrote on purpose,
    so their shapes no longer match.
    """
    started = time.perf_counter()
    longer_prefixes = (
        _longer_project_prefixes(fetch_all, project_name)
        if longer_project_prefixes is None
        else longer_project_prefixes
    )
    symbols = _symbols(before, after, declared_renames, reshaped_renames)
    # A decorator or modifier change leaves the body a duplicate is made of
    # as it was, so only a reshaped symbol can be a new duplicate.
    fresh = set(symbols["added"]) | {
        qn
        for qn in symbols["changed"]
        if _reshaped(before.definitions[qn], after.definitions[qn])
    }
    fresh |= {r["new"] for r in symbols["renamed"]}
    # A re-parsed file was edited: every symbol it defines may behave
    # differently even when its skeleton and signature did not move, so
    # the tests to run are those reaching any of them.
    touched = fresh | {
        qn for qn, d in after.definitions.items() if d.path in after.paths
    }
    load = _module_loader(
        fetch_all,
        {
            cs.KEY_PROJECT_PREFIX: _prefix(project_name),
            cs.KEY_LONGER_PROJECT_PREFIXES: list(longer_prefixes),
        },
    )
    after_bindings = _AfterBindings(
        after,
        set(symbols["removed"]) | {r["old"] for r in symbols["renamed"]},
        load,
        repo_root,
    )
    dangling = _dangling(
        before,
        after,
        symbols,
        repo_root,
        # What the project's modules still bind after the edit, read
        # lazily, as the importer check reads it.
        after_bindings,
    )
    gone_callers = {
        d["caller"]: _GoneCaller(target=d["target"], path=d["path"]) for d in dangling
    }
    return StructuralDelta(
        paths=sorted(before.paths | after.paths),
        reparsed=list(report.reparsed) if report else [],
        affected=list(report.affected) if report else [],
        removed_files=list(report.removed) if report else [],
        symbols=symbols,
        dangling_callers=dangling,
        dangling_importers=_dangling_importers(before, after, symbols, repo_root, load),
        signature_changes=_signature_changes(
            before, after, symbols, repo_root, fetch_all, project_name
        ),
        convention_changes=_convention_changes(before, after, symbols, repo_root),
        arity_findings=_arity_findings(after, repo_root),
        new_duplicates=_new_duplicates(fetch_all, project_name, fresh, longer_prefixes),
        new_import_cycles=_new_import_cycles(before, after),
        stale_importers=_stale_importers(after, symbols),
        tests_reaching=_tests_reaching(
            fetch_all, project_name, touched, longer_prefixes, gone_callers
        )
        if touched or gone_callers
        else [],
        parse_errors=[],
        unresolved_references=_unresolved_references(
            before,
            after,
            symbols,
            after_bindings,
            repo_root,
            base_source,
            skipped=frozenset(report.skipped) if report else frozenset(),
        ),
        call_sites=SiteCounts(
            before=_inbound_calls(before), after=_inbound_calls(after)
        ),
        reingest_ms=round(report.elapsed_ms, 1) if report else 0.0,
        delta_ms=round((time.perf_counter() - started) * 1000, 1),
    )


def _module_of(qualified_name: str) -> str:
    """The module a symbol's qualified name sits in, or "" if it has none."""
    head, sep, _tail = qualified_name.rpartition(cs.SEPARATOR_DOT)
    return head if sep else ""


def _stale_importers(after: Snapshot, symbols: SymbolDelta) -> list[StaleImporter]:
    """Importers still naming a module every moved symbol has left.

    A MOVE is a rename whose module segment changed; a plain rename keeps the
    module and is not one, so it contributes no vacated module and this
    returns empty for it. That is what keeps the check specific to moves
    without the contract having to say so (#1825).

    "Vacated" is the load-bearing word. A module that still defines anything
    is a legitimate import target, so only a module the moved symbols left
    EMPTY counts -- otherwise moving one helper out of a busy module would
    report every importer of its remaining siblings.
    """
    vacated: set[str] = set()
    moved_names: dict[str, set[str]] = {}
    for renamed in symbols["renamed"]:
        old_qn = str(renamed["old"])
        old_module = _module_of(old_qn)
        new_module = _module_of(str(renamed["new"]))
        if old_module and old_module != new_module:
            vacated.add(old_module)
            moved_names.setdefault(old_module, set()).add(
                old_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
            )
    if not vacated:
        return []
    # Anything the graph still defines under a vacated module means the module
    # is alive and importing it is correct.
    still_defined = {
        _module_of(qn) for qn in after.definitions if _module_of(qn) in vacated
    }
    vacated -= still_defined
    if not vacated:
        return []
    stale: list[StaleImporter] = []
    for importer, targets in after.imports.items():
        # One entry per IMPORTER, not per stale target: the finding is that
        # this module still points at somewhere the move emptied, and naming
        # the same importer once per vacated target would repeat it.
        if not any(
            _imports_what_left(after, importer, target, moved_names[target])
            for target in targets & vacated
        ):
            continue
        stale.append(
            StaleImporter(
                importer=importer,
                path=after.module_paths.get(importer, ""),
                line=0,
            )
        )
    return sorted(stale, key=lambda entry: (entry["path"], entry["importer"]))


def _imports_what_left(
    after: Snapshot, importer: str, target: str, moved: set[str]
) -> bool:
    """Whether `importer`'s import of the vacated `target` can reach a moved name.

    The graph has no node for a module constant, so a module left holding
    only `TAX_RATE = 0.2` reads as vacated; the moved function's own
    `from old import TAX_RATE` then failed the move it was carried for.
    Only a named import of something that did NOT move is cleared; a
    whole-module import, or one the graph recorded without names, may still
    reach the moved symbol and stays stale. So does a wildcard (`from old
    import *`, recorded as `*`), unless the vacated module imports every
    moved name back for the star to carry. A `from pkg import util` binds
    the module itself under its last segment, so `util.helper()` still
    reaches the moved name through it and that import stays stale too
    (bot review).
    """
    names = {
        name for (src, dst, name) in after.imported if src == importer and dst == target
    }
    if cs.IMPORTED_NAME_WILDCARD in names:
        kept = {name for (src, _dst, name) in after.imported if src == target}
        if not moved <= kept:
            return True
    leaf = target.rpartition(cs.SEPARATOR_DOT)[2]
    return not names or "" in names or leaf in names or bool(names & moved)


def observe(
    fetch_all: QueryFn,
    project_name: str,
    paths: Iterable[str],
    apply: Callable[[], ReingestReport],
    repo_root: Path | None = None,
    declared_renames: frozenset[tuple[str, str]] = frozenset(),
    base_source: Callable[[str], bytes | None] | None = None,
    reshaped_renames: frozenset[tuple[str, str]] = frozenset(),
) -> StructuralDelta:
    """Snapshot `paths`, run `apply` (the scoped re-ingest), snapshot, diff.

    The caller holds whatever lock serialises graph writes; both reads and
    the re-ingest must see one generation of the graph. `base_source` reads
    a path's content before the edit (None for a file that had none): with
    it, a file the edit left unparsable is reported in `parse_errors`.
    """
    path_list = sorted(set(paths))
    started = time.perf_counter()
    longer_prefixes = _longer_project_prefixes(fetch_all, project_name)
    before = snapshot(
        fetch_all,
        project_name,
        path_list,
        longer_project_prefixes=longer_prefixes,
    )
    apply_started = time.perf_counter()
    report = apply()
    reingest_ms = (time.perf_counter() - apply_started) * 1000
    after = snapshot(
        fetch_all,
        project_name,
        path_list,
        longer_project_prefixes=longer_prefixes,
        chain_callers=[site.caller for site in before.sites],
    )
    delta = structural_delta(
        fetch_all,
        project_name,
        before,
        after,
        report,
        repo_root,
        declared_renames=declared_renames,
        longer_project_prefixes=longer_prefixes,
        reshaped_renames=reshaped_renames,
        base_source=base_source,
    )
    if base_source is not None and repo_root is not None:
        # A path the re-ingest skipped under the project's exclusions is not
        # in the graph, so its syntax is nothing the check measures.
        skipped = set(report.skipped) if report is not None else set()
        indexed = [path for path in path_list if path not in skipped]
        _report_parse_errors(
            delta,
            before,
            new_parse_errors(repo_root, indexed, base_source),
            repo_root,
            base_source,
        )
    # The re-ingest's own clock covers only its inner work; the caller sees
    # the wall time of the whole apply step, and `delta_ms` is everything
    # this function added on top of it: both snapshots and the diff.
    total_ms = (time.perf_counter() - started) * 1000
    delta["reingest_ms"] = round(max(delta["reingest_ms"], reingest_ms), 1)
    delta["delta_ms"] = round(total_ms - reingest_ms, 1)
    return delta


def new_parse_errors(
    repo_root: Path, paths: Iterable[str], base_source: Callable[[str], bytes | None]
) -> list[ParseError]:
    """The files among `paths` that no longer parse, though their base did.

    A file whose base did not parse either (an older break, or syntax the
    grammar does not know) is no finding of this edit; a file with no base
    is held to parsing like any other.
    """
    # Deferred: the parser package would load at CLI start-up through
    # editing -> structural_delta (issue #2253).
    from .parsers.cpp.preproc_recovery import parse_with_preproc_recovery

    parsers, _queries = load_parsers()
    errors: list[ParseError] = []
    for path in sorted(set(paths)):
        language = get_language_for_extension(Path(path).suffix)
        if not isinstance(language, cs.SupportedLanguage):
            continue
        parser = parsers.get(language)
        if parser is None:
            continue
        try:
            content = (repo_root / path).read_bytes()
        except OSError:
            continue
        # Parsed as ingestion parses it: a C++ annotation macro or a
        # conditional directive the plain grammar splits on is recovered.
        root = parse_with_preproc_recovery(
            parser, grammar_bytes(content, language, repo_root / path), language
        ).root_node
        if not root.has_error:
            continue
        base = base_source(path)
        if (
            base is not None
            and parse_with_preproc_recovery(
                parser, grammar_bytes(base, language, repo_root / path), language
            ).root_node.has_error
        ):
            continue
        node = _first_error(root)
        line, col = node.start_point[0] + 1, node.start_point[1]
        detail = (
            cs.DELTA_PARSE_MISSING.format(token=node.type)
            if node.is_missing
            else cs.DELTA_PARSE_UNEXPECTED.format(
                token=(node.text or b"")
                .decode(cs.ENCODING_UTF8, errors="replace")
                .split("\n", 1)[0][: cs.DELTA_PARSE_TOKEN_CHARS]
            )
        )
        errors.append(
            ParseError(
                path=path,
                line=line,
                col=col,
                message=cs.DELTA_PARSE_ERROR.format(
                    path=path, line=line, col=col, detail=detail
                ),
                unreliable=[],
            )
        )
    return errors


def _first_error(node: Node) -> Node:
    """The first MISSING node, or the first stray token of the first ERROR.

    The outermost ERROR is where the parse broke; what nests inside it is
    the recovery's guess at the rest. It can also swallow whole definitions
    before the break (`def g()` without its colon wraps the file from line
    1), so the position is its first child that is not one of them.
    """
    while not node.is_missing:
        if node.is_error:
            return next(
                (c for c in node.children if not (c.is_named and not c.has_error)),
                node,
            )
        broken = next((c for c in node.children if c.has_error or c.is_missing), None)
        if broken is None:
            return node
        node = broken
    return node


def _report_parse_errors(
    delta: StructuralDelta,
    before: Snapshot,
    errors: list[ParseError],
    repo_root: Path,
    base_source: Callable[[str], bytes | None],
) -> None:
    """Attach `errors`, and stop blaming the edit for what they hid."""
    broken = {error["path"]: error for error in errors}
    removed = {
        qn: definition
        for qn in delta["symbols"]["removed"]
        if (definition := before.definitions.get(qn)) is not None
        and definition.path in broken
    }
    edits = {
        path: _edit_of(repo_root, path, base_source(path))
        for path in {definition.path for definition in removed.values()}
    }
    # A definition whose declaration the edit erased from the text was
    # deleted, not lost to the recovery, even with a call to it left behind:
    # its callers dangle as any removal's do.
    lost = set(removed) - _erased_by_the_edit(removed, edits)
    for qn in sorted(lost):
        broken[removed[qn].path]["unreliable"].append(qn)
    delta["symbols"]["removed"] = [
        qn for qn in delta["symbols"]["removed"] if qn not in lost
    ]
    delta["dangling_callers"] = [
        c for c in delta["dangling_callers"] if c["target"] not in lost
    ]
    delta["dangling_importers"] = [
        i for i in delta["dangling_importers"] if i["target"] not in lost
    ]
    broken_paths = {error["path"] for error in errors}
    delta["unresolved_references"] = [
        ref for ref in delta["unresolved_references"] if ref["path"] not in broken_paths
    ]
    delta["parse_errors"] = errors


def _read_or_none(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


class _Edit(NamedTuple):
    """A broken file's base, both texts with every comment and string
    blanked, and the line diff from the base to the edited text."""

    base: bytes
    base_code: bytes
    code: bytes
    code_lines: list[bytes]
    opcodes: Sequence[tuple[str, int, int, int, int]]


def _edit_of(repo_root: Path, path: str, base: bytes | None) -> _Edit | None:
    """The edit of `path` against `base`, both as the grammar reads them;
    None when either text cannot be read."""
    edited = _read_or_none(repo_root / path)
    if edited is None or base is None:
        return None
    language = get_language_for_extension(Path(path).suffix)
    base_code, code = base, edited
    if isinstance(language, cs.SupportedLanguage):
        edited = grammar_bytes(edited, language, repo_root / path)
        base = grammar_bytes(base, language, repo_root / path)
        base_code, code = _code_only(base, language), _code_only(edited, language)
    # Split as tree-sitter counts rows, which only `\n` ends.
    opcodes = SequenceMatcher(
        None, base.split(b"\n"), edited.split(b"\n"), autojunk=False
    ).get_opcodes()
    return _Edit(base, base_code, code, code.split(b"\n"), opcodes)


def _code_only(source: bytes, language: cs.SupportedLanguage) -> bytes:
    """`source` with every comment and string blanked, its lines kept.

    The broken tree's shape is not trusted, but comments and strings are
    tokens the lexer reads before any recovery: a declaration commented out
    or spelled in a string declares nothing (Greptile review on PR #3307).
    """
    parser = load_parsers()[0].get(language)
    if parser is None:
        return source
    code = bytearray(source)
    stack = [parser.parse(source).root_node]
    while stack:
        node = stack.pop()
        if any(word in node.type for word in cs.DELTA_NON_CODE_NODE_WORDS):
            code[node.start_byte : node.end_byte] = re.sub(
                rb"[^\n]", b" ", source[node.start_byte : node.end_byte]
            )
            continue
        stack.extend(node.children)
    return bytes(code)


def _erased_by_the_edit(
    removed: Mapping[str, Definition], edits: Mapping[str, _Edit | None]
) -> set[str]:
    """The removed definitions whose declaration the edit took out.

    No parse is trusted here: the edited tree is the broken one. A
    declaration is gone when the edited text spells it fewer times than the
    base, comments and strings aside: a commented-out `def run` is gone,
    and a `def run` another class keeps does not stand in for a deleted
    `A.run` (Greptile review on PR #3307). When fewer declarations went
    than definitions were removed, those whose line the edit left as it was
    are still there. A name no source spells (`anonymous_3_4`), or a text
    that cannot be read, is left to the recovery.
    """
    groups: dict[tuple[str, bytes], list[tuple[str, int | None]]] = {}
    patterns: dict[tuple[str, bytes], tuple[_Edit, re.Pattern[bytes]]] = {}
    for qn, definition in removed.items():
        edit = edits.get(definition.path)
        if edit is None:
            continue
        declared, row = _declaration(definition, edit.base)
        key = (definition.path, declared.pattern)
        patterns[key] = (edit, declared)
        groups.setdefault(key, []).append((qn, row))
    erased: set[str] = set()
    for key, members in groups.items():
        edit, declared = patterns[key]
        dropped = sum(1 for _ in declared.finditer(edit.base_code)) - sum(
            1 for _ in declared.finditer(edit.code)
        )
        if dropped <= 0:
            continue
        # As many declarations gone as definitions removed: each of them is
        # one, whatever line the diff paired it with.
        if dropped >= len(members):
            erased.update(qn for qn, _row in members)
            continue
        erased.update(qn for qn, row in members if not _kept(edit, declared, row))
    return erased


def _kept(edit: _Edit, declared: re.Pattern[bytes], row: int | None) -> bool:
    """Whether the edit left the base line `row` as it was, still declaring."""
    if row is None:
        return False
    for tag, i1, i2, j1, _j2 in edit.opcodes:
        if tag == "equal" and i1 <= row < i2:
            return declared.search(edit.code_lines[j1 + row - i1]) is not None
    return False


def _declaration(
    definition: Definition, base: bytes
) -> tuple[re.Pattern[bytes], int | None]:
    """How the base declares `definition`, as a pattern for the edited text.

    The name as the first of its graph lines in the base spells it, with
    the word and marks before it there (`def f`, `function f`, `func f`,
    `class C`, `void m`, `T) m` for a Go method), or opening a line when
    nothing precedes it: a call left behind (`return f(`, `t.m(`) declares
    nothing. The bare word when those lines do not spell it. With the
    pattern, the 0-based row of the base line that spells it, None for the
    bare word.
    """
    name = re.escape(definition.name.encode(cs.ENCODING_UTF8)) + rb"(?!\w)"
    word = re.compile(rb"(?<!\w)" + name)
    # Split as tree-sitter counts rows, which only `\n` ends.
    first = max(definition.start_line - 1, 0)
    lines = base.split(b"\n")[first : definition.end_line]
    spelt = next(
        (
            (row, line, m)
            for row, line in enumerate(lines, first)
            if (m := word.search(line))
        ),
        None,
    )
    if spelt is None:
        return word, None
    row, line, match = spelt
    lead = re.search(cs.DELTA_DECLARATION_LEAD_PATTERN, line[: match.start()])
    if lead is None:
        return re.compile(cs.DELTA_DECLARATION_LINE_START_PATTERN + name), row
    marks = [re.escape(bytes([c])) for c in lead[2] if not bytes([c]).isspace()]
    joint = rb"\s*" + rb"\s*".join(marks) + rb"\s*" if marks else rb"\s+"
    return re.compile(rb"(?<!\w)" + re.escape(lead[1]) + joint + name), row


def has_findings(delta: StructuralDelta) -> bool:
    """True when the delta reports something an author should look at."""
    return bool(
        # A file the edit left unparsable is re-ingested from whatever the
        # recovery kept, so it outranks everything else (issue #3232).
        delta["parse_errors"]
        or delta["dangling_callers"]
        # An import of a removed name fails when the importing module loads,
        # with or without a call site to go with it (issue #2516).
        or delta["dangling_importers"]
        # Only a definite verdict: a `possibly_missing` site (`send(msg)`
        # becoming `send(msg, channel=None)`) is a hint the JSON keeps, not
        # a finding (issue #2656, as structural-delta.md documents). A
        # declared signature settles `too_few` (#2517); a Python header read
        # back settles `too_few` and `unexpected_keyword` (#2845, #2853).
        or any(
            site["verdict"] in cs.DELTA_ARITY_DEFINITE
            for change in delta["signature_changes"]
            for site in change["sites"]
        )
        # A changed handler reached from another service is a contract
        # change no local CALLS edge shows (issue #1603).
        or any(change["remote_callers"] for change in delta["signature_changes"])
        # A call written for the calling convention its callee left: a
        # property called, a static method reached through an instance
        # (issue #3259).
        or any(
            site["verdict"] in _CONVENTION_FINDINGS
            for change in delta["convention_changes"]
            for site in change["sites"]
        )
        or delta["arity_findings"]
        or delta["new_duplicates"]
        or delta["new_import_cycles"]
        or any(ref["finding"] for ref in delta.get("unresolved_references", ()))
    )
