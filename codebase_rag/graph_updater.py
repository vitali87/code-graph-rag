"""Orchestrate parsing a repository into graph nodes and edges and ingest them."""

import errno
import functools
import hashlib
import itertools
import json
import os
import posixpath
import re
import secrets
import stat
import sys
import time
from collections import Counter, defaultdict
from collections.abc import (
    Callable,
    Collection,
    Container,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from collections.abc import Set as AbstractSet
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Concatenate, NamedTuple, Self, cast

from loguru import logger
from rich.progress import Progress, SpinnerColumn, TextColumn
from tree_sitter import Node, Parser, QueryCursor

from . import (
    call_failures,
    engine_frame,
    go_engine,
    go_sources,
    js_ts_engine,
    js_ts_hand_back,
    python_engine,
    python_hand_back,
)
from . import constants as cs
from . import cypher_queries as cq
from . import exceptions as ex
from . import logs as ls
from .analyzers import FindingAnalyzer
from .ast_cache import BoundedASTCache, tree_bytes
from .capture import CaptureSelection, default_capture, recorded_capture
from .checkout_read import (
    CheckoutPathRejected,
    open_checkout_file,
    read_checkout_bytes,
)
from .checkout_state import prepare_state_dir, state_dir
from .config import settings
from .dispatch_dependents import (
    ScannedFile,
    base_change_component_qns,
    build_class_changes,
    dispatch_caller_rows,
    dispatch_target_prefixes,
    scan_python_classes,
)
from .fixture_waiters import (
    OfferedFixtures,
    conftest_modules,
    conftests_above,
    conftests_serving,
    fixture_requests,
    folder_prefix,
    offered_fixtures,
    rebound_requests,
    tests_under,
)
from .flow_reads import FlowReads
from .function_registry import FunctionRegistryTrie
from .gloss_anchor import ParsedSource, parse_source
from .gloss_repair import repair_mentions, repair_unanchored
from .gloss_upgrade import NotePlace, follow_renames, notes_on_unhashed
from .go_types_owed import GoTypesOwed, GoTypesOwedState
from .graph_query import QueryFn, _longer_project_prefixes
from .handoff import (
    clear_handoffs,
    module_language,
    write_file_plan,
    write_project_index,
)
from .index_engine import default_index_engine, resolve_index_engines
from .indexing_progress import (
    IndexingPhase,
    IndexingProgressCallback,
    IndexingProgressEvent,
)
from .interface_skip import (
    callers_to_reparse,
    stable_interface_modules,
)
from .language_spec import (
    LANGUAGE_FQN_SPECS,
    csharp_module_qn_from_graph,
    csharp_namespaced_from_graph,
    csharp_partial_key_from_graph,
    decode_node_text,
    get_indexed_language,
    get_language_for_extension,
    get_language_spec,
    indexed_path_language,
    parser_extension,
    sql_object_reference_name,
)
from .messaging.plan import Plan as MessagePlan
from .name_partners import DiscardingIngestor, NamePartners
from .parser_fingerprint import compute_parser_fingerprint
from .parser_loader import COMBINED_FUNC_CLASS_IMPORT_QUERIES
from .parsers import django_routes
from .parsers import utils as parser_utils
from .parsers.ast_grep_tier import AstGrepTier
from .parsers.c_header import c_header_root
from .parsers.callable_flow_scope import (
    CALL_SITE_FINGERPRINT_LANGUAGES,
    CallSiteScan,
    CtorMeta,
    FileFlowFunctions,
    FlowCallees,
    FlowNames,
    FlowSettler,
    FlowState,
    call_site_fingerprint,
    defined_names,
    engine_file_flow,
    extract_file_calls,
    flow_caller_paths,
    handed_names,
    python_file_flow,
)
from .parsers.constant_nodes import (
    DeclaredConstant,
    PendingConstantType,
    emit_constant_rows,
)
from .parsers.contract_linking import link_contracts
from .parsers.cpp.included_tables import TableReader
from .parsers.cpp.pointer_calls import PointerFile, code_digest
from .parsers.cpp.preproc_recovery import parse_with_preproc_recovery
from .parsers.cpp_calls import Invocation
from .parsers.cpp_calls import bind as bind_cpp_calls
from .parsers.cpp_frontend import (
    cpp_frontend_available,
    find_compile_commands,
)
from .parsers.csharp import graph_facts as csharp_graph_facts
from .parsers.csharp import utils as csharp_utils
from .parsers.csharp.overloads import Scope
from .parsers.csharp_frontend import find_csharp_project
from .parsers.csharp_frontend.join import join_members
from .parsers.csharp_frontend.schemas import MemberFacts
from .parsers.dart_frontend.bindings import DartBindings
from .parsers.definition_processor import DefinitionProcessor
from .parsers.dependency_parser import is_requirements_manifest, requirements_includes
from .parsers.document_tier import DocumentTier, broken_link_keys
from .parsers.emissions import NodeFact
from .parsers.endpoint_prefixes import (
    CYPHER_DELETE_HANDLER_EXPOSES,
    CYPHER_PROJECT_PY_MODULES,
    CYPHER_PROJECT_ROUTE_HANDLERS,
    build_router_registry,
    imported_module_qns,
)
from .parsers.endpoint_routes import (
    CONTROLLER_LANGUAGES,
    CYPHER_DELETE_MODULE_EXPOSES,
    CYPHER_MODULE_FUNCTION_STARTS,
    CYPHER_PROJECT_MODULES,
    ROUTE_CALL_LANGUAGES,
    ROUTE_MODULE_EXTENSIONS,
    RouteRegistration,
    collect_route_registrations,
)
from .parsers.endpoints import (
    _emit_endpoint,
    emit_endpoints,
    link_endpoints,
    parse_route_decorator,
)
from .parsers.engine_io_view import EngineIoFile
from .parsers.factory import ProcessorFactory
from .parsers.field_nodes import (
    PendingFieldType,
    add_callable_fields,
    drop_callable_fields,
)
from .parsers.file_routes import FileRoutes, is_route_config
from .parsers.flow_access import PriorResourceFlow
from .parsers.frontends import (
    EMITTING_FRONTENDS,
    FRONTENDS,
    EmittingFrontend,
    FrontendEmitContext,
    FrontendEmitResult,
    FrontendPhase,
    SemanticFacts,
)
from .parsers.frontends.protocol import (
    CallSiteKey,
    LanguageFrontend,
    QueryCall,
    ResolvedCallSite,
)
from .parsers.frontends.python import PythonJediFrontend
from .parsers.go_frontend import find_go_module, go_module_roots
from .parsers.import_processor import ImportProcessor
from .parsers.interface_fingerprint import INTERFACE_LANGUAGES, interface_fingerprint
from .parsers.java import utils as java_utils
from .parsers.java_generated import (
    discover_generated_source_roots,
    generated_prefixes_for,
    unignore_patterns_for,
)
from .parsers.java_lombok import (
    build_delombok_overlay,
    current_lombok_identity,
    overlay_identity,
)
from .parsers.js_exports import js_ts_module_qn
from .parsers.lean import utils as lean_utils
from .parsers.module_names import build_module_qn_map
from .parsers.notebook import (
    NotebookSkipped,
    NotebookSource,
    is_notebook_path,
    notebook_source_text,
    read_notebook,
)
from .parsers.parameter_nodes import PendingParameterType
from .parsers.php import class_names as php_class_names
from .parsers.php.namespaces import enclosing_namespace
from .parsers.php.routes import collect_php_routes
from .parsers.py.ast_analyzer import clear_scope_facts
from .parsers.py.overloads import folded_overload_stubs
from .parsers.python_layout import (
    PythonLayout,
    imports_any_of,
    layout_as_json,
    layout_from_json,
    moved_names,
)
from .parsers.rs import utils as rs_utils
from .parsers.scala_frontend.bindings import ScalaBindings
from .parsers.string_call import load_string_call_specs
from .parsers.structure_processor import StructureProcessor
from .parsers.ts_frontend.bindings import TsBindings
from .parsers.type_facts import TypeFacts, recover_type_facts_at_line
from .parsers.utils import (
    has_internal_linkage,
    mark_js_ts_module_private,
    mark_rust_visibility,
    sorted_captures,
    warn_of_truncated_name,
)
from .path_filters import matches_test_path
from .services import (
    IngestorProtocol,
    NodeUpdateProtocol,
    QueryingIngestorProtocol,
    QueryProtocol,
)
from .services.protobuf_service import ProtobufFileIngestor
from .services.resource_cleanup import prune_unanchored_resources
from .source_symbols import SourceSymbols
from .sync_lock import holds_sync_lock
from .trace.carry import (
    CapturedTraceEdge,
    capture_trace_edges,
    carry_trace_edges,
    load_trace_edges,
    save_trace_edges,
    unwritten_trace_edges,
)
from .types_defs import (
    CppDefinitionSpan,
    EmbeddingPoint,
    EmbeddingQueryResult,
    EmbeddingSymbol,
    EngineFlowScan,
    FileRoute,
    FunctionLocation,
    FunctionLocations,
    FunctionSpanKey,
    GoDefinitionRows,
    GoFileProps,
    GoIndexParts,
    GoProjectIndex,
    HeldName,
    IndexEngineSelection,
    JsonValue,
    JsProjectIndex,
    JsTsEngineRead,
    JsTsFileEdges,
    JsTsFileRows,
    JsTsIndexParts,
    JsTsMemberGroups,
    JsTsSlotFile,
    LanguageQueries,
    ModuleFilePaths,
    NodeType,
    PendingExpansionCall,
    PendingMacroCall,
    PendingTypeFact,
    PlannedFile,
    ProjectIndex,
    PropertyDict,
    PropertyParams,
    PyModuleTables,
    PyProjectIndex,
    PythonFileCalls,
    PythonIndexParts,
    PythonSlotFile,
    ReingestReport,
    ResultRow,
    ResultValue,
    SimpleNameLookup,
    SpanCaller,
    StemSiblingModules,
)
from .utils import path_utils, qn_markers
from .utils.collector import collects_less_often
from .utils.dependencies import has_semantic_dependencies
from .utils.fqn_resolver import find_function_source_by_fqn
from .utils.json_io import load_json, loads_json
from .utils.path_utils import (
    base_module_qn,
    cached_file_identity_posix,
    cached_relative_path,
    cached_resolve_posix,
    is_utf8_name,
    normalize_project_name,
    project_roots_from_rows,
    python_stub_has_implementation,
    python_stub_implementation,
    readable_name,
    rescued_files,
    should_skip_path,
    walk_eligible_files,
    walk_position,
)
from .utils.source_encoding import grammar_bytes
from .utils.source_extraction import extract_source_with_fallback


def _is_inline_module_path(path: str) -> bool:
    """Whether `path` is the SYNTHETIC path of a bodied inline module.

    Those are written as `inline_module_<name>` with no extension
    (class_ingest/mixin.py), so the prefix alone is not the test: a real
    file may legitimately be called `inline_module_widget.py`, and
    treating it as synthetic drops it from the owner map (Copilot,
    PR #1935).

    Matched on the BASENAME, not the whole path: the producer writes no
    directory component, so a path-anchored test could only ever match at
    the repository root, and an extensionless `inline_module_data` there
    was still read as synthetic while `pkg/inline_module_data` was not
    (local review, PR #1967).
    """
    name = Path(path).name
    return name.startswith(cs.INLINE_MODULE_PATH_PREFIX) and not Path(name).suffix


def _persisted_int(value: object) -> int | None:
    # bool is an int subclass; a stray True would key as 1 and shadow a real
    # entry, so it is rejected explicitly (same discipline as the C# path).
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _stored_strings(value: object) -> list[str]:
    # A stored list property; absent, or of another type, reads as empty.
    return (
        [item for item in value if isinstance(item, str)]
        if isinstance(value, list)
        else []
    )


def _stored_language(
    path: ResultValue | None, repo_path: Path | None = None
) -> cs.SupportedLanguage | None:
    if not isinstance(path, str):
        return None
    if repo_path is not None:
        return indexed_path_language(repo_path, path)
    return get_indexed_language(PurePosixPath(path).suffix)


def _julia_module_name(node: Node) -> str | None:
    for child in node.named_children:
        if child.type == cs.TS_JULIA_IDENTIFIER:
            return parser_utils.safe_decode_text(child)
    return None


def _julia_has_nested_module(
    root: Node, target_chains: Collection[tuple[str, ...]]
) -> bool:
    pending: list[tuple[Node, tuple[str, ...]]] = [(root, ())]
    while pending:
        node, scope = pending.pop()
        if node.type == cs.TS_JULIA_MODULE_DEFINITION:
            name = _julia_module_name(node)
            if name is None:
                continue
            scope = (*scope, name)
            if scope in target_chains:
                return True
        pending.extend((child, scope) for child in node.named_children)
    return False


def _strict_qn_prefixes(
    qn: str, project_prefix: str
) -> list[tuple[str, tuple[str, ...]]]:
    if not qn.startswith(project_prefix):
        return []
    parts = qn[len(project_prefix) :].split(cs.SEPARATOR_DOT)
    return [
        (f"{project_prefix}{cs.SEPARATOR_DOT.join(parts[:i])}", tuple(parts[i:]))
        for i in range(1, len(parts))
    ]


def _owning_module_qn(qn: str, module_qns: Collection[str]) -> str | None:
    # The longest module qn `qn` sits under. Read off `qn`'s own prefixes, so
    # a lookup costs its depth whatever the number of modules: the
    # foreign-definer lookup asks once for every definition of the run.
    head, separator, _tail = qn.rpartition(cs.SEPARATOR_DOT)
    while separator:
        if head in module_qns:
            return head
        head, separator, _tail = head.rpartition(cs.SEPARATOR_DOT)
    return None


def _route_label(node_type: NodeType) -> cs.NodeLabel:
    return (
        cs.NodeLabel.METHOD if node_type == NodeType.METHOD else cs.NodeLabel.FUNCTION
    )


def _route_handler_entry(
    row: Mapping[str, object], already_pending: set[str], module_qns: set[str]
) -> tuple[cs.NodeLabel, str, list[str], str | None] | None:
    qn = row.get(cs.KEY_QUALIFIED_NAME)
    decorators = row.get(cs.KEY_DECORATORS)
    if not isinstance(qn, str) or qn in already_pending:
        return None
    if not isinstance(decorators, list):
        return None
    routes = [d for d in decorators if isinstance(d, str) and parse_route_decorator(d)]
    if not routes:
        return None
    labels = row.get("labels")
    label = (
        cs.NodeLabel.METHOD
        if isinstance(labels, list) and cs.NodeLabel.METHOD.value in labels
        else cs.NodeLabel.FUNCTION
    )
    return (label, qn, routes, _owning_module_qn(qn, module_qns))


type FileHashCache = dict[str, str]
type DirMtimesCache = dict[str, float]
# Files as a run lists them: the path each is opened by and its path from the root.
type _EligibleFiles = Sequence[tuple[Path, str]]


_CPP_SPAN_FILE_EXTENSIONS = frozenset(cs.CPP_EXTENSIONS) | frozenset(cs.C_EXTENSIONS)

# The tiers whose files the project index never holds: the ast-grep tier keeps
# its modules in a map of its own and its definitions out of the registry, and
# the document tier registers neither. The graph holds their Module nodes and
# the ast-grep tier's definitions all the same, so an incremental run reads
# them back only from files of the other tiers (issue #3790).
_TIERS_OUTSIDE_THE_INDEX = frozenset({cs.FileTier.AST_GREP, cs.FileTier.DOCUMENT})


_PATH_GONE_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP})
# Windows reports a reparse-point loop as ERROR_CANT_RESOLVE_FILENAME, which
# CPython maps to EINVAL rather than ELOOP (bot review).
_ERROR_CANT_RESOLVE_FILENAME = 1921


def _flush_embedding_batch(
    pending: list[tuple[int, EmbeddingSymbol, str]],
    expected: dict[int, EmbeddingSymbol],
    stored_ids: set[int],
    embed_code_batch: Callable[[list[str]], list[list[float]]],
    store_embedding_batch: Callable[[list[EmbeddingPoint]], int],
) -> int:
    # Embeds and stores the pending batch, then empties it in place so the
    # caller keeps appending to the same list. `stored_ids` gains the nodes
    # whose points the store confirmed, which `expected` cannot vouch for: it
    # is filled before the embeddings are even computed, so the check after
    # the pass counts a batch the model failed on as missing, and the sync
    # owes it to the next one like a batch the store refused.
    if not pending:
        return 0
    for node_id, symbol, _src in pending:
        expected[node_id] = symbol
    snippets = [item[2] for item in pending]
    try:
        embeddings = embed_code_batch(snippets)
    except Exception as e:
        logger.warning(
            "Failed to embed batch of {count}: {error}",
            count=len(pending),
            error=e,
        )
        pending.clear()
        return 0
    points: list[EmbeddingPoint] = [
        (node_id, emb, symbol) for (node_id, symbol, _), emb in zip(pending, embeddings)
    ]
    stored = store_embedding_batch(points)
    if stored:
        stored_ids.update(node_id for node_id, _emb, _symbol in points)
    pending.clear()
    return stored


def _embedded_label(label: ResultValue | None) -> cs.NodeLabel | None:
    if isinstance(label, str) and label in cs.EMBEDDED_NODE_LABELS:
        return cs.NodeLabel(label)
    return None


def _embedding_symbol(parsed: EmbeddingQueryResult) -> EmbeddingSymbol:
    return EmbeddingSymbol(parsed[cs.KEY_LABEL], parsed[cs.KEY_QUALIFIED_NAME])


def _under_any_project(qualified_name: object, projects: Sequence[str]) -> bool:
    return isinstance(qualified_name, str) and any(
        qualified_name.startswith(f"{project}{cs.SEPARATOR_DOT}")
        for project in projects
    )


@dataclass(slots=True)
class _EmbeddingProgress:
    total: int
    started: float
    reported: int = 0
    last_info: float | None = None

    def report(self, processed: int, saved: int) -> None:
        # The pass can skip source rows and the store can reject a batch.
        # Estimate the remaining work from rows scanned, not vectors saved.
        if (
            processed >= self.total
            or processed - self.reported < settings.EMBEDDING_PROGRESS_INTERVAL
        ):
            return
        now = time.monotonic()
        self.reported = processed
        remaining = (now - self.started) * (self.total - processed) / processed
        if (
            self.last_info is None
            or now - self.last_info >= cs.EMBEDDING_PROGRESS_MIN_SECONDS
        ):
            self.last_info = now
            log = logger.info
        else:
            log = logger.debug
        log(
            "Embedding progress {done}/{total} processed, {saved} saved, ETA {eta}",
            done=processed,
            total=self.total,
            saved=saved,
            eta=timedelta(seconds=round(remaining)),
        )


def _is_gone_error(exc: OSError) -> bool:
    return (
        exc.errno in _PATH_GONE_ERRNOS
        or getattr(exc, "winerror", None) == _ERROR_CANT_RESOLVE_FILENAME
    )


def _vanished(filepath: Path) -> bool:
    """Whether an unreadable path is GONE rather than unreachable: the path
    is absent, or a symlink whose target is. Judged without following the
    link and without `exists()`, which reads a permission failure on the
    file or its directory as absence (issue #1983)."""
    # ENOTDIR here means an ancestor is now a regular file, so the path can
    # never exist again; reading it as "not gone" kept its subtree through
    # every orphan prune (bot review). Only a permission-style failure is
    # left as unreachable.
    try:
        os.lstat(filepath)
    except OSError as exc:
        return _is_gone_error(exc)
    if not filepath.is_symlink():
        return False
    # A link with no target at all is gone: dangling, a cycle, or a target
    # path through a non-directory. Retrying one would mark the cache
    # `unreadable` on every run for as long as the link stays broken (bot
    # review). A link whose target exists but cannot be reached is not gone,
    # and `Path.exists()` would raise on that (bot review).
    try:
        os.stat(filepath)
    except OSError as exc:
        return _is_gone_error(exc)
    return False


def _hash_file(filepath: Path) -> str:
    data = filepath.read_bytes()
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def _opens_for_reading(path: Path, *, root: Path | None = None) -> bool:
    try:
        if root is not None:
            with open_checkout_file(root, path, allow_in_root_symlinks=True):
                return True
        with open(path, "rb"):
            return True
    except OSError:
        return False


def _hash_file_with_bytes(
    filepath: Path, *, root: Path | None = None
) -> tuple[str, bytes] | None:
    try:
        data = (
            read_checkout_bytes(root, filepath, allow_in_root_symlinks=True)
            if root is not None
            else filepath.read_bytes()
        )
    except OSError as e:
        logger.warning(
            "Skipping unreadable file (removed or not readable): {path} ({error})",
            path=filepath,
            error=e,
        )
        return None
    return hashlib.md5(data, usedforsecurity=False).hexdigest(), data


def _unconfirmed(hashes: FileHashCache) -> FileHashCache:
    """Every file `hashes` records, none of them as current.

    For a skipped EXPOSES cleanup that neither its marker nor a dropped
    directory-mtime map could owe. The unreadable mark is used for what it
    does, not what it says: it is not a digest, so the next pass re-hashes
    each file whatever its mtime and re-parses it as a known one (#1983),
    and that run's endpoint passes retry the cleanup. Every path stays
    listed, so the watcher still finds the files under a deleted directory
    and a single-file run still finds its project root (Greptile, PR #3625).
    """
    return dict.fromkeys(hashes, cs.HASH_CACHE_UNREADABLE)


def _load_hash_cache(cache_path: Path) -> FileHashCache:
    """The hash cache at `cache_path`, or none when it cannot be used.

    A file that is not UTF-8, or not JSON Python reads (an integer past
    its digit limit included), reads as no cache rather than ending the
    run. An entry whose name holds a byte that is not UTF-8, which a cache
    written before #3722 spells as a `\\udcXX` escape, is dropped: the walk
    no longer yields such a name, and handing it to the graph's writes ended
    the sync (docs/reports/PHASE2_FRAME.md, section 6). A well-named entry
    whose hash is unusable keeps its name, marked unreadable, so the next
    pass re-reads it as a known file: dropped, an edit to it went unseen by
    the in-sync check, and it was parsed as new, its old definitions kept.
    """
    if not cache_path.is_file():
        return {}
    try:
        with cache_path.open(encoding="utf-8") as f:
            data = load_json(f)
        if isinstance(data, dict):
            hashes = {
                k: v
                if isinstance(v, str) and is_utf8_name(v)
                else cs.HASH_CACHE_UNREADABLE
                for k, v in data.items()
                if is_utf8_name(k)
            }
            logger.info(ls.HASH_CACHE_LOADED, count=len(hashes), path=cache_path)
            return hashes
    except (ValueError, OSError) as e:
        logger.warning(ls.HASH_CACHE_LOAD_FAILED, path=cache_path, error=e)
    return {}


_EMPTY_DELOMBOK_STATE: dict = {"identity": "", "keys": [], "lombok": ""}


def _load_delombok_state(state_path: Path) -> dict:
    try:
        loaded = loads_json(state_path.read_text(encoding=cs.ENCODING_UTF8))
    except (OSError, json.JSONDecodeError):
        return _EMPTY_DELOMBOK_STATE.copy()
    if not isinstance(loaded, dict):
        return _EMPTY_DELOMBOK_STATE.copy()
    identity = loaded.get("identity")
    keys = loaded.get("keys")
    lombok = loaded.get("lombok")
    return {
        "identity": identity if isinstance(identity, str) else "",
        "keys": (
            sorted(key for key in keys if isinstance(key, str))
            if isinstance(keys, list)
            else []
        ),
        "lombok": lombok if isinstance(lombok, str) else "",
    }


def _save_delombok_state(state_path: Path, state: dict) -> None:
    try:
        state_path.write_text(
            json.dumps(state, sort_keys=True), encoding=cs.ENCODING_UTF8
        )
    except OSError:
        return None


# Keys of the exclusion stamp that describe WHOSE scope it holds, for
# readers; the sync comparison is over the scope alone (issue #1981).
_EXCLUSION_READER_KEYS = frozenset({"project", "named"})


def _exclusion_state(
    exclude_paths: frozenset[str] | None,
    unignore_paths: frozenset[str] | None,
    project_name: str | None = None,
    named: bool = False,
) -> dict[str, list[str] | str]:
    state: dict[str, list[str] | str] = {
        "exclude": sorted(exclude_paths or ()),
        "unignore": sorted(unignore_paths or ()),
    }
    if project_name is not None:
        # The stamp is per repository; two projects indexed from the same
        # tree overwrite it, so a reader must know whose scope it holds.
        state["project"] = project_name
        # `named` records whether --project was GIVEN rather than defaulted
        # to the directory name. Without it the two are the same string and
        # a reader cannot tell a project deliberately called `myrepo` from
        # the tree's own default, so one lends the other its scope
        # (issue #1525). Absent on stamps written before this field: those
        # read as unnamed, which is what they were in the common case.
        state["named"] = "1" if named else ""
    return state


def _load_exclusion_state(state_path: Path) -> dict[str, list[str] | str] | None:
    """The exclusion set the last completed run indexed under, or None.

    None means "cannot be established" and must be read as changed by the
    caller: an index written before this stamp existed carries an unknown
    exclusion set, exactly like a missing parser fingerprint.
    """
    try:
        loaded = loads_json(state_path.read_text(encoding=cs.ENCODING_UTF8))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(loaded, dict):
        return None
    return _parse_exclusion_stamp(loaded)


def _parse_exclusion_stamp(
    loaded: dict[str, JsonValue],
) -> dict[str, list[str] | str] | None:
    result: dict[str, list[str] | str] = {}
    for key in ("exclude", "unignore"):
        values = loaded.get(key)
        if not isinstance(values, list):
            return None
        result[key] = sorted(v for v in values if isinstance(v, str))
    project = loaded.get("project")
    if isinstance(project, str):
        result["project"] = project
    # Whether that project was named with --project rather than defaulted to
    # the directory name. Absent on stamps written before the field existed,
    # which read as unnamed -- what they were, unless someone named a project
    # after its own directory.
    named = loaded.get("named")
    if isinstance(named, str) and named:
        result["named"] = named
    return result


def _load_project_stamps(state_path: Path) -> dict[str, dict[str, list[str] | str]]:
    """Every project's own stamp in the exclusion state file (issue #1987).

    The top-level stamp is overwritten by whichever project indexed the tree
    last; these entries are not, so a project indexed earlier can still read
    the scope its graph was built under. Each entry carries its `project`
    key, exactly as the top-level stamp does. A file written before the map
    existed has none, which reads as empty.
    """
    try:
        loaded = loads_json(state_path.read_text(encoding=cs.ENCODING_UTF8))
    except (OSError, json.JSONDecodeError):
        return {}
    projects = (
        loaded.get(cs.EXCLUSION_STATE_PROJECTS_KEY)
        if isinstance(loaded, dict)
        else None
    )
    if not isinstance(projects, dict):
        return {}
    stamps: dict[str, dict[str, list[str] | str]] = {}
    for name, entry in projects.items():
        if not isinstance(entry, dict):
            continue
        parsed = _parse_exclusion_stamp(entry)
        if parsed is not None:
            parsed["project"] = name
            stamps[name] = parsed
    return stamps


def _save_exclusion_state(state_path: Path, state: dict[str, list[str] | str]) -> None:
    """Write `state` as the last run's stamp and as its project's own entry."""
    projects: dict[str, dict[str, list[str] | str]] = {
        name: {k: v for k, v in stamp.items() if k != "project"}
        for name, stamp in _load_project_stamps(state_path).items()
    }
    project = state.get("project")
    if isinstance(project, str):
        projects[project] = {k: v for k, v in state.items() if k != "project"}
    try:
        state_path.write_text(
            json.dumps(
                {**state, cs.EXCLUSION_STATE_PROJECTS_KEY: projects}, sort_keys=True
            ),
            encoding=cs.ENCODING_UTF8,
        )
    except OSError:
        return None


def _save_hash_cache(cache_path: Path, hashes: FileHashCache) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as f:
            json.dump(hashes, f, indent=2)
        logger.info(ls.HASH_CACHE_SAVED, count=len(hashes), path=cache_path)
    except OSError as e:
        logger.warning(
            ls.HASH_CACHE_SAVE_FAILED,
            path=cache_path,
            error=e,
            errno=getattr(e, "errno", None),
            strerror=getattr(e, "strerror", None),
            failing_path=getattr(e, "filename", None),
        )


# Bounded so a directory that somehow rejects every candidate ends the publish
# instead of spinning; with 8 random bytes a collision is already vanishingly
# unlikely, so more than a few attempts would only mask a real filesystem
# problem.
_TEMP_NAME_ATTEMPTS = 8

# Read once at import rather than `os.name` at each use: `pathlib.Path()`
# itself consults `os.name` at call time, so a test that forced `os.name` to
# simulate Windows made every `Path()` inside the publish raise
# NotImplementedError on this host. A module flag can be patched in isolation.
_WINDOWS = os.name == "nt"


def _open_exclusive_temp(cache_path: Path) -> tuple[int, str]:
    """Create a fresh temporary file beside `cache_path`, never following a link.

    `O_EXCL` fails rather than reusing an existing path and `O_NOFOLLOW`
    fails rather than opening a symlink's target, so neither a guessed name
    nor a planted link can redirect the write. The name is random, which
    means an attacker cannot plant the link in the first place; the flags
    are what make that a guarantee rather than a probability.

    `O_NOFOLLOW` is POSIX; on platforms lacking it the flag is 0 and the
    random name plus `O_EXCL` still prevent reuse of a planted path.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    for _ in range(_TEMP_NAME_ATTEMPTS):
        candidate = cache_path.with_name(
            f"{cache_path.name}.{secrets.token_hex(8)}.tmp"
        )
        try:
            return os.open(candidate, flags, 0o600), str(candidate)
        except FileExistsError:
            continue
    raise OSError(f"could not create a temporary file beside {cache_path}")


def _fsync_no_follow(path: Path) -> None:
    """Sync `path` to disk through a fresh no-follow descriptor.

    O_RDWR, not O_RDONLY: on Windows `os.fsync` is `_commit()`, which needs
    a handle opened for WRITING and reports a read-only one as EBADF (#1701
    review, measured in CI). No O_TRUNC and no write follows, so the
    contents are untouched. O_NOFOLLOW so a link swapped in at the path
    cannot redirect the sync.
    """
    sync_fd = os.open(path, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
    try:
        os.fsync(sync_fd)
    finally:
        os.close(sync_fd)


def _stamp_by_path(tmp_path: Path, observed_at: float) -> None:
    """Set the temporary's mtime through its PATH, where a descriptor cannot.

    Windows is the platform this exists for, and its `os.utime` supports
    NEITHER a descriptor NOR `follow_symlinks`: `Lib/os.py` adds `utime` to
    `supports_follow_symlinks` only for `HAVE_LUTIMES`/`HAVE_UTIMENSAT`,
    which `PC/pyconfig.h` does not define, and passing the keyword there
    raises NotImplementedError (#1701 local review; an earlier revision
    refused here and would have declined every Windows publish). So on
    Windows the stamp goes through the path, guarded by the caller's
    `S_ISLNK` refusal: a link swapped in before that lstat is refused, and
    one swapped in between the lstat and this call needs the same directory
    write access that already lets an attacker rewrite the cache outright,
    plus the symlink privilege Windows withholds by default.

    Any OTHER platform with neither capability has no safe stamp at all, and
    stamping through the path there reopens the exact window this closes: a
    link swapped in after the check gets its TARGET timestamped (#1701
    review, measured by forcing the branch). Declining the publish is the
    safe error: the previous cache stays and the next run re-hashes, where a
    mis-stamped publish loses edits.
    """
    if _WINDOWS:
        os.utime(tmp_path, (observed_at, observed_at))
    elif os.utime in os.supports_follow_symlinks:
        os.utime(tmp_path, (observed_at, observed_at), follow_symlinks=False)
    else:
        raise OSError(
            "cannot stamp the hash cache without following symlinks "
            f"on this platform; not publishing {tmp_path}"
        )


def _log_hash_cache_save_failed(cache_path: Path, error: OSError) -> None:
    logger.warning(
        ls.HASH_CACHE_SAVE_FAILED,
        path=cache_path,
        error=error,
        errno=getattr(error, "errno", None),
        strerror=getattr(error, "strerror", None),
        failing_path=getattr(error, "filename", None),
    )


def _publish_hash_cache(
    cache_path: Path,
    hashes: Mapping[str, str | PointerFile],
    observed_at: float | None,
) -> bool:
    """Publish a run's or re-ingest's own hash cache at its commit point
    (`_replace_hash_cache`)."""
    return _replace_hash_cache(cache_path, hashes, observed_at)


def _require_readable_hash_cache(cache_path: Path) -> None:
    """Raise OSError when the bytes of the hash cache cannot be read now.

    The frame reports bytes that do not parse and bytes it could not read
    alike; only the second may read again for the next run, which would then
    take the files the cache names for current (#3985 review).
    """
    try:
        text = cache_path.read_text(encoding=cs.ENCODING_UTF8)
    except (FileNotFoundError, UnicodeDecodeError):
        return
    except OSError as exc:
        raise OSError(
            ls.HASH_CACHE_CHECKPOINT_FAILED.format(path=cache_path, error=exc)
        ) from exc
    try:
        loaded = loads_json(text)
    except ValueError:
        return
    if isinstance(loaded, dict):
        raise OSError(
            ls.HASH_CACHE_CHECKPOINT_FAILED.format(path=cache_path, error=None)
        )


def _replace_hash_cache(
    cache_path: Path,
    hashes: Mapping[str, str | PointerFile],
    observed_at: float | None,
) -> bool:
    """Write the hash cache and its timestamp as one visible step.

    Returns False on any OSError so callers do not advance dir mtimes past an
    unpublished cache; the previous cache file stays intact on failure.
    """
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = _open_exclusive_temp(cache_path)
        tmp_path = Path(tmp_name)
    except OSError as e:
        _log_hash_cache_save_failed(cache_path, e)
        return False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(hashes, f, indent=2)
            f.flush()
            # Stamp via fd where supported (POSIX) to avoid post-create symlink swaps.
            stamp_by_fd = os.utime in os.supports_fd
            if observed_at is not None and stamp_by_fd:
                os.utime(f.fileno(), (observed_at, observed_at))
            # fstat before fsync/close: Windows _commit() can invalidate the fd.
            created = os.fstat(f.fileno())
        _fsync_no_follow(tmp_path)
        current = os.lstat(tmp_path)
        if stat.S_ISLNK(current.st_mode):
            raise OSError(f"temporary cache path {tmp_path} was replaced by a symlink")
        # Windows st_ino is not guaranteed comparable across fstat/lstat.
        identity_is_meaningful = (
            not _WINDOWS and created.st_ino != 0 and current.st_ino != 0
        )
        if identity_is_meaningful and (
            (current.st_ino, current.st_dev) != (created.st_ino, created.st_dev)
        ):
            raise OSError(
                f"temporary cache path {tmp_path} was replaced after creation"
            )
        if observed_at is not None and not stamp_by_fd:
            # Windows path-based stamp runs after the symlink check, then re-syncs.
            _stamp_by_path(tmp_path, observed_at)
            _fsync_no_follow(tmp_path)
        os.replace(tmp_path, cache_path)
        logger.info(ls.HASH_CACHE_SAVED, count=len(hashes), path=cache_path)
        return True
    except OSError as e:
        _log_hash_cache_save_failed(cache_path, e)
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError as cleanup_error:
            logger.warning(
                "Could not remove the temporary cache file {path} ({error}); it is inert, since nothing reads a .tmp path, but it can be deleted by hand",
                path=tmp_path,
                error=cleanup_error,
            )
        return False


def _trustworthy_cache_mtime(cache_path: Path) -> float:
    """The cache mtime to compare files against, or 0.0 if it cannot be trusted.

    Both readers use this instant as a watermark: "every file at or below it is
    already accounted for". A stamp AHEAD of the wall clock makes that true of
    EVERY file on disk however recently edited, so nothing is re-hashed, the
    edit never reaches the graph, and no later run corrects it because the
    stamp stays ahead (issue #1665). The causes are ordinary -- an NTP step
    backwards, VM suspend and resume, `cp -p` or `rsync -t` from a host whose
    clock ran ahead, a restored backup or a copied container image.

    Returning 0.0 rather than clamping to `time.time()`: clamping is not
    enough, because "now" is never older than an edit made now, so a file
    written in the same instant still satisfies `mtime <= now` and is skipped
    for the wrong reason. 0.0 disables the shortcut entirely and defers to the
    HASH comparison, which is the authority the watermark is only an
    optimisation over. The cost is one re-hash pass on a tree whose cache is
    misstamped; the alternative is losing edits silently and permanently.

    Shared by both readers on purpose. They answer the same question, and a
    guard applied to one of two predicates is the shape that let the indexer
    and the watcher disagree in issue #1636.
    """
    try:
        stamped = cache_path.stat().st_mtime
    except OSError:
        return 0.0
    return 0.0 if stamped > time.time() else stamped


def _load_parser_fingerprint(stamp_path: Path) -> str | None:
    try:
        return stamp_path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _save_parser_fingerprint(stamp_path: Path, fingerprint: str) -> None:
    try:
        stamp_path.write_text(fingerprint, encoding="utf-8")
    except OSError as e:
        logger.warning(
            "Failed to save parser fingerprint to {path}: {error}",
            path=stamp_path,
            error=e,
        )


def _embeddings_marker(state_dir: Path, project_name: str) -> Path:
    """The file whose presence says `project_name` owes an embeddings pass.

    One per project, named by a digest because a project name may hold any
    character: each sync creates and removes only its own, so two projects
    syncing one checkout at once cannot erase each other's debt, as they
    could while one file listed them all (review of PR #3358).
    """
    digest = hashlib.sha256(project_name.encode(cs.ENCODING_UTF8)).hexdigest()
    return state_dir / cs.EMBEDDINGS_PENDING_PROJECT_TEMPLATE.format(digest=digest)


def _embeddings_store_stamp(state_dir: Path, project_name: str) -> Path:
    """The file naming the vector store backend `project_name`'s points are in.

    A pass that settles the project writes the selected backend there. Once
    the setting changes, as when `sqlite` replaced Qdrant as the default, the
    points stay in a store nothing searches, and an unchanged checkout takes
    the in-sync fast path, which never embeds: until the stamp names the
    selected backend the project owes a pass. A checkout synced before the
    stamp existed has none; its points went to the default then, Qdrant, so
    only an install that now selects another backend owes that pass.
    """
    digest = hashlib.sha256(project_name.encode(cs.ENCODING_UTF8)).hexdigest()
    return state_dir / cs.EMBEDDINGS_STORE_PROJECT_TEMPLATE.format(digest=digest)


def _trace_carry_file(state_dir: Path, project_name: str) -> Path:
    """The file holding `project_name`'s runtime observations between the
    delete that takes them off the graph and the write that puts them back."""
    digest = hashlib.sha256(project_name.encode(cs.ENCODING_UTF8)).hexdigest()
    return state_dir / cs.TRACE_CARRY_PROJECT_TEMPLATE.format(digest=digest)


def _importable_folders(
    folders: Iterable[str], layout: PythonLayout
) -> Iterator[tuple[str, bool]]:
    """Those of `folders`, by their paths from the root, whose own names an
    import can lead to, each with whether `layout` has it: the root's, and the
    ones beside a source root or in a `src` folder."""
    roots = {folder for found in layout.roots.values() for _name, folder in found}
    homes = {folder.rpartition(cs.SEPARATOR_DOT)[0] for folder in roots}
    for folder in folders:
        parent, nested, _ = folder.rpartition(cs.SEPARATOR_SLASH)
        if not nested:
            yield folder, folder in layout.tops
        elif (
            parent.rpartition(cs.SEPARATOR_SLASH)[2] == cs.LANG_SRC_DIR
            or parent.replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT) in homes
        ):
            yield folder, folder.replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT) in roots


def _python_layout_file(state_dir: Path, project_name: str) -> Path:
    """The file holding the layout `project_name`'s Python imports were
    resolved by (`python_layout.py`)."""
    digest = hashlib.sha256(project_name.encode(cs.ENCODING_UTF8)).hexdigest()
    return state_dir / cs.PYTHON_LAYOUT_PROJECT_TEMPLATE.format(digest=digest)


_CALLABLE_NODE_TYPES = frozenset({NodeType.FUNCTION, NodeType.METHOD, NodeType.CLASS})
_CLASS_LIKE_TYPES = frozenset({NodeType.CLASS, NodeType.INTERFACE})
_NAMED_TYPES = _CLASS_LIKE_TYPES | {NodeType.ENUM}


def _flow_state_file(state_dir: Path, project_name: str) -> Path:
    """Per-project callable-flow closure state file in `state_dir` (issue #3835)."""
    digest = hashlib.sha256(project_name.encode(cs.ENCODING_UTF8)).hexdigest()
    return state_dir / cs.FLOW_STATE_PROJECT_TEMPLATE.format(digest=digest)


def _load_flow_state(state_path: Path) -> FlowState | None:
    try:
        loaded = loads_json(state_path.read_text(encoding=cs.ENCODING_UTF8))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return FlowState.from_json_dict(loaded)


def _serialize_flow_state(state: FlowState) -> str:
    return json.dumps(state.to_json_dict(), sort_keys=True)


def _flow_state_unchanged(flow_path: Path, state: FlowState) -> bool:
    if flow_path.is_symlink():
        return False
    try:
        return flow_path.read_text(encoding=cs.ENCODING_UTF8) == _serialize_flow_state(
            state
        )
    except (OSError, UnicodeDecodeError):
        return False


def _save_flow_state(state_path: Path, state: FlowState) -> None:
    _replace_state_file(state_path, _serialize_flow_state(state))


def _replace_state_file(state_path: Path, payload: str) -> None:
    """Put `payload` at `state_path` whole, or raise and leave what is there."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = _open_exclusive_temp(state_path)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=cs.ENCODING_UTF8) as out:
            out.write(payload)
            out.flush()
        os.replace(tmp_path, state_path)
    except OSError:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _participants(pointers: Mapping[str, PointerFile]) -> list[str]:
    return [key for key, held in pointers.items() if held.participates]


def _python_file_needs_field_fallback(
    key: str,
    flow: FileFlowFunctions,
    edited: Collection[str],
    held: Collection[str],
    existing_paths: Callable[[], frozenset[str] | None],
) -> bool:
    if flow.language != cs.SupportedLanguage.PYTHON:
        return False
    if flow.calls.attr_calls:
        return True
    if key not in edited:
        return False
    if key in held:
        return bool(flow.calls.handed)
    if flow.classes or flow.ctor_specs or flow.calls.handed:
        return True
    existing = existing_paths()
    return existing is None or key in existing


def _stamp_names_selected_store(stamp: Path) -> bool:
    try:
        stamped = stamp.read_text(encoding=cs.ENCODING_UTF8).strip()
    except FileNotFoundError:
        stamped = str(cs.EMBEDDINGS_STORE_UNSTAMPED)
    except OSError:
        return False
    return stamped == str(settings.VECTOR_STORE_BACKEND)


def _save_embeddings_store(stamp: Path) -> None:
    try:
        stamp.write_text(str(settings.VECTOR_STORE_BACKEND), encoding=cs.ENCODING_UTF8)
    except OSError:
        # Best effort, as for the pending marker: without the stamp the next
        # sync runs the pass again, which is slower but loses nothing.
        logger.debug(ls.EMBEDDINGS_PENDING_NOT_UPDATED)


def _save_embeddings_owed(marker: Path, project_name: str, owed: bool) -> bool:
    """Create or remove `project_name`'s marker; say whether that went through."""
    try:
        if owed:
            # The name is for whoever lists the state directory; the file's
            # presence is what the sync reads.
            marker.write_text(project_name, encoding=cs.ENCODING_UTF8)
        else:
            marker.unlink(missing_ok=True)
    except OSError:
        # Best effort, like the other markers: a read-only state directory
        # must not lose the run to a marker it could not write.
        logger.debug(ls.EMBEDDINGS_PENDING_NOT_UPDATED)
        return False
    return True


def _load_shared_embeddings_owed(marker: Path) -> frozenset[str] | None:
    """The projects a marker shared by every project says owe a pass.

    An earlier build kept one marker for all projects: a JSON list of their
    names, and before that an empty file. Empty without one. None for one
    that names no project, the empty file included, since which project
    failed cannot be told then and every project owes.
    """
    try:
        loaded = loads_json(marker.read_text(encoding=cs.ENCODING_UTF8))
    except FileNotFoundError:
        return frozenset()
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(loaded, list):
        return None
    names = [name for name in loaded if isinstance(name, str)]
    return frozenset(names) if len(names) == len(loaded) else None


class ReingestAborted(RuntimeError):
    """`reingest()` gave up before its first delete or content write.

    Raised for a graph read that failed while the call was still gathering
    what it needs (the module paths, the inbound edges). Nothing has been
    deleted and no definition has been rewritten; the only writes a fresh
    updater may have issued by then are the idempotent Package and Folder
    upserts of its structure hydration, which leave the graph as it was.
    A caller keeps its updater and may simply retry, unlike a failure
    after the deletes began.
    """


class CaptureChangedError(ReingestAborted):
    """Another sync saved a new capture selection for the project.

    An updater holds the selection it was built with, and a file re-ingested
    with it would miss the relationships the new one asks for while its hash
    reads as current. The updater is out of date: a new one takes the saved
    selection.
    """


# The files whose module is their folder's (`base_module_qn`).
_FOLDER_NAMED_FILES = (*cs.PY_PACKAGE_INIT_FILES, cs.MOD_RS)


def _stem_key(file_key: str) -> str:
    """The relative path without its module extension: what same-stem siblings share."""
    path = Path(file_key)
    stem = path_utils.module_stem(path.name)
    parent = path.parent.as_posix()
    return stem if parent == cs.PATH_CURRENT_DIR else f"{parent}/{stem}"


def _flux_stems_of(file_key: str) -> set[str]:
    """The stems a file added or deleted puts in flux, which are those a file
    left alone is a survivor on (`_on_flux_stem`).

    Its own, and for a file named after its folder the stem of the module it
    defines: `x/__init__.py` names `proj.x` as `x.py` and `x.pyi` do, so adding
    or deleting either hands that module between them although the stems
    differ. Without this, an added package left the stub holding `proj.x` and
    itself suffixed to a twin, and a deleted one left `proj.x` with no Module,
    the stub never re-parsed to take it back (issue #2445).
    """
    stems = {_stem_key(file_key)}
    path = Path(file_key)
    if path.name in _FOLDER_NAMED_FILES and path.parent != Path("."):
        stems.add(path.parent.as_posix())
    return stems


def _on_flux_stem(file_key: str, flux_stems: frozenset[str] | set[str]) -> bool:
    """Whether a stem in flux can move the module name of the file at
    `file_key`."""
    return not flux_stems.isdisjoint(_flux_stems_of(file_key))


# Longest first, so `index.d.ts` loses `.d.ts` whole rather than being cut back
# to `index.d` the way a single-suffix strip does.
_MODULE_EXTS_LONGEST_FIRST: tuple[str, ...] = tuple(
    # `str.__len__` rather than `len`: the bare builtin makes the inferred
    # element type `Sized`, which does not satisfy `tuple[str, ...]`, while a
    # lambda trips PLW0108. This spelling passes both gates.
    sorted(cs.JS_TS_MODULE_EXTENSIONS, key=str.__len__, reverse=True)
)


def _module_key(path: str) -> str:
    """A path with any JS/TS module extension removed.

    Applied to BOTH sides of the waiter match, which is the point: a source
    writing `./foo.js` records the extension, while the created file arrives
    as the key `foo.js`. Normalising only one side left them as `foo.js` and
    `foo` and they never met, so an importer using an explicit extension was
    never re-parsed (raised on #1717).

    `PurePosixPath.with_suffix("")` is not enough on its own -- it strips one
    suffix, turning `index.d.ts` into `index.d` rather than `index`.

    A path with no MODULE extension is returned unchanged. Stripping whatever
    suffix it happens to carry cuts a dotted basename in half: `./foo.test`
    became `foo` while the created `foo.test.ts` became `foo.test`, so the two
    forms of the same module missed each other again -- the very asymmetry
    this function exists to remove (raised on #1717).
    """
    for ext in _MODULE_EXTS_LONGEST_FIRST:
        if path.endswith(ext):
            return path[: -len(ext)]
    return path


def _specifier_wanted_keys(present_keys: Iterable[str]) -> set[str]:
    """Extension-free names a created file can be imported by."""
    wanted: set[str] = set()
    for key in present_keys:
        module_key = _module_key(key)
        wanted.add(module_key)
        if key.endswith(cs.COMPONENT_EXTENSIONS):
            wanted.add(str(PurePosixPath(key).with_suffix("")))
        # A created `pkg/index.ts` also satisfies `./pkg`, the directory form.
        as_path = PurePosixPath(module_key)
        parent = as_path.parent.as_posix()
        if as_path.name == cs.JS_INDEX_STEM and parent not in (
            cs.PATH_CURRENT_DIR,
            "",
        ):
            wanted.add(parent)
    return wanted


def _specifier_targets(caller: str, specifiers: Iterable[object]) -> set[str]:
    """What each recorded specifier names, relative to its importer."""
    base = PurePosixPath(caller).parent
    return {
        _module_key(posixpath.normpath((base / specifier).as_posix()))
        for specifier in specifiers
        if isinstance(specifier, str)
    }


def _load_dir_mtimes(cache_path: Path) -> DirMtimesCache:
    """The folder times at `cache_path`, or none when they cannot be used.

    A time too large for a float reads as no folder times, as malformed
    JSON does, and a folder named with a byte that is not UTF-8 (a map
    written before #3722) is dropped, as the hash cache drops such names.
    """
    if not cache_path.is_file():
        return {}
    try:
        with cache_path.open(encoding="utf-8") as f:
            data = load_json(f)
        if isinstance(data, dict):
            return {
                k: float(v)
                for k, v in data.items()
                if isinstance(v, int | float) and is_utf8_name(k)
            }
    except (OSError, ValueError, OverflowError):
        pass
    return {}


def _save_dir_mtimes(cache_path: Path, mtimes: DirMtimesCache) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as f:
            json.dump(mtimes, f)
    except OSError:
        pass


def _touch_empty_json(cache_path: Path) -> None:
    if cache_path.exists():
        return
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as f:
            f.write(cs.JSON_EMPTY_OBJECT)
    except OSError:
        pass


def _is_placeholder_hash_cache(cache_path: Path) -> bool:
    # Read quietly rather than through `_load_hash_cache`, which logs every
    # load: this only classifies the file. One that cannot be read or decoded
    # is not the placeholder `_touch_empty_json` wrote.
    try:
        return loads_json(cache_path.read_text(encoding=cs.ENCODING_UTF8)) == {}
    except (OSError, ValueError):
        return False


def _natural_qn(qualified_name: str) -> str:
    """`pkg.T.M@3` -> `pkg.T.M`: the duplicate marker lives in the last segment.

    Delegates so the marker grammar has one definition. Cutting at the first
    `@` destroys a C# verbatim identifier (`@event` -> ``), issue #2017.
    """
    return qn_markers.natural_qn(qualified_name)


def _registration_order(
    row: ResultRow,
) -> tuple[tuple[tuple[str, ...], str], tuple[int, int]]:
    """Where a definition row's qn fell among its same-named twins.

    A clean build registers files in walk order, and within a file the first
    twin it meets takes the natural qn and each later one an `@line` (then
    `@line_col`) marker in document order. The marker alone cannot order
    twins from two files: an inline `mod b` and the file `b.rs` both declare
    into `a.b` (#2805 review).
    """
    qn = row.get(cs.KEY_QUALIFIED_NAME)
    path = row.get(cs.KEY_PATH)
    position = qn_markers.marker_position(qn) if isinstance(qn, str) else None
    return walk_position(path if isinstance(path, str) else ""), position or (0, -1)


_GLOSS_RELS = frozenset(
    {cs.RelationshipType.ANNOTATES.value, cs.RelationshipType.MENTIONS.value}
)


def _module_holding(name: str, module_paths: Mapping[str, Path]) -> str | None:
    """The file module `name` lives in: its longest dotted prefix that is one.

    The name itself counts, since an import can name a whole module.
    """
    parts = name.split(cs.SEPARATOR_DOT)
    for end in range(len(parts), 0, -1):
        prefix = cs.SEPARATOR_DOT.join(parts[:end])
        if prefix in module_paths:
            return prefix
    return None


def _file_module_holding(name: str, module_paths: Mapping[str, Path]) -> str | None:
    """`_module_holding`, widened from an inline `mod` to its file's module.

    The graph writes a bodied inline `mod`'s node with its file's path, so
    the Module rows read back from it hold the `mod` beside its file's
    module, under a qn nested in the file's. The file's module is the
    shortest dotted prefix on that path, and the only one the module seed
    registers, as a fresh run does (issue #3810).
    """
    holder = _module_holding(name, module_paths)
    if holder is None:
        return None
    path = module_paths[holder]
    parts = holder.split(cs.SEPARATOR_DOT)
    for end in range(1, len(parts)):
        prefix = cs.SEPARATOR_DOT.join(parts[:end])
        if module_paths.get(prefix) == path:
            return prefix
    return holder


def _js_entry_modules(
    targets: Iterable[str], module_paths: Mapping[str, Path]
) -> list[str]:
    """The JS/TS modules import `targets` name, a directory's `index` included.

    `require("./worker")` names `worker` and `import run from "./worker"`
    names `worker.default`, while the module is `worker/index.ts`, which no
    prefix of either spells. A `worker/default.ts` beside it is a module
    under that second qn, so the index is a target of its own rather than a
    fallback for when nothing holds the name.
    """
    return [
        module_qn
        for target in targets
        for name in (target, target.rpartition(cs.SEPARATOR_DOT)[0])
        if (module_qn := js_ts_module_qn(name, module_paths)) is not None
    ]


def _is_c_family(module_qn: str, module_paths: Mapping[str, Path]) -> bool:
    path = module_paths.get(module_qn)
    return (
        path is not None
        and get_language_for_extension(path.suffix) in cs.C_FAMILY_LANGUAGES
    )


def _is_python_source_key(key: str) -> bool:
    return get_language_for_extension(Path(key).suffix) == cs.SupportedLanguage.PYTHON


def _reexport_edge_propagates(
    target_dirty: set[str] | None,
    alias: str | None,
    imported_name: str | None,
) -> tuple[bool, set[str] | None]:
    """Return `(matched, exported_names)` for one Python module IMPORTS edge."""
    if (
        target_dirty is not None
        and imported_name is not None
        and imported_name != cs.IMPORTED_NAME_WILDCARD
        and imported_name not in target_dirty
    ):
        return False, None
    if imported_name == cs.IMPORTED_NAME_WILDCARD:
        return True, None if target_dirty is None else set(target_dirty)
    exported = alias or imported_name
    return True, ({exported} if exported else None)


def _merge_dirty_exports(
    dirty: dict[str, set[str] | None],
    path: str,
    added: set[str] | None,
) -> bool:
    """Merge `added` dirty exported names into `dirty[path]`; True iff it grew."""
    if path not in dirty:
        dirty[path] = None if added is None else set(added)
        return True
    existing = dirty[path]
    if existing is None:
        return False
    if added is None:
        dirty[path] = None
        return True
    if new_names := added - existing:
        existing.update(new_names)
        return True
    return False


def _step_python_reexport_row(
    row: ResultRow,
    dirty: dict[str, set[str] | None],
    dependents: set[str],
    next_frontier: set[str],
) -> None:
    caller_path = row.get(cs.KEY_CALLER_PATH)
    target_path = row.get(cs.KEY_TARGET_PATH)
    if (
        not isinstance(caller_path, str)
        or not isinstance(target_path, str)
        or not _is_python_source_key(caller_path)
        or target_path not in dirty
    ):
        return
    raw_alias = row.get(cs.KEY_ALIAS)
    raw_imported = row.get(cs.KEY_IMPORTED_NAME)
    alias = raw_alias if isinstance(raw_alias, str) and raw_alias else None
    imported_name = (
        raw_imported if isinstance(raw_imported, str) and raw_imported else None
    )
    matched, forwarded = _reexport_edge_propagates(
        dirty[target_path], alias, imported_name
    )
    if not matched:
        return
    dependents.add(caller_path)
    # Only runtime module-level imports populate `caller_path`'s module
    # namespace and can re-export the binding to further consumers.
    if row.get(cs.KEY_IMPORT_SCOPE) is None and _merge_dirty_exports(
        dirty, caller_path, forwarded
    ):
        next_frontier.add(caller_path)


def _parse_shadowed_reexport_rows(
    rows: Sequence[ResultRow],
) -> list[tuple[str, str | None, str | None, str]]:
    parsed: list[tuple[str, str | None, str | None, str]] = []
    for row in rows:
        caller_path = row.get(cs.KEY_CALLER_PATH)
        entries = row.get(cs.CYPHER_KEY_REEXPORTS)
        if not isinstance(caller_path, str) or not isinstance(entries, list):
            continue
        parsed.extend(_decode_shadowed_reexport_entries(caller_path, entries))
    return parsed


def _decode_shadowed_reexport_entries(
    caller_path: str, entries: Sequence[object]
) -> list[tuple[str, str | None, str | None, str]]:
    decoded: list[tuple[str, str | None, str | None, str]] = []
    for entry in entries:
        if not isinstance(entry, str) or entry.count("|") < 2:
            continue
        alias, imported, target_qn = entry.split("|", 2)
        if target_qn:
            decoded.append((caller_path, alias or None, imported or None, target_qn))
    return decoded


def _captured_includers(rows: Iterable[ResultRow]) -> dict[str, set[str]]:
    """{module: the modules whose captured IMPORTS edge ends in it}."""
    includers: dict[str, set[str]] = {}
    for row in rows:
        if (
            row.get(cs.KEY_REL) == cs.RelationshipType.IMPORTS.value
            and row.get(cs.KEY_CALLER_LABEL) == cs.NodeLabel.MODULE.value
            and isinstance(caller := row.get(cs.KEY_CALLER_QN), str)
            and isinstance(target := row.get(cs.KEY_TARGET_QN), str)
        ):
            includers.setdefault(target, set()).add(caller)
    return includers


# Where a quoted include's path splits into the segments it resolves by.
_INCLUDE_PATH_SEPARATORS = re.compile('["/\\\\]')
# The item of `<Type as Trait>::item`, in code and in macro arguments.
_RUST_TRAIT_ITEM = re.compile(r"\bas\b[^;{}]{0,500}?>\s*::\s*((?:r#)?\w+)")


def _project_root_for_single_file(target: Path) -> Path:
    """The project root owning `target`, or its parent when none is found.

    A single-file run used to treat the target's PARENT as the repo root, so a
    file in a subdirectory was keyed relative to that subdirectory: the same
    file indexed as `pkg/module_a.py` by a full build became `module_a.py`,
    with a qualified name to match. The keys differ, so delete-before-reingest
    misses the existing node and a duplicate set is written under the wrong
    key, and `Project.root_path` is overwritten with the subdirectory (#1775).

    Two markers, and they are NOT interchangeable -- the cache outranks `.git`
    at any depth, which is the whole subtlety here:

    * the hash cache (in `state_dir(repo_path)`, or in the tree itself where
      an older cgr wrote it) is written by every directory run, so an
      ancestor holding one is EVIDENCE of the root that actually indexed
      this file. Agreeing with it is the entire point, since disagreeing is
      what writes a second identity for the same file;
    * `.git` is only a GUESS at a root. It earns its place because the cache
      alone leaves a reachable gap -- the first single-file run on a fresh
      clone finds no cache and reproduces #1775 exactly -- but it says nothing
      about what has been indexed.

    Ranking them, rather than taking the nearest of either, is required. A
    submodule or linked worktree puts a `.git` INSIDE a project that owns the
    cache, so a nearest-of-either walk picks the nested marker and keys the
    file as `pkg/module_a.py` where the outer build keyed it as
    `components/inner/pkg/module_a.py` -- reintroducing this very issue one
    level down, and overwriting `Project.root_path` with the nested directory.
    Measured on a nested worktree-style marker during review of this change.

    So: the nearest CACHED ancestor wins; only if there is none does the
    nearest `.git` apply. Two nested caches still resolve to the nearer,
    which is the project that genuinely indexed the target.

    A cache outranks a nearer `.git` only when it lists a file inside that
    nested checkout, which is what makes it evidence about the target. The
    cache lives under CGR_HOME, keyed by the checkout's path, so it outlives
    the tree it describes: a removed checkout's path reused for a different
    tree still holds the old cache, and that tree's nested checkout was never
    indexed from there (Greptile, PR #2557). With no nested `.git` between
    them the cached ancestor still wins whatever it lists. A nested checkout
    added since the enclosing root's last directory run is listed by neither
    and roots at its `.git`, as on a fresh clone, until that run.

    The final fallback is the old behaviour: a target under neither marker is
    not identifiably part of a project here, so there is no root to agree with
    and inventing one (the filesystem root, say) would key it against a tree
    nobody asked to index. That case still keys divergently from a later full
    build of an enclosing directory -- it is a narrowed gap, not a closed one.
    """
    git_root: Path | None = None
    for ancestor in target.parents:
        cache = _hash_cache_marking(ancestor)
        if cache is not None and (
            git_root is None or _cache_lists_under(cache, ancestor, git_root)
        ):
            return ancestor
        if git_root is None and (ancestor / cs.GIT_DIR_NAME).exists():
            git_root = ancestor
    return git_root if git_root is not None else target.parent


def _hash_cache_marking(ancestor: Path) -> Path | None:
    """The hash cache a directory run at `ancestor` wrote, if there is one.

    In its state directory, or in the tree itself where an older cgr wrote
    it. `state_dir`, not `prepare_state_dir`: a lookup must not create a
    state directory for every ancestor it asks about (issue #2427).
    """
    for cache in (
        state_dir(ancestor) / cs.HASH_CACHE_FILENAME,
        ancestor / cs.HASH_CACHE_FILENAME,
    ):
        if cache.is_file():
            return cache
    return None


def _cache_lists_under(cache: Path, root: Path, checkout: Path) -> bool:
    """Whether the run at `root` that wrote `cache` indexed a file in
    `checkout`. Keys are POSIX paths relative to `root`; one that cannot be
    read lists nothing."""
    prefix = f"{checkout.relative_to(root).as_posix()}{cs.SEPARATOR_SLASH}"
    try:
        with cache.open(encoding=cs.ENCODING_UTF8) as f:
            entries = load_json(f)
    except (OSError, ValueError):
        return False
    return isinstance(entries, dict) and any(key.startswith(prefix) for key in entries)


# What PHP finds by its declared name in any file, as syntax and as nodes.
_PHP_DECLARED_BY_NAME = frozenset(
    {cs.TS_PHP_FUNCTION_DEFINITION, *cs.SPEC_PHP_CLASS_TYPES}
) - {cs.TS_PHP_ANONYMOUS_CLASS}
_PHP_DECLARED_LABELS = frozenset(
    {
        cs.NodeLabel.FUNCTION,
        cs.NodeLabel.CLASS,
        cs.NodeLabel.INTERFACE,
        cs.NodeLabel.ENUM,
    }
)


def _php_declared_name(namespace: str | None, name: str) -> str:
    path = (*namespace.split(cs.SEPARATOR_DOT), name) if namespace else (name,)
    return php_class_names.declared_name(path)


def _php_property_names(names: Iterable[str]) -> set[str]:
    """What a module waits on when it read the type of a property of one of the
    classes among `names`."""
    return {
        php_class_names.properties_of(name)
        for name in names
        if name.startswith(cs.SEPARATOR_BACKSLASH)
    }


def _offered_names(node: Node, language: cs.SupportedLanguage) -> set[str]:
    """The simple names a captured definition offers waiting modules."""
    if language == cs.SupportedLanguage.PHP and node.type in _PHP_DECLARED_BY_NAME:
        names = _definition_names(node)
        namespace = enclosing_namespace(node)
        return names | {_php_declared_name(namespace, name) for name in names}
    if language == cs.SupportedLanguage.SQL:
        # A SQL caller waits on the normalized name it wrote: `fee` (any
        # schema) or `billing.fee` (that schema only). The raw identifier
        # (`FEE`, `"Fee"`) would match neither. The graph keeps only the
        # last segment, so an edited file re-offers its qualified names: a
        # caller waiting on one is either linked into the file (re-parsed
        # anyway) or really gains the routine.
        routine = sql_object_reference_name(node)
        return {routine, routine.rsplit(cs.SEPARATOR_DOT, 1)[-1]} if routine else set()
    if language == cs.SupportedLanguage.LEAN:
        # `def Util.helper` offers `helper`, the last part of its name, read
        # by Lean's identifier rule: the grammar's first `name` child is
        # `Util`.
        simple = lean_utils.lean_simple_name(node)
        return {simple} if simple else set()
    if (
        language == cs.SupportedLanguage.JAVA
        and (parent := node.parent) is not None
        and parent.type == cs.TS_PROGRAM
    ):
        # A package edit alone can make these types visible to callers
        # in another source root, even though every simple name stayed.
        names = _definition_names(node)
        package = java_utils.declared_package(parent)
        return names | {java_utils.package_member_key(package, name) for name in names}
    return _definition_names(node)


def _reset_layout_caches(import_processor: ImportProcessor, path: Path) -> None:
    """Drop the per-layout path caches a changed or deleted file
    invalidates."""
    # Julia's stem/declared-module indices: any .jl change invalidates the
    # whole set.
    if path.suffix == cs.EXT_JL:
        import_processor.reset_julia_path_caches()
    # Lean's module index and name index are the same: which file an import
    # names, and which declaration a name, both move with any .lean file or
    # lakefile.
    if path.suffix == cs.EXT_LEAN or path.name in cs.LEAN_LAKEFILES:
        import_processor.reset_lean_caches()
    # A pubspec's `name:` is what Dart `package:` imports resolve by.
    if path.name == cs.DEP_FILE_PUBSPEC:
        import_processor.reset_dart_path_caches()


def _definition_names(node: Node) -> set[str]:
    """Simple names a captured definition node declares: its `name` field, or
    the `name` fields of its named children (a Go `type_declaration` holds
    `type_spec`s), or the identifier under a C++ declarator chain."""
    names: set[str] = set()
    if (name := node.child_by_field_name(cs.FIELD_NAME)) is not None and name.text:
        names.add(name.text.decode(cs.ENCODING_UTF8, errors="replace"))
        return names
    declarator = node.child_by_field_name(cs.FIELD_DECLARATOR)
    while declarator is not None:
        inner = declarator.child_by_field_name(cs.FIELD_DECLARATOR)
        if inner is None:
            if declarator.text:
                names.add(declarator.text.decode(cs.ENCODING_UTF8, errors="replace"))
            break
        declarator = inner
    if names:
        return names
    for child in node.named_children:
        if (name := child.child_by_field_name(cs.FIELD_NAME)) is not None and name.text:
            names.add(name.text.decode(cs.ENCODING_UTF8, errors="replace"))
    return names


def _read_bytes(
    path: Path, *, root: Path | None = None, allow_in_root_symlinks: bool = True
) -> bytes:
    try:
        if root is not None:
            return read_checkout_bytes(
                root, path, allow_in_root_symlinks=allow_in_root_symlinks
            )
        return path.read_bytes()
    except OSError:
        return b""


def _read_regular_bytes(
    path: Path, *, root: Path | None = None, allow_in_root_symlinks: bool = True
) -> bytes:
    """`path`'s bytes, opened without blocking and read only once it proves
    a regular file, as the engine reads one: a named pipe put in a source's
    place after the walk would otherwise stall the run until something wrote
    to it (issue #3721), and a link swapped to point outside `root` is never
    followed (issue #4297). Raises OSError when it cannot be read or is no
    regular file."""
    if root is not None:
        return read_checkout_bytes(
            root, path, allow_in_root_symlinks=allow_in_root_symlinks
        )
    with open(path, "rb", opener=_open_without_blocking) as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise OSError(errno.EINVAL, ex.SOURCE_NOT_REGULAR, str(path))
        return handle.read()


def _read_bytes_or_none(
    path: Path, *, root: Path | None = None, allow_in_root_symlinks: bool = True
) -> bytes | None:
    """`path`'s bytes (`_read_regular_bytes`), or None when it cannot be read
    or is no regular file: a caller's own read of it then reports that as it
    does."""
    try:
        return _read_regular_bytes(
            path, root=root, allow_in_root_symlinks=allow_in_root_symlinks
        )
    except OSError:
        return None


def _held_or_read(
    held: bytes | None, path: Path, *, root: Path | None = None
) -> bytes | None:
    return _read_bytes_or_none(path, root=root) if held is None else held


def _open_without_blocking(path: str, flags: int) -> int:
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0))


def _scanned_flow_definitions(
    files: Mapping[str, FileFlowFunctions], names: Collection[str]
) -> list[tuple[str, str]]:
    """Definitions of `names` in files already scanned for this sync, so a
    wrapper or factory added or edited in the same sync is followed before it
    reaches the graph (Greptile, PR #3812)."""
    wanted = set(names)
    return [
        (path, fn.name)
        for path, flow in files.items()
        for fn in flow.functions
        if fn.name in wanted
    ]


def _read_planned_bytes(
    planned_bytes: dict[str, bytes],
    key: str,
    path: Path,
    *,
    root: Path | None = None,
) -> bytes | None:
    """Read raw bytes once per incremental plan, preserving read errors.

    Returns None only when the file vanished on disk, was replaced by a
    directory, or was rejected as an outside/non-regular path; a temporarily
    unreadable file raises OSError so planning aborts before any deletion
    rather than substituting b"" and caching an empty flow scan
    (CodeRabbit, PR #3812; issue #4297).
    """
    if (raw := planned_bytes.get(key)) is not None:
        return raw
    try:
        raw = (
            read_checkout_bytes(root, path, allow_in_root_symlinks=True)
            if root is not None
            else path.read_bytes()
        )
    except CheckoutPathRejected:
        return None
    except OSError:
        if _vanished(path) or path.is_dir():
            return None
        raise
    planned_bytes[key] = raw
    return raw


def _read_source(path: Path, *, root: Path | None = None) -> bytes | None:
    return _read_bytes_or_none(path, root=root)


def _interface_sources(
    changed_entries: list[tuple[Path, str, bool, bytes]], excluded: Collection[str]
) -> list[tuple[Path, str, bytes]]:
    """The re-indexed files whose interface may have held, with the bytes the
    parse will read: a file added by the run has no stored interface, and a
    flux-stem or package-flip sibling's module qn itself may move."""
    return [
        (path, key, data)
        for path, key, is_new, data in changed_entries
        if not is_new and key not in excluded
    ]


def _project_defaults(
    ingestor: IngestorProtocol,
    name: str,
    root: Path,
    *,
    state_dir: Path | None,
    single_file: bool,
) -> tuple[CaptureSelection | None, cs.PythonFrontend | None, str | None]:
    if not isinstance(ingestor, QueryingIngestorProtocol):
        return None, None, None
    try:
        rows = ingestor.fetch_all(
            cq.CYPHER_PROJECT_CAPTURE, {cs.KEY_PROJECT_NAME: name}
        )
    except Exception as exc:
        # Only a cacheless rebuild resolves every file again. A partial run
        # must not mix saved selections with defaults on unchanged files.
        cached = (
            (state_dir / cs.HASH_CACHE_FILENAME).is_file()
            if state_dir is not None
            else _hash_cache_marking(root) is not None
        )
        if single_file or cached:
            raise
        logger.warning(
            "Could not read saved settings for {}. A full rebuild will use configured defaults.",
            name,
        )
        return None, None, str(exc)
    if not rows or rows[0].get(cs.KEY_ROOT_PATH) != str(root.resolve()):
        return None, None, None
    names = rows[0].get(cs.KEY_CAPTURED_RELATIONSHIPS)
    frontend = rows[0].get(cs.KEY_PYTHON_FRONTEND)
    selection = (
        recorded_capture([name for name in names if isinstance(name, str)])
        if isinstance(names, list)
        else None
    )
    mode = next((item for item in cs.PythonFrontend if item.value == frontend), None)
    return selection, mode, None


def _semantic_frontend_languages(
    python_frontend: cs.PythonFrontend,
) -> frozenset[cs.SupportedLanguage]:
    # A semantic frontend binds calls with its own model of the callee (Jedi
    # infers from bodies the fingerprint leaves out), so its languages'
    # callers re-parse as before.
    languages: set[cs.SupportedLanguage] = set()
    if python_frontend != cs.PythonFrontend.HEURISTIC:
        languages.add(cs.SupportedLanguage.PYTHON)
    if settings.RUST_FRONTEND != cs.RustFrontend.TREESITTER:
        languages.add(cs.SupportedLanguage.RUST)
    if settings.TS_FRONTEND != cs.TsFrontend.TREESITTER:
        languages.update(cs.JS_TS_LANGUAGES)
    if settings.PHP_FRONTEND != cs.PhpFrontend.TREESITTER:
        languages.add(cs.SupportedLanguage.PHP)
    if settings.JAVA_FRONTEND != cs.JavaFrontend.HEURISTIC:
        languages.add(cs.SupportedLanguage.JAVA)
    return frozenset(languages)


def _log_skipped_symlinks(repo_path: Path, rel_paths: Sequence[str]) -> None:
    # Each link at DEBUG and one count at INFO, so a module missing from the
    # graph can be traced to the link that was not followed (issue #2451).
    if not rel_paths:
        return
    root = repo_path.resolve()
    for rel_path in sorted(rel_paths):
        target = Path(os.path.realpath(repo_path / rel_path))
        if target.is_relative_to(root):
            inside = target.relative_to(root).as_posix()
            logger.debug(
                f"Skipping symlink {rel_path}: its target {inside} is in the repository and is indexed only under its own path"
            )
        else:
            logger.debug(
                f"Skipping symlink {rel_path}: its target {target} is outside the repository and is never read"
            )
    logger.info(
        f"Skipped {len(rel_paths)} symlink(s): links are not followed, so a target outside the repository is never read and one inside it is indexed only under its own path (each is logged at DEBUG)"
    )


def _log_skipped_entries(template: str, rel_paths: Sequence[str]) -> None:
    # One warning per run naming every entry, so a file missing from the
    # graph is traced to the rule that left it out (issues #3721, #3722).
    if not rel_paths:
        return
    names = sorted(readable_name(rel_path) for rel_path in rel_paths)
    logger.warning(template.format(count=len(names), paths=", ".join(names)))


class _EngineReads(NamedTuple):
    """What the Rust engine read of one language family's files for a run:
    those pass 2 reached that it held no read of, those it could not read, and
    the md5 of the bytes it read of each other, all by path from the root."""

    family: str
    unread: Collection[str]
    unreadable: Collection[str]
    digests: Mapping[str, str]


def _run_each(*steps: Callable[[], None]) -> None:
    """Run each of `steps` whatever the one before it raised, a Ctrl+C too."""
    if not steps:
        return
    try:
        steps[0]()
    finally:
        _run_each(*steps[1:])


class _FlowMoves(NamedTuple):
    # The call sites whose callbacks a sync may move (issue #3781, #3835): the
    # edited files, those among them whose calls changed, the deleted ones,
    # how a file the closure has not read yet is read, the edited files whose
    # interface fingerprint held, and all eligible Python keys to fall back on
    # when the persisted flow-state file is unavailable on a batch sync.
    edited: Collection[str]
    changed: Collection[str]
    gone: Collection[str]
    read: Callable[[str], tuple[Path, bytes] | None] | None
    held: Collection[str] = ()
    fallback_py_keys: Collection[str] | None = None


def _gained_flow_holders(
    files: Mapping[str, FileFlowFunctions],
    edited: Collection[str],
    flow_names: FlowNames,
    queried: dict[str, frozenset[str]],
) -> dict[str, Collection[str]]:
    """Files that gained flow names since `queried` was last updated."""
    joined: dict[str, Collection[str]] = {}
    for key, flow in sorted(files.items()):
        names = flow.relays(flow_names) if key in edited else flow.names(flow_names)
        asked = queried.get(key, frozenset())
        if gained := names - asked:
            joined[key] = gained
            queried[key] = asked | gained
    return joined


@dataclass
class _FileScan:
    """Per-run accumulator of `_process_files`'s hash pass and its dependents."""

    new_hashes: FileHashCache = field(default_factory=dict)
    skipped_count: int = 0
    unreadable_count: int = 0
    unreadable_keys: set[str] = field(default_factory=set)
    current_file_keys: set[str] = field(default_factory=set)
    changed_entries: list[tuple[Path, str, bool, bytes]] = field(default_factory=list)
    # The entries of `changed_entries` the dependents expansion queued, not
    # the hash pass: the file plan hand-off gives them their own reason.
    dependent_keys: set[str] = field(default_factory=set)
    single_gone_key: str | None = None

    def reparse_reasons(self) -> dict[str, cs.ReparseReason]:
        """Why each queued file re-parses: new, changed, or queued as a
        dependent of a change."""
        return {
            file_key: self._reparse_reason(file_key, is_new)
            for _fp, file_key, is_new, _b in self.changed_entries
        }

    def _reparse_reason(self, file_key: str, is_new: bool) -> cs.ReparseReason:
        if is_new:
            return cs.ReparseReason.NEW
        if file_key in self.dependent_keys:
            return cs.ReparseReason.DEPENDENT
        return cs.ReparseReason.CHANGED


def _mark_unread_in_scan(scan: _FileScan, key: str, path: Path) -> None:
    # Left unparsed, its subtree stays (or is pruned if it vanished), and the
    # mark has the next run read it again: an unchanged hash would let that run
    # skip it for good (#3985 review).
    scan.unreadable_keys.add(key)
    if key in scan.new_hashes or not _vanished(path):
        scan.new_hashes[key] = cs.HASH_CACHE_UNREADABLE


@dataclass
class _PruneTally:
    """What `_prune_orphan_nodes` leaves for after its per-label sweeps."""

    registry_skipped: int = 0


# This run's derivation, as repo-relative paths: the package directories, and
# every directory the walk admitted.
type _StructureNow = tuple[set[str], set[str]]


class _Orphan(NamedTuple):
    """One node the prune deletes, as it read it."""

    path: str
    key: str
    # A Package is deleted only while it still holds the path it was judged
    # by, so a checkout sharing its project name keeps the one it wrote.
    absolute_path: str
    # A Folder whose directory is on disk but outside this run's walk: another
    # project over the same files may still hold it.
    unadmitted: bool = False


def _reindexed_keys(changed_entries: list[tuple[Path, str, bool, bytes]]) -> list[str]:
    """The changed files that were indexed before this run, sorted."""
    return sorted(
        file_key for _fp, file_key, is_new, _b in changed_entries if not is_new
    )


def _added_and_modified_entries(
    changed_entries: list[tuple[Path, str, bool, bytes]], is_full_build: bool
) -> tuple[list[tuple[str, bytes]], list[tuple[str, bytes]]]:
    """The added and the modified files' bytes, for the waiter lookups."""
    # An ADDED file has no inbound edges for the caller query to follow:
    # the files that referenced it while it was missing recorded the
    # names they could not resolve, and are found from those (issue
    # #1568). The importer lookup existed for the scoped path only.
    # On a full build every file is new and the graph holds no waiter,
    # so the lookup (which parses each added file once more) is skipped.
    added_entries = (
        []
        if is_full_build
        else [
            (file_key, file_bytes)
            for _fp, file_key, is_new, file_bytes in changed_entries
            if is_new
        ]
    )
    modified_entries = (
        []
        if is_full_build
        else [
            (file_key, file_bytes)
            for _fp, file_key, is_new, file_bytes in changed_entries
            if not is_new
        ]
    )
    return added_entries, modified_entries


def _restore_csharp_method_facts(
    processor: DefinitionProcessor, qn: str, row: ResultRow
) -> None:
    # An unchanged C# method's call shape, generic-ness and implicit
    # conversion, as `_record_ingested_method` records them at a parse.
    if (shape := csharp_graph_facts.method_call_shape(row)) is not None:
        processor.csharp_call_shapes[qn] = shape
        if shape.type_parameters:
            processor.csharp_generic_methods.add(qn)
    if (conversion := csharp_graph_facts.method_conversion(row)) is not None:
        class_qn = qn.split(cs.CHAR_PAREN_OPEN, 1)[0].rpartition(cs.SEPARATOR_DOT)[0]
        processor.csharp_implicit_conversions.setdefault(class_qn, []).append(
            conversion
        )
    # What a chained call off it is typed by (`Holder.Get().M()`).
    if (returned := csharp_graph_facts.method_return_type(row)) is not None:
        processor.csharp_method_return_types.setdefault(qn, returned)


def _drop_class_keyed_entry(
    processor: DefinitionProcessor, owner_module: dict[str, str], qn: str
) -> None:
    """Drop one removed class's rows from the class-keyed maps."""
    processor.class_inheritance.pop(qn, None)
    processor.class_field_types.pop(qn, None)
    processor.csharp_generic_shapes.pop(qn, None)
    processor.csharp_implicit_conversions.pop(qn, None)
    # Parsed classes leave the arity map through #1769's sweep; a class an
    # incremental run rehydrated has no owner record there.
    processor.csharp_class_generic_arity.pop(qn, None)
    # Popped only now: #1769's sweep, which runs first, reads it.
    processor.csharp_class_owner_module.pop(qn, None)
    processor.rust_variant_payload_types.pop(qn, None)
    drop_callable_fields(processor.cpp_callable_fields, qn)
    # A Rust struct's guard-inner and element maps go with its field types:
    # the re-parse records them only for fields that still have one, and a
    # field retyped from `Mutex<State>` to a lock of its own kept unwrapping
    # to State at `.lock()` (a scoped re-ingest reads the old map back from
    # the graph before it re-parses).
    processor.class_field_guard_inner.pop(qn, None)
    processor.class_field_element_types.pop(qn, None)
    # A partial part leaves its group too. The group list is the
    # very list `_csharp_partial_index` holds under the syntactic
    # key, so removing the part there keeps both views in step;
    # without this a re-parse appended the part again and a deleted
    # part kept typing its siblings' members (issue #2016).
    if (group := processor.csharp_partial_groups.pop(qn, None)) is not None:
        # One pass, and IN PLACE: the list is the very object
        # `_csharp_partial_index` holds, so rebinding a new list
        # would leave that view holding the old one (bot review).
        group[:] = [part for part in group if part != qn]
    # Same ownership, same reason (issue #1629): every C# class has
    # an entry, not only the generic ones #1769's sweep covers.
    namespaced = processor.csharp_class_namespaced.pop(qn, None)
    if namespaced is not None:
        carriers = processor.csharp_namespaced_qns.get(namespaced)
        if carriers is not None:
            carriers.discard(qn)
            if not carriers:
                del processor.csharp_namespaced_qns[namespaced]
    # The owner record goes with them: it names a file this updater
    # no longer has, and keeping it would re-sweep the same qn on the
    # next deletion of a file that happens to reuse the module qn.
    owner_module.pop(qn, None)


def _drop_implementers(
    implementers_by_interface: dict[str, set[str]], removed: set[str]
) -> None:
    """Forget the parsed implementer pairs of classes a removed file declared."""
    # A class that stopped implementing an interface kept its pair on a
    # reused updater, and a call typed to the interface still reached its
    # method as the sole implementer's (#2403 review). The re-parse records
    # the pairs the class still has. In place: the call resolver holds the
    # map by reference.
    if not removed:
        return
    emptied = []
    for interface_qn, implementers in implementers_by_interface.items():
        implementers -= removed
        if not implementers:
            emptied.append(interface_qn)
    for interface_qn in emptied:
        del implementers_by_interface[interface_qn]


def _pop_owned(owner_module: dict[str, str], module_qns: Collection[str]) -> set[str]:
    """Remove and return the qns `owner_module` attributes to `module_qns`."""
    owned = {qn for qn, module_qn in owner_module.items() if module_qn in module_qns}
    for qn in owned:
        del owner_module[qn]
    return owned


def _carried_pair_rows(
    captured: Iterable[ResultRow],
) -> tuple[list[ResultRow], list[ResultRow]]:
    """Captured inbound IMPLEMENTS and Rust OVERRIDES edges, as read-back rows."""
    # Spelled as CYPHER_ALL_IMPLEMENTS and CYPHER_ALL_RUST_OVERRIDES return
    # them, so the read-back treats an edge it will restore like one it read.
    implements: list[ResultRow] = []
    overrides: list[ResultRow] = []
    for row in captured:
        rel = row.get(cs.KEY_REL)
        source, target = row.get(cs.KEY_CALLER_QN), row.get(cs.KEY_TARGET_QN)
        if rel == cs.RelationshipType.IMPLEMENTS.value:
            implements.append({cs.KEY_CHILD_QN: source, cs.KEY_BASE_QN: target})
        elif rel == cs.RelationshipType.OVERRIDES.value and _is_rust_method_edge(row):
            overrides.append({cs.KEY_FROM_QN: source, cs.KEY_TO_QN: target})
    return implements, overrides


def _prefix_test(module_qn_prefixes: Collection[str]) -> Callable[[str], bool]:
    """Whether a qn is one of `module_qn_prefixes` or sits beneath one.

    The state sweeps ask it of every entry of every map for each re-parsed
    file, so the dotted forms are built once per sweep rather than per entry
    (issue #3781)."""
    exact = frozenset(module_qn_prefixes)
    dotted = tuple(f"{prefix}{cs.SEPARATOR_DOT}" for prefix in exact)
    return lambda qn: qn in exact or qn.startswith(dotted)


def _absent_character(texts: Iterable[str]) -> str:
    """A character none of `texts` holds, to join them by and split them
    again: a control character first, else one from the private use area."""
    used = {character for text in texts for character in text}
    return next(
        character
        for code in itertools.chain(range(0x1F, 0, -1), itertools.count(0xE000))
        if (character := chr(code)) not in used
    )


class _ForeignQns:
    """The qns a re-parsed file's sweep leaves to others: each a span of a
    module it does not touch records, read off the span map's index when
    asked, and those a direct registration still holds."""

    __slots__ = ("_locations", "_touched", "_registered")

    def __init__(
        self,
        locations: FunctionLocations,
        touched: Collection[str],
        registered: Collection[str],
    ) -> None:
        self._locations = locations
        self._touched = touched
        self._registered = registered

    def __contains__(self, qualified_name: object) -> bool:
        return qualified_name in self._registered or (
            isinstance(qualified_name, str)
            and self._locations.recorded_outside(qualified_name, self._touched)
        )


def _scanned_span_ownership(
    locations: Mapping[FunctionSpanKey, FunctionLocation], touched: Collection[str]
) -> tuple[set[str], set[str]]:
    """The qns the spans of `touched` modules record, and those the others'
    do, read from every span: a map with no index of its own."""
    owned: set[str] = set()
    foreign: set[str] = set()
    for (module, _line, _col), location in locations.items():
        (owned if module in touched else foreign).add(location.qualified_name)
    return owned, foreign


def _module_qns_at(module_map: Mapping[str, Path], path: Path) -> set[str]:
    """The module qns `module_map` holds at `path`: off its index where it
    keeps one (`ModuleFilePaths`), else read from every entry."""
    if isinstance(module_map, ModuleFilePaths):
        return module_map.qns_at(path)
    return {qn for qn, held in module_map.items() if held == path}


def _with_unwalked_engine_files(
    walked: list[tuple[Path, str]], reparse: Mapping[str, Path]
) -> list[tuple[Path, str]]:
    """`walked` with each Go or JS/TS file of `reparse` it does not list, as a
    re-ingest admits a file by its path, which a folder the walk cannot list
    hides from the walk: at its place in the walk's order, so the engine
    reads and claims it as pass 2 parsed it, and writes its rows."""
    listed = {key for _path, key in walked}
    unwalked = [
        (path, key)
        for key, path in reparse.items()
        if key not in listed
        and (
            get_language_for_extension(path.suffix) == cs.SupportedLanguage.GO
            or js_ts_engine.is_js_ts_path(path)
        )
    ]
    if not unwalked:
        return walked
    return sorted([*walked, *unwalked], key=lambda item: walk_position(item[1]))


def _md5_hex(data: bytes | None) -> str | None:
    """The md5 of `data` as lowercase hex; None for no data."""
    if data is None:
        return None
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def _go_package_dirs(keys: Iterable[str]) -> set[str]:
    return {
        PurePosixPath(key).parent.as_posix() for key in keys if key.endswith(cs.EXT_GO)
    }


def _go_manifest_removed(repo_path: Path, root: str) -> bool:
    """Whether the `go.mod` of the module at `root` is confirmed removed:
    nothing at its path, or no regular file there.

    A link to nothing, or round to itself, counts as removed:
    `go_sources.module_root` and the module discovery both pass over one, so the
    folder's files are the enclosing module's, which takes the debt. A manifest that is there but
    cannot be read, or whose folder cannot be searched, is not: the
    discovery leaves its module out of the type checker's run, but its
    files still map to it, and nothing else would owe their check."""
    try:
        mode = (repo_path / root / cs.DEP_FILE_GOMOD).stat().st_mode
    except OSError as exc:
        return _is_gone_error(exc)
    return not stat.S_ISREG(mode)


def _go_heirs(
    held: Sequence[tuple[str, str]], modules: frozenset[str]
) -> frozenset[str]:
    """The modules holding a Go file of `held` (each file's key and its
    module) that lies under the folder of any of `modules`."""
    return frozenset(
        module
        for key, module in held
        if any(
            root == cs.PATH_CURRENT_DIR or key.startswith(root + cs.SEPARATOR_SLASH)
            for root in modules
        )
    )


def _relinked_edge(row: ResultRow) -> bool:
    """A captured edge its source's language links again on every run
    (`cs.RELINKED_EVERY_RUN`)."""
    # Go's IMPLEMENTS and OVERRIDES are recomputed every run from every
    # method set (issue #2483), so a pair that still holds comes back without
    # this edge. Restored, one an edit took away stayed: a method in a file
    # the sync never re-parsed kept its OVERRIDES into an interface that had
    # gained a method its type lacks, and a pair that changed source kept
    # the label it had before.
    language = _stored_language(row.get(cs.KEY_CALLER_PATH))
    if language is None:
        return False
    return row.get(cs.KEY_REL) in cs.RELINKED_EVERY_RUN.get(language, frozenset())


def _is_rust_method_edge(row: ResultRow) -> bool:
    """A captured edge between two Methods out of a Rust file."""
    method = cs.NodeLabel.METHOD.value
    path = row.get(cs.KEY_CALLER_PATH)
    return (
        row.get(cs.KEY_CALLER_LABEL) == method
        and row.get(cs.KEY_TARGET_LABEL) == method
        and isinstance(path, str)
        and path.endswith(cs.EXT_RS)
    )


def _settled_count(eligible: Sequence[tuple[Path, str]], scan: _FileScan) -> int:
    """How many files this run settles without a parse.

    Not what the hash pass skipped: a name partner or a caller of a changed
    file parses again although its bytes did not change, and would count twice.
    """
    return max(0, len(eligible) - len(scan.changed_entries))


def _without_stale_targets(
    fact: PendingTypeFact, stale_modules: set[str]
) -> PendingTypeFact:
    # A target defined in a file this re-parse deletes loses its inbound
    # edges with it, so the name that reached it must be resolved again
    # rather than counted as bound (issue #3007 meets #1527).
    if not fact.resolved_returns and not fact.resolved_accepts:
        return fact

    def kept(targets: frozenset[str]) -> frozenset[str]:
        return frozenset(
            target
            for target in targets
            if not any(
                target.startswith(f"{module}{cs.SEPARATOR_DOT}")
                for module in stale_modules
            )
        )

    return fact._replace(
        resolved_returns=kept(fact.resolved_returns),
        resolved_accepts=kept(fact.resolved_accepts),
    )


def _package_modules(module_files: Mapping[str, Path]) -> frozenset[str]:
    # The module qns that are a package's `__init__.py`: a relative import
    # there resolves against the package itself (issue #3192).
    return frozenset(
        qn for qn, path in module_files.items() if path.name in cs.PY_PACKAGE_INIT_FILES
    )


def _holds_flow_reads[**P, R](
    method: Callable[Concatenate["GraphUpdater", P], R],
) -> Callable[Concatenate["GraphUpdater", P], R]:
    """Plan the decorated closure with one `FlowReads` held: the graph is
    not written while the closure plans, so its tables are read once, not
    once a round. A plan inside another keeps the outer one's reads."""

    @functools.wraps(method)
    def held(self: "GraphUpdater", /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self._flow_reads_held():
            return method(self, *args, **kwargs)

    return held


class GraphUpdater:
    """Drive a full or incremental ingest of a repository into the graph.

    Parses each supported source file into definitions, imports, and calls,
    resolves them across files, and streams the resulting nodes and edges to
    the configured ingestor.
    """

    # Each parameter is one input of a run, and `replica` copies them by name.
    def __init__(
        self,  # NOSONAR
        ingestor: IngestorProtocol,
        repo_path: Path,
        parsers: Mapping[cs.SupportedLanguage, Parser],
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        unignore_paths: frozenset[str] | None = None,
        exclude_paths: frozenset[str] | None = None,
        project_name: str | None = None,
        capture: CaptureSelection | None = None,
        skip_embeddings: bool | None = None,
        project_named: bool | None = None,
        state_dir: Path | None = None,
        index_engine: IndexEngineSelection | None = None,
        handoff_dir: Path | None = None,
        python_frontend: cs.PythonFrontend | None = None,
        progress_callback: IndexingProgressCallback | None = None,
    ):
        self._single_file: Path | None = None
        if repo_path.is_file():
            resolved = repo_path.resolve()
            self._single_file = resolved
            repo_path = _project_root_for_single_file(resolved)
        self.project_name = normalize_project_name(project_name, repo_path)
        previous, frontend, self._settings_read_error = _project_defaults(
            ingestor,
            self.project_name,
            repo_path,
            state_dir=state_dir,
            single_file=self._single_file is not None,
        )
        self.capture = capture or previous or default_capture()
        # Whether the selection is the project's own, which another sync may
        # change while a watcher or the MCP server keeps this updater.
        self._capture_inherited = capture is None
        self.python_frontend = python_frontend or frontend or settings.PYTHON_FRONTEND
        # The engine each language is indexed on (docs/reports/PHASE1_SEAMS.md,
        # section 1), resolved here and only here: the watcher, the MCP server
        # and the tests keep one updater across many runs, and a run must
        # never straddle two selections. None reads CGR_INDEX_ENGINE, as
        # `capture` reads CGR_CAPTURE.
        self.index_engine = (
            index_engine if index_engine is not None else default_index_engine()
        )
        self.engines: Mapping[cs.SupportedLanguage, cs.IndexEngine] = MappingProxyType(
            resolve_index_engines(self.index_engine)
        )
        # The languages on Rust: Go, and any other the build lists that the
        # selection puts there. Their files go to the Rust engine, the rest
        # through Python's passes.
        self.rust_languages = frozenset(
            language
            for language, engine in self.engines.items()
            if engine == cs.IndexEngine.RUST
        )
        # Where `run` writes the data two of its stages hand on, the file plan
        # and the project index, for the engine parity checks to compare
        # (docs/reports/PHASE1_SEAMS.md, section 3). None, the default, writes
        # nothing and builds nothing. A parameter, not a setting: the test
        # plugin and the scripts pass it; `cgr` never does. Kept outside the
        # repository, or the next run's walk would index the files.
        self.handoff_dir = handoff_dir
        # Where the incremental-sync state (hash cache, dir mtimes, exclusion
        # stamp, parser fingerprint, pending markers) is read and written.
        # None resolves on first use to this checkout's directory under
        # CGR_HOME (issue #2427), keeping construction free of side effects.
        # A snapshot run points it at a throwaway directory so it neither
        # builds incrementally from a sync's state nor leaves state claiming
        # a live graph is current (issue #2401).
        self._state_dir: Path | None = state_dir
        # A folder given here is the caller's own, which the frame does not
        # name; the default one it names, and its name is compared.
        self._state_dir_given = state_dir is not None
        # `ingestor` stays the raw object for DB queries (QueryProtocol),
        # flushes, and test introspection. `_sink` is a filtering wrapper that
        # drops disabled relationships/nodes at one choke point, so the ~20
        # parser emission sites stay untouched. All emission goes through
        # `_sink`; everything else uses `ingestor`. It also holds back what
        # Python writes for Go's files while the Rust engine writes Go's
        # definition rows (go_engine.py).
        self.ingestor = ingestor
        self._go_rows = go_engine.GoRowsGate(ingestor, self.capture)
        self._progress_callback: IndexingProgressCallback | None = progress_callback
        self._run_started_at: float = 0.0
        self._last_files_processed: int | None = None
        self._last_files_total: int | None = None
        # The definitions the run writes, which the database schema's readers
        # and writers and the topics' publishers and consumers are found among
        # (`_refresh_source_facts`), and what the run reads of topics.
        self._message_plan: MessagePlan | None = None
        self._source_symbols: SourceSymbols | None = None
        # And holds what pass 2 queues of them for the passes after stage 6
        # (type facts, members' types, IMPORTS entries) until the engine's
        # take its place (go_engine.py), JS/TS's beside Go's in the one gate,
        # whose single release puts each file's back in walk order
        # (`_release_engine_facts`).
        self._go_facts = go_engine.GoFactsGate()
        self._sink: IngestorProtocol = self._go_rows
        # True while the current sync re-parses EVERY file (no cache/force):
        # such a run re-resolves all edges itself, so graph reads may degrade
        # on failure; an incremental run's correctness depends on them.
        self._is_full_build = False
        # True when the graph previously indexed this project without the
        # `structure` subtree edges (`DEFINES`/`DEFINES_METHOD`/`CONTAINS_SECTION`),
        # so path-based deletion is needed even if this run turns them back on
        # (issue #3839).
        self._prior_subtree_incomplete = False
        self._prior_subtree_unreadable = False
        self._unmigrated_files_remaining = False
        # path -> module qualified name as the graph records it, read once
        # per rehydration for the requeues (issue #1935).
        self._module_qns_by_path: dict[str, str] | None = None
        # qn -> relationship type -> the types its RETURNS / ACCEPTS reach,
        # read once per incremental rehydration (issue #3007).
        self._resolved_type_targets: dict[str, dict[str, set[str]]] = {}
        # Same mapping for inbound RETURNS / ACCEPTS actually restored by
        # `_restore_inbound_edges`, so requeued type facts do not emit duplicate
        # site-less edges beside the restored located ones (issue #2651).
        self._restored_type_targets: dict[str, dict[str, set[str]]] = {}
        self.repo_path = repo_path
        self.parsers = parsers
        self.queries = queries
        self.project_named = (
            bool(project_name and project_name.strip())
            if project_named is None
            else project_named
        )
        self.simple_name_lookup: SimpleNameLookup = defaultdict(set)
        self.function_registry = FunctionRegistryTrie(
            simple_name_lookup=self.simple_name_lookup
        )
        self.ast_cache = BoundedASTCache(loader=self._load_ast_from_disk)
        # Every file parsed this run, in parse order. The AST cache is bounded
        # and evicts on large repos, so Pass 3 must iterate this full list (not
        # the cache) and re-parse evicted files, or their calls are dropped.
        self._parsed_files: list[tuple[Path, cs.SupportedLanguage]] = []
        # What the notebook reader made of each notebook a run's module-name
        # plan read before pass 2, with the bytes it read, for
        # `_process_notebook` to take instead of reading them again.
        self._notebooks_read: dict[
            Path, tuple[bytes, NotebookSource | NotebookSkipped]
        ] = {}
        # Per run: files of a supported language whose grammar is not
        # installed, reported once the run has seen every file (#2905).
        self._missing_grammar_files: Counter[cs.SupportedLanguage] = Counter()
        self.unignore_paths = unignore_paths
        self._configured_unignore_paths = unignore_paths
        self._delombok_overlay: dict[str, bytes] = {}
        self._delombok_state_changed = False
        # Whether the LAST `reingest` call got past its read-only prologue
        # into deletes and writes. Callers persisting recovery state use it to
        # tell "nothing changed, retry freely" from "partial, needs recovery"
        # (#1705 review, round 7).
        self.reingest_mutated = False
        self._delombok_stale_keys: set[str] = set()
        self._delombok_state_candidate: dict = _EMPTY_DELOMBOK_STATE.copy()
        self.exclude_paths = exclude_paths
        # None defers to the CGR_SKIP_EMBEDDINGS setting so env-configured
        # callers (MCP, workspace sync) opt out without a CLI flag.
        self.skip_embeddings = (
            settings.SKIP_EMBEDDINGS if skip_embeddings is None else skip_embeddings
        )
        self._embeddings_interrupted = False
        self.skipped_because_in_sync = False
        # Whether the current run has saved its graph and sync state; see
        # `run`. A caller interrupted mid-run reads it to tell a partial graph
        # from a whole one (issue #2442).
        self.committed = False
        self._collected_dir_mtimes: DirMtimesCache = {}
        self._cpp_frontend_covered: frozenset[str] = frozenset()
        # Module-qn claims `_forget_flux_stem_qns` dropped this run, by file
        # key, so a survivor that turns out unreadable gets its claim back.
        self._forgotten_flux_claims: dict[str, tuple[str, Path]] = {}
        self._pending_flux_sweep: dict[str, tuple[str, Path]] = {}
        # Hybrid-mode macro uses awaiting a caller: attribution needs the
        # tree-sitter definition spans, which exist only after Pass 2.
        self._pending_cpp_macro_calls: list[PendingMacroCall] = []
        # Hybrid-mode expansion-produced calls (call text lives inside a
        # macro body): BOTH ends join to tree-sitter spans after Pass 2.
        self._pending_cpp_expansion_calls: list[PendingExpansionCall] = []
        self._pending_cpp_calls: list[Invocation] = []
        # Definition spans read back from the graph on incremental runs:
        # an expansion call's CALLEE may live in an UNCHANGED file whose
        # spans Pass 2 never recorded this run.
        self._rehydrated_cpp_spans: dict[str, list[CppDefinitionSpan]] = {}
        # C# Roslyn hybrid facts awaiting their join point: partial
        # declaration groups join to Class qns after Pass 2, and LINQ
        # query-operator calls join to function locations after Pass 3.
        self._csharp_partial_decls: list[list[tuple[str, int]]] = []
        self._csharp_query_calls: list[QueryCall] = []
        self._csharp_members: MemberFacts | None = None
        # Files (re)parsed by Pass 2 this run: the only files whose
        # definition spans exist for hybrid macro-call attribution.
        self._reparsed_file_keys: set[str] = set()
        # The bytes a scoped re-ingest judged a file's interface on, which its
        # re-parse then reads instead of the disk (issue #2531).
        self._reingest_pinned_sources: dict[str, bytes] = {}
        # The callable-flow closure's graph reads while it plans
        # (`_holds_flow_reads`).
        self._flow_reads: FlowReads | None = None
        # The trace-derived CALLS edges `run()` read before deleting the
        # re-parsed subtrees, re-applied once Pass 3 has rebuilt the static
        # edges (issue #2429), and the files the run deleted, whose edges must
        # not follow their qualified names onto a same-stem survivor.
        self._captured_trace_edges: list[CapturedTraceEdge] = []
        # What a killed sync left saved that the current call does not put
        # back itself, so its end must leave it saved.
        self._interrupted_trace_edges: list[CapturedTraceEdge] = []
        self._trace_gone_paths: frozenset[str] = frozenset()
        # The edges into re-indexed files that `_process_files` captured, held
        # for `run()` to restore once the deferred stages have registered
        # every re-parsed definition (issue #3270).
        self._pending_inbound_edges: list[ResultRow] = []
        # The file keys the current `reingest` call will delete and re-parse
        # (changed, deleted, dependents, same-stem survivors), published right
        # before `before_write` runs so a caller can capture exactly that set
        # while nothing has been written yet (issue #1718). Set only while
        # `before_write` runs; empty before and after, whether the hook
        # returned, refused or was never given.
        self.reingest_scope: tuple[str, ...] = ()
        self._exclusion_match: bool | None = None
        # Project provenance can match while the exclusion set changes. Keep
        # the old cache in that case so newly excluded files can be removed.
        self._cache_project_match: bool | None = None
        # Set when a run that needed the graph's module paths could not read
        # them: the reconciliation it was meant to do may not have happened,
        # so that run must not stamp its exclusion set as reconciled.
        self._graph_state_unknown: bool = False
        # Set when an orphaned cache could not be deleted: the file is still on
        # disk, so this run must ignore it in memory rather than trust it
        # (issue #1647).
        self._cache_discarded_in_memory: bool = False
        # A parser input changed since the graph was built (issue #1977):
        # the hash cache describes files parsed by other inputs, so this run
        # ignores it and re-parses every file once. Set per run.
        self._parser_changed: bool = False
        # The text each file held when the graph was last built, on a run that
        # re-parses files nobody edited, and where the notes on definitions
        # without a content hash sat before it (`gloss_upgrade`). Set per run.
        self._hashes_of_last_parse: FileHashCache = {}
        self._note_places: list[NotePlace] = []
        # Written at the post-flush commit point in `run`, never inside
        # `_process_files` (issue #1615).
        self._pending_hash_cache: tuple[Path, FileHashCache] | None = None
        self._pending_dir_mtimes: tuple[Path, DirMtimesCache] | None = None
        self._pending_cache_observed_at: float | None = None
        # The files of a run, in walk order, that the Rust engine reads Go's
        # index from when the run hands it back (go_engine.py), or None on a
        # single-file run that re-parses no Go file. Set by pass 2 (by the
        # re-ingest, from the walk), taken at stage 6.
        self._go_engine_files: list[tuple[Path, str]] | None = None
        # The index the engine read for such a run, held from its hand-back
        # to the interface link, which runs on it.
        self._go_engine_index: engine_frame.GoIndexHandle | None = None
        # Folded Go index parts held between `go_engine.go_index` and
        # `_finish_go_hand_back`, so an interrupt in that window still hands
        # them back before captured inbound edges restore.
        self._go_engine_parts: GoIndexParts | None = None
        # The same index once the link has run on it, held for Go's call
        # pass, which the engine runs.
        self._go_engine_calls: engine_frame.GoIndexHandle | None = None
        # The JS/TS files the Rust engine's fold holds (js_ts_engine.py), None
        # on a run that touches none; and
        # the rows it built of those the run re-parsed, from stage 6 until
        # they are written (`_write_js_ts_definition_rows`).
        self.js_ts_engine_files: list[JsTsEngineRead] | None = None
        self._js_ts_engine_rows: Sequence[JsTsFileRows] = ()
        # The same index, held for JS/TS's call pass, which the engine runs
        # (`_run_js_ts_calls_on_the_engine`).
        self._js_ts_engine_calls: engine_frame.JsTsLinkedHandle | None = None
        # What the engine's walks of the calls read of the functions one file
        # hands to another, for the updater's next run, which walks the files
        # it re-parses alone (Python's `_callable_flow`).
        self._js_ts_flows: engine_frame.JsTsFlowsHandle | None = None
        # As much of Python's files, where the engine walks their calls.
        self._python_flows: engine_frame.PythonFlowsHandle | None = None
        # The walk the fold is made from and names the run's modules by, set
        # before pass 2 (by the re-ingest, for a call that touches JS/TS) and
        # taken once the run's tables are filled from the fold.
        self._js_ts_engine_walk: list[tuple[Path, str]] | None = None
        # The engine's fold of the run's Python files at stage 6, where a
        # preview puts Python on Rust (python_engine.py), which the run's
        # tables are filled from (python_hand_back.py), and the walk it is
        # made from, held until they are. None on any other run.
        self.python_engine_index: PythonIndexParts | None = None
        self._python_engine_walk: list[tuple[Path, str]] | None = None
        # Whether the run reads its Python files on the engine, decided before
        # its first write (`_python_engine_ready`). Pass 2 then parses none of
        # them: the engine's read of them ahead of it, held for the fold, and
        # what each file the run re-parses registers at its place in the walk
        # (`_read_python_ahead`).
        self._python_read_by_engine = False
        self._python_read: engine_frame.PythonReadHandle | None = None
        self._python_slots: dict[str, PythonSlotFile] | None = None
        # The re-parsed ones the engine holds no read of, by their path.
        self._python_unread: set[str] = set()
        # Those registered from it, in order, until their rows are written,
        # and what the engine read of them for the passes after stage 6.
        self._python_rows_files: list[Path] = []
        self._python_facts: dict[str, go_engine.GoDefinitionFacts] = {}
        # The bytes of each, as the run hashed them, for the passes after pass
        # 2 that still walk its tree (`_load_ast_from_disk`): the disk may hold
        # a later edit, whose calls are not of the definitions written.
        self._python_sources: dict[Path, bytes] = {}
        # The run's JS/TS files as the engine read them before pass 2, which
        # parses none of them (`_read_js_ts_ahead`), held for the fold; and
        # what the place in the walk of each one the run re-parses registers,
        # by its path from the root. None on a run that touches none.
        self._js_ts_read: engine_frame.JsTsReadHandle | None = None
        self._js_ts_slots: dict[str, JsTsSlotFile] | None = None
        # The JS/TS files the run was to re-parse that the engine holds no
        # read of from ahead of pass 2, whose places registered nothing. The
        # next run reads them again.
        self._js_ts_unread: set[str] = set()
        # What a run's walk hashed of each file, by its path from the root,
        # taken with the walk: a manifest or tsconfig the engine's module
        # resolution read otherwise was edited in between
        # (`_check_js_ts_resolution_reads`).
        self._js_ts_walk_hashes: FileHashCache | None = None
        self._js_resolution_rules_refreshed = False
        self._pending_js_config_hashes: dict[str, str] | None = None
        # The layout this run resolves Python imports by, until its graph is
        # written, and the one the graph was last written by, for a checkout
        # whose state directory cannot be.
        self._pending_python_layout: PythonLayout | None = None
        self._written_python_layout: PythonLayout | None = None
        # The files a stage after the re-parse could not read again, this run
        # or re-ingest (`_mark_unreadable_for_retry`), which a re-ingest
        # marks in the hash cache it publishes.
        self._unreadable_for_retry: set[str] = set()
        self._previous_call_failures: set[str] = set()
        # The Go module roots whose type check did not finish this run or
        # re-ingest (`_run_go_frontend`): the heuristics answered for them.
        self._go_types_degraded: tuple[str, ...] = ()
        # Whether this run's or re-ingest's Go frontend gave facts, and the
        # record of the modules still owed a type check (go_types_owed.py),
        # read at the start of each, with those of them this run checked and
        # read again, which its commit clears (`_settle_go_types_owed`).
        self._go_types_ran = False
        self._go_types_owed = GoTypesOwedState()
        self._go_types_checked: frozenset[str] = frozenset()
        # The module roots the type checker covers (`_go_types_roots`), read
        # once a run, and only by a run that needs them.
        self._go_types_module_roots: frozenset[str] | None = None
        # Of the modules checked, those with a Go file the run could not
        # read again (`_queue_go_files_owed_a_check`).
        self._go_types_unread: frozenset[str] = frozenset()
        # The Go files the engine could not read for this run's index
        # (`_hand_back_go_index`), whose definitions are not back for a
        # captured edge to be restored into.
        self._go_index_unreadable: frozenset[str] = frozenset()
        # Whether an engine read of a Go or JS/TS file saw other bytes than
        # the run commits to its hash cache (`_note_go_reads_apart`,
        # `_note_reads_apart`).
        self._engine_read_apart = False
        # The md5 of the bytes the engine's index was read from, of each Go
        # file it folded, by path from the root, where pass 2 parsed no Go
        # file: what a later read of one is held against (the route scan).
        self._go_engine_digests: dict[str, str | None] = {}
        # Folded bytes (md5, bytes) of re-parsed slotted files, Go's and
        # JS/TS's, kept while EXPOSES capture is enabled so a racing edit
        # before the route scan preserves the handler's routes
        # (`_load_route_module_ast`).
        self._slot_route_sources: dict[str, tuple[str, bytes]] = {}
        # The Go files pass 2 re-parsed, or registered from the engine's read
        # (`_register_go_slot`), while their rows are the engine's, in the
        # order it did, each with the md5 of the bytes the run read of it:
        # the engine writes their rows at stage 6, in place of those
        # `_go_rows` held back (go_engine.py). Set per run.
        self._go_rows_files: list[tuple[Path, str | None]] = []
        # The definitions whose rows the engine wrote, `(label, qn)`, whose
        # deferred containment Python resolves at the end of stage 6 and the
        # engine wrote already.
        self._go_rows_written: frozenset[tuple[str, str]] = frozenset()
        # Whether the store refused a node of the engine's rows, Go's or
        # JS/TS's, whose run stops: an edge captured into it finds nothing to
        # hang on (`_restore_inbound_edges`).
        self._engine_rows_refused = False
        # The JS/TS files whose places in pass 2 registered the engine's read
        # of them (`_register_js_ts_slot`), in the order they did, each with
        # its language: the engine writes their rows at stage 6. Set per run.
        self._js_ts_rows_files: list[tuple[Path, cs.SupportedLanguage]] = []
        # The md5 each file stood at when the run judged it, by its path from
        # the root: a sync's scan, or a re-ingest's hash cache. The engine
        # reads a file the run leaves alone from the disk, which it is held
        # against (`_note_reads_apart`).
        self._js_ts_judged: Mapping[str, str] = {}
        # What the engine read of those files for the passes after stage 6,
        # by path; released with Go's.
        self._js_ts_facts: dict[str, go_engine.GoDefinitionFacts] = {}
        # The run's Go files the engine read before pass 2, where pass 2 reads
        # no Go file (`_read_go_ahead`), held for the fold at stage 6; and
        # what pass 2 registers of each Go file the run re-parses, by its path
        # from the root, which its place in the walk registers instead. None
        # on a run whose pass 2 reads Go. Set per run.
        self._go_read: engine_frame.GoReadHandle | None = None
        # The files that read was read for the rows of, which the fold asks
        # for with it.
        self._go_read_rows: list[str] = []
        # The digest the run commits to its hash cache for each file it does
        # not re-parse, which the engine's read of each such Go file is held
        # against (`_note_go_reads_apart`).
        self._go_committed: Mapping[str, str] = {}
        # The Go files the run was to re-parse that it leaves alone, as the
        # hash pass leaves a file it cannot read: each one in the folder, its
        # Go package, of a file the engine could not read ahead of pass 2 or
        # read other bytes of than the run hashed. Not back until a run reads
        # them.
        self._go_left_alone: set[str] = set()
        self._go_slots: dict[str, list[go_engine.GoSlotDefinition] | None] | None = None
        # The parser fingerprint a full build will stamp, also deferred to the
        # commit point (issue #1634): stamped inside `_process_files` it
        # outlived a build that died before its final flush, and the next run
        # then found the stamp equal to its own and never warned that the
        # graph was built by different parser code.
        self._pending_parser_fingerprint: str | None = None
        self._pending_flow_state: FlowState | None = None
        self._had_prior_hash_cache = False
        self._python_flow_rebuilt_this_run = False
        self._flow_unreadable_py = False
        self._flow_call_sites_this_run: dict[str, CallSiteScan] = {}
        self._flow_reparsed_files: list[tuple[Path, cs.SupportedLanguage]] = []
        # Package paths read from the graph before Pass 1 of an incremental
        # run; None on a full build or when the graph could not be read.
        self._packages_before_run: set[str] | None = None
        # reingest() reads the registry back from the graph once on a fresh
        # updater; a reused one already holds live state (issue #1524).
        self._reingest_hydrated = False
        # Module qns read back from the graph on incremental runs; deferred
        # import verification counts them as real internal targets.
        self._rehydrated_module_qns: set[str] = set()
        # The bodied inline `mod`s the graph records in each file the module
        # seed read, which it leaves out of the module map (issue #3810): the
        # rehydrated set above names them, and a file's state drop must take
        # them out of it as it takes the file's own qn, and sweep the
        # functions in them as its own.
        self._graph_inline_mods: dict[Path, set[str]] = {}
        # Registered project names, read once per run (issue #1970).
        self._registered_projects: list[str] | None = None
        # Whether that read failed: the list then holds this project alone,
        # which cannot tell a nested project's rows from this one's.
        self._registry_unread = False
        self._exposes_cleanup_skipped = False
        # A skipped cleanup whose marker could not be written: this run then
        # leaves no directory-mtime map, which keeps the next run off the
        # in-sync path just as the marker would. When the old map could not
        # be dropped either, the hash cache records every file unconfirmed.
        self._exposes_cleanup_unrecorded = False
        self._exposes_map_kept = False
        self._prune_settled = False

        self.factory = ProcessorFactory(
            ingestor=self._sink,
            repo_path=self.repo_path,
            project_name=self.project_name,
            queries=self.queries,
            function_registry=self.function_registry,
            simple_name_lookup=self.simple_name_lookup,
            ast_cache=self.ast_cache,
            unignore_paths=self.unignore_paths,
            exclude_paths=self.exclude_paths,
            capture=self.capture,
        )
        # A file's captures pin its tree, so they leave the moment the AST
        # cache evicts it; Pass 3 recomputes absent captures from the tree it
        # re-loads, as it already does after `_load_ast_from_disk` (#2926).
        self.ast_cache.on_evict = self._forget_evicted_captures
        # Fallback structural tier for languages with no tree-sitter
        # LanguageSpec (e.g. Ruby), driven by ast-grep pattern configs.
        self.ast_grep_tier = AstGrepTier(self._sink, self.repo_path, self.project_name)
        # Heading structure for documents (issue #1426): Section nodes nested
        # by heading level. Documents have no calls, so they get neither of
        # the code tiers above.
        self.document_tier = DocumentTier(self._sink, self.repo_path, self.project_name)
        # Opt-in ast-grep finding analyzer (issue #413): Pattern/CodeSmell/
        # SecurityIssue nodes from categorized YAML rules, run as a post-pass.
        self.finding_analyzer = FindingAnalyzer(
            self._sink, self.repo_path, self.capture
        )

    def replica(
        self,
        ingestor: IngestorProtocol,
        *,
        state_dir: Path,
        index_engine: IndexEngineSelection | None = None,
        handoff_dir: Path | None = None,
    ) -> Self:
        """A new updater over this one's inputs, writing into `ingestor`.

        The `both` engine mode indexes a test's repository again through two
        of these, one with every language on Python and one with the test's
        own selection, and compares the graphs (docs/reports/PHASE1_SEAMS.md,
        section 2). It copies the repository, parsers, queries, exclusions,
        project name, capture and, unless `index_engine` names another, the
        engine selection; it keeps its sync state in `state_dir` and makes
        no embeddings, so its runs neither read nor change this updater's.
        It writes its hand-offs to `handoff_dir` only, never to this
        updater's, where the two runs would overwrite each other's, and
        does not inherit `progress_callback` so shadow runs never emit
        progress events to the caller's stream.
        """
        replica = type(self)(
            ingestor=ingestor,
            repo_path=self.repo_path,
            parsers=self.parsers,
            queries=self.queries,
            unignore_paths=self._configured_unignore_paths,
            exclude_paths=self.exclude_paths,
            project_name=self.project_name,
            capture=self.capture,
            python_frontend=self.python_frontend,
            skip_embeddings=True,
            project_named=self.project_named,
            state_dir=state_dir,
            index_engine=self.index_engine if index_engine is None else index_engine,
            handoff_dir=handoff_dir,
        )
        # A single-file target keeps the root this updater found for it when
        # it was made: handed the file, the replica would look for the root on
        # disk again, and a marker added since would key it under another.
        replica._single_file = self._single_file
        return replica

    def _emit_frontend(
        self,
        frontend: EmittingFrontend,
        compdb_dir: Path,
    ) -> FrontendEmitResult:
        modules = build_module_qn_map(
            self.repo_path,
            self.project_name,
            self.exclude_paths,
            self.unignore_paths,
        )
        result = frontend.emit(
            FrontendEmitContext(
                ingestor=self._sink,
                repo_path=self.repo_path,
                project_name=self.project_name,
                compdb_dir=compdb_dir,
                function_registry=self.function_registry,
                simple_name_lookup=self.simple_name_lookup,
                structural_elements=self.factory.structure_processor.structural_elements,
                exclude_paths=self.exclude_paths,
                unignore_paths=self.unignore_paths,
                module_names=modules,
                state_dir=self.state_dir,
                parser_fingerprint=self._pending_parser_fingerprint
                or _load_parser_fingerprint(
                    self.state_dir / cs.PARSER_FINGERPRINT_FILENAME
                ),
            )
        )
        result.publish(self._sink, self.function_registry, self.simple_name_lookup)
        return result

    def _run_emitting_frontends(self, phase: FrontendPhase) -> None:
        """Run every registered emitting frontend declaring this phase.

        C++ is dispatched by `_run_cpp_frontend`, which owns the mode gating
        and the compile-database discovery its two modes need, so it is skipped
        here to avoid running it twice (issue #1460).

        A frontend that is unavailable or does not apply is skipped rather than
        failing the run: a missing toolchain must degrade to the tree-sitter
        backbone, which covers every file anyway.
        """
        for language, frontend in EMITTING_FRONTENDS.items():
            if language == cs.SupportedLanguage.CPP:
                continue
            if frontend.phase != phase:
                continue
            try:
                if not frontend.available() or not frontend.applies(self.repo_path):
                    continue
            except Exception:
                logger.warning(
                    f"Emitting frontend for {language} raised while probing availability; skipping it and falling back to tree-sitter for that language."
                )
                continue
            result = self._emit_frontend(frontend, self.repo_path)
            # Covered files union across frontends: each one reports the files
            # it fully owns, and the definition pass must skip all of them.
            if result.covered_files:
                self._cpp_frontend_covered |= result.covered_files

    def _run_cpp_frontend(self) -> None:
        # Optional libclang C++ pre-pass when a compile_commands.json is
        # discoverable. LIBCLANG: emit macro-accurate C/C++ nodes/edges
        # directly (tree-sitter cannot expand macros) and skip covered files
        # in the definition pass. HYBRID: tree-sitter stays the backbone
        # (nothing skipped); libclang layers on only macro Function nodes and
        # #include IMPORTS, whose qns are scheme-identical, and hands back
        # macro uses for span attribution after Pass 2. Missing either
        # condition falls back to tree-sitter.
        # Both pending lists, not just the macro one: an early return below
        # (mode off, libclang absent, no compile_commands.json) would otherwise
        # leave a previous run's expansion calls in place, and the Pass-3
        # consumer would emit CALLS edges for expansions that no longer apply.
        self._cpp_frontend_covered = frozenset()
        self._pending_cpp_macro_calls = []
        self._pending_cpp_expansion_calls = []
        self._pending_cpp_calls = []
        if settings.CPP_FRONTEND not in (
            cs.CppFrontend.LIBCLANG,
            cs.CppFrontend.HYBRID,
        ):
            return
        if not self._repo_has_c_or_cpp_files():
            # HYBRID is the default, so a repo with no C/C++ sources must
            # skip silently instead of warning about libclang or a missing
            # compile_commands.json on every index of a Python/Go project.
            return
        if not cpp_frontend_available():
            logger.warning(
                'C/C++ libclang frontend enabled but libclang is unavailable; using tree-sitter only (no macro Function nodes or #include IMPORTS). Enable it with: pip install "code-graph-rag[cpp]"'
            )
            return
        compdb_dir = find_compile_commands(self.repo_path)
        if compdb_dir is None:
            logger.warning(
                "C/C++ libclang frontend enabled but no compile_commands.json found; using tree-sitter only (no macro Function nodes or #include IMPORTS). Generate one with: cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON (or: bear -- make)"
            )
            return
        logger.info(f"--- C/C++ libclang frontend: {compdb_dir} ---")
        # Dispatched through the EmittingFrontend registry rather than called
        # directly (issue #1178). The mode-to-phase mapping now lives on the
        # frontend, so the two call sites above stay the single place that
        # decides WHEN each phase runs.
        frontend = EMITTING_FRONTENDS.get(cs.SupportedLanguage.CPP)
        if frontend is None:
            return
        result = self._emit_frontend(frontend, compdb_dir)
        if settings.CPP_FRONTEND == cs.CppFrontend.HYBRID:
            self._pending_cpp_calls = result.cpp_calls
            self._pending_cpp_macro_calls = result.pending_macro_calls
            self._pending_cpp_expansion_calls = result.pending_expansion_calls
            logger.info(
                "C/C++ hybrid frontend queued {count} macro use(s) for span attribution".format(
                    count=len(self._pending_cpp_macro_calls)
                    + len(self._pending_cpp_expansion_calls)
                )
            )
            return
        self._cpp_frontend_covered = result.covered_files
        logger.info(
            f"C/C++ libclang frontend covered {len(self._cpp_frontend_covered)} file(s)"
        )

    def _run_csharp_frontend(self) -> None:
        # Optional Roslyn semantic pre-pass. ROSLYN/HYBRID: load the repo's
        # real .csproj/.sln via MSBuildWorkspace and collect facts syntax
        # alone cannot derive: exact INHERITS-vs-IMPLEMENTS base kinds (Pass
        # 2), exact per-invocation call targets (Pass 3), partial-type
        # identity groups (joined after Pass 2), and LINQ query-operator
        # calls (after Pass 3). Missing dotnet, project, or a build/restore
        # failure all fall back to pure tree-sitter (empty facts). Reset first
        # so a reused updater (watch mode) that previously ran hybrid does not
        # keep applying stale facts on a later run with the frontend off.
        # csharp_call_sites is mutated in place because the type-inference
        # engine holds a reference.
        self._reset_semantic_facts()
        mode = settings.CSHARP_FRONTEND
        facts = self._run_semantic_frontend(
            cs.SupportedLanguage.CSHARP,
            off=mode == cs.CSharpFrontend.TREESITTER,
            auto=mode == cs.CSharpFrontend.AUTO,
            find_root=find_csharp_project,
            auto_fallback_log="C# frontend AUTO: dotnet not found; using tree-sitter only",
            unavailable_log="C# Roslyn frontend enabled but dotnet is unavailable; using tree-sitter",
            running_log="--- C# Roslyn frontend: {path} ---",
        )
        if facts is None:
            return
        self._apply_semantic_facts(facts)
        logger.info(
            f"C# Roslyn frontend classified {len(facts.base_kinds)} type base list(s)"
        )
        logger.info(
            f"C# Roslyn frontend facts: {len(facts.resolved_call_sites)} call site(s), {len(facts.partial_groups)} partial group(s), {len(facts.query_calls)} query call(s), {len(facts.external_sites)} external site(s)"
        )

    def _run_semantic_frontend(
        self,
        language: cs.SupportedLanguage,
        *,
        off: bool,
        auto: bool,
        find_root: Callable[[Path], Path | None],
        auto_fallback_log: str,
        unavailable_log: str,
        running_log: str,
    ) -> SemanticFacts | None:
        # The facts of a registered LanguageFrontend pre-pass, or None when it
        # is off, has nothing to augment, or cannot run.
        if off:
            return None
        frontend = FRONTENDS.get(language)
        if frontend is None or not frontend.applies(self.repo_path):
            # Skip silently when the frontend has nothing to augment (no C#
            # project, no go.mod): applicability is the frontend's own rule
            # (issue #1178), so a registered replacement can define its own.
            return None
        if not frontend.available():
            # AUTO promises the compiler only where the toolchain exists, so a
            # missing toolchain is the expected fallback (info); an EXPLICIT
            # request that cannot run stays a warning.
            if auto:
                logger.info(auto_fallback_log)
            else:
                logger.warning(unavailable_log)
            return None
        logger.info(running_log.format(path=find_root(self.repo_path)))
        return frontend.run(self.repo_path, (), rescued_files=self._rescued_files())

    def _rescued_files(self) -> frozenset[str]:
        # The compiler tools skip the default-excluded names on their own; the
        # files this walk keeps under one (a tracked `pkg/out/out.go`, a `!`
        # line) must reach them, or they are parsed without their facts.
        return rescued_files(self.repo_path, self.exclude_paths, self.unignore_paths)

    def _reset_semantic_facts(self) -> None:
        # A reused updater (watch mode) that previously ran a frontend must not
        # keep applying stale facts on a later run with it off. csharp_call_sites
        # is mutated in place because the type-inference engine holds a reference.
        dp = self.factory.definition_processor
        dp.csharp_base_kinds = {}
        dp.csharp_call_sites.clear()
        dp.csharp_arg_flows.clear()
        dp.csharp_bind_flows.clear()
        dp.csharp_out_writes.clear()
        dp.csharp_external_sites.clear()
        self._csharp_partial_decls = []
        self._csharp_query_calls = []
        self._csharp_members = None
        dp.csharp_override_targets.clear()

    def _apply_semantic_facts(self, facts: SemanticFacts) -> None:
        # Copy each fact family into the processor state the existing consumers
        # read, with per-miss fallback to the tree-sitter heuristics (issue #1178).
        dp = self.factory.definition_processor
        dp.csharp_base_kinds = facts.base_kinds
        dp.csharp_call_sites.update(facts.resolved_call_sites)
        dp.csharp_arg_flows.update(facts.arg_flows)
        dp.csharp_bind_flows.update(facts.bind_flows)
        dp.csharp_out_writes.update(facts.out_writes)
        dp.csharp_external_sites.update(facts.external_sites)
        self._csharp_partial_decls = facts.partial_groups
        self._csharp_query_calls = facts.query_calls
        # An analysis that reports no members says there are none, which takes
        # the generated methods of an earlier one out of the graph; a run
        # without any fact is a failed one and says nothing.
        self._csharp_members = facts.members or (
            None if facts.is_empty() else MemberFacts()
        )

    def _run_go_frontend(self) -> None:
        # Optional go/types semantic pre-pass (issue #1179). GOTYPES/AUTO: load
        # the module with go/packages and collect exact first-party call targets
        # (Pass 3) and external sites the tree-sitter name trie cannot derive.
        # Missing go, no go.mod, or a build failure all fall back to pure
        # tree-sitter (empty facts). Reset first so a reused updater (watch mode)
        # that previously ran the frontend does not keep applying stale facts on
        # a later run with it off; the maps are mutated in place because the
        # type-inference engine holds a reference.
        self._reset_go_semantic_facts()
        mode = settings.GO_FRONTEND
        facts = self._run_semantic_frontend(
            cs.SupportedLanguage.GO,
            off=mode == cs.GoFrontend.TREESITTER,
            auto=mode == cs.GoFrontend.AUTO,
            find_root=find_go_module,
            auto_fallback_log="Go frontend AUTO: go not found; using tree-sitter only",
            unavailable_log="Go frontend enabled but the go toolchain is unavailable; using tree-sitter",
            running_log="--- Go go/types frontend: {path} ---",
        )
        if facts is None:
            return
        self._apply_go_semantic_facts(facts)
        logger.info(
            ls.GO_FRONTEND_FACTS.format(
                calls=len(facts.resolved_call_sites),
                externals=len(facts.external_sites),
            )
        )

    def _invoke_call_sites_frontend(
        self,
        frontend: LanguageFrontend,
        files: list[Path] | None,
    ) -> SemanticFacts:
        if isinstance(frontend, PythonJediFrontend):
            exclude_paths = (
                self.exclude_paths
                if isinstance(self.exclude_paths, frozenset)
                else None
            )
            unignore_paths = (
                self.unignore_paths
                if isinstance(self.unignore_paths, frozenset)
                else None
            )
            return frontend.run(
                self.repo_path,
                files or (),
                exclude_paths=exclude_paths,
                unignore_paths=unignore_paths,
            )
        if files is not None:
            return frontend.run(self.repo_path, files)
        return frontend.run(self.repo_path, (), rescued_files=self._rescued_files())

    def _run_symbol_frontends(
        self, touched: Iterable[Path], files: Callable[[], _EligibleFiles]
    ) -> None:
        """Ask the compilers of the touched files' languages for their answers.

        Each run first drops the answers of an earlier one, so a frontend that
        was switched off since then leaves none behind: only a run that is on
        reads the project's `files`.
        """
        suffixes = {path.suffix for path in touched}
        for sources, run in (
            ((cs.EXT_LUA,), self._run_lua_frontend),
            (cs.SCALA_EXTENSIONS, self._run_scala_frontend),
            ((cs.EXT_DART,), self._run_dart_frontend),
            ((cs.EXT_RS,), self._run_rust_frontend),
            (cs.TS_COMPILER_SOURCES, self._run_ts_frontend),
        ):
            if not suffixes.isdisjoint(sources):
                run(files)

    def _run_lua_frontend(self, files: Callable[[], _EligibleFiles]) -> None:
        bindings = self.factory.import_processor.lua_lsp
        bindings.prepare(None)
        if settings.LUA_FRONTEND != cs.LuaFrontend.LUALS:
            return
        frontend = FRONTENDS.get(cs.SupportedLanguage.LUA)
        selected = [path for path, _ in files() if path.suffix == cs.EXT_LUA]
        if not frontend or not selected:
            return
        facts = frontend.run(self.repo_path, selected)
        if facts.checked_files:
            bindings.prepare(facts)
            logger.info(
                "LuaLS checked {files} annotated files, resolved {calls} calls and typed {types} expressions.",
                files=len(facts.checked_files),
                calls=len(facts.resolved_call_sites),
                types=len(facts.expression_types),
            )

    def _run_scala_frontend(self, files: Callable[[], _EligibleFiles]) -> None:
        bindings = self.factory.import_processor.scala_semanticdb
        bindings.prepare(None)
        if settings.SCALA_SEMANTICDB_ROOT is None:
            return
        frontend = FRONTENDS.get(cs.SupportedLanguage.SCALA)
        selected = [path for path, _ in files() if path.suffix in cs.SCALA_EXTENSIONS]
        if not frontend or not selected:
            return
        facts = frontend.run(self.repo_path, selected)
        if facts.checked_files:
            bindings.prepare(facts)
            logger.info(
                "SemanticDB checked {files} Scala files, resolved {calls} calls and found {synthetics} implicit calls",
                files=len(facts.checked_files),
                calls=len(facts.resolved_call_sites),
                synthetics=len(facts.query_calls),
            )

    def _run_dart_frontend(self, files: Callable[[], _EligibleFiles]) -> None:
        bindings = self.factory.import_processor.dart_analyzer
        bindings.prepare(None)
        if settings.DART_FRONTEND == cs.DartFrontend.TREESITTER:
            return
        frontend = FRONTENDS.get(cs.SupportedLanguage.DART)
        selected = [path for path, _ in files() if path.suffix == cs.EXT_DART]
        if not frontend or not selected:
            return
        facts = frontend.run(self.repo_path, selected)
        if facts.checked_files:
            bindings.prepare(facts)
            logger.info(
                "Dart analyzer checked {files} files and resolved {calls} calls",
                files=len(facts.checked_files),
                calls=len(facts.resolved_call_sites),
            )

    def _run_rust_frontend(self, files: Callable[[], _EligibleFiles]) -> None:
        bindings = self.factory.import_processor.rust_scip
        bindings.prepare(None)
        if settings.RUST_FRONTEND == cs.RustFrontend.TREESITTER:
            return
        frontend = FRONTENDS.get(cs.SupportedLanguage.RUST)
        selected = [path for path, _ in files() if path.suffix == cs.EXT_RS]
        if not selected or not frontend or not frontend.applies(self.repo_path):
            return
        facts = frontend.run(self.repo_path, selected)
        if facts.checked_files:
            bindings.prepare(facts)
            logger.info(
                "Rust SCIP checked {files} files, resolved {calls} calls and found {generated} generated items",
                files=len(facts.checked_files),
                calls=len(facts.resolved_call_sites),
                generated=len(facts.invisible_constructs),
            )

    def _run_ts_frontend(self, files: Callable[[], _EligibleFiles]) -> None:
        bindings = self.factory.import_processor.ts_bindings
        bindings.prepare(None)
        if settings.TS_FRONTEND == cs.TsFrontend.TREESITTER:
            return
        selected = [
            path for path, _ in files() if path.suffix in cs.TS_COMPILER_SOURCES
        ]
        frontend = FRONTENDS.get(cs.SupportedLanguage.TS)
        if not selected or not frontend or not frontend.applies(self.repo_path):
            return
        facts = frontend.run(self.repo_path, selected)
        if not facts.checked_files:
            return
        bindings.prepare(facts)
        logger.info(
            "TypeScript analysed {files} files, resolving {calls} calls and {imports} imports",
            files=len(facts.checked_files),
            calls=len(facts.resolved_call_sites),
            imports=len(facts.module_resolutions),
        )

    def _run_php_frontend(self) -> None:
        imports = self.factory.import_processor
        imports.php_names.clear()
        if settings.PHP_FRONTEND == cs.PhpFrontend.TREESITTER:
            return
        paths = {
            path: module
            for module, path in self.factory.definition_processor.module_qn_to_file_path.items()
            if path.suffix in cs.PHP_EXTENSIONS
        }
        if not paths:
            return
        frontend = FRONTENDS.get(cs.SupportedLanguage.PHP)
        if (
            not frontend
            or not frontend.applies(self.repo_path)
            or not frontend.available()
        ):
            logger.warning("PHP frontend unavailable, using tree-sitter")
            return
        facts = frontend.run(self.repo_path, sorted(paths))
        modules = {
            cached_relative_path(path, self.repo_path).as_posix(): module
            for path, module in paths.items()
        }
        for (key, line, col), names in facts.php_names.items():
            if module := modules.get(key):
                imports.php_names[module, line, col] = names
        logger.info(
            "PHP frontend resolved {sites} names across {files} files",
            sites=len(imports.php_names),
            files=len(facts.checked_files),
        )

    def _run_call_sites_frontend(
        self,
        language: cs.SupportedLanguage,
        *,
        off: bool,
        call_sites: dict[CallSiteKey, ResolvedCallSite],
        external_sites: set[CallSiteKey],
        unavailable_log: str,
        facts_label: str,
        check_applies: bool = False,
        files: list[Path] | None = None,
        start_log: str | None = None,
        fail_log: str | None = None,
    ) -> None:
        call_sites.clear()
        external_sites.clear()
        if off:
            return
        frontend = FRONTENDS.get(language)
        if frontend is None or (check_applies and not frontend.applies(self.repo_path)):
            return
        if not frontend.available():
            logger.warning(unavailable_log)
            return
        if files is not None and not files:
            return
        if start_log is not None:
            logger.info(start_log)
        try:
            facts = GraphUpdater._invoke_call_sites_frontend(self, frontend, files)
        except Exception as error:
            if fail_log is None:
                raise
            logger.warning(fail_log, error=error)
            return
        call_sites.update(facts.resolved_call_sites)
        external_sites.update(facts.external_sites)
        logger.info(
            f"{facts_label} facts: {len(facts.resolved_call_sites)} resolved call sites, {len(facts.external_sites)} external sites"
        )

    def _run_java_frontend(self) -> None:
        dp = self.factory.definition_processor
        GraphUpdater._run_call_sites_frontend(
            self,
            cs.SupportedLanguage.JAVA,
            off=settings.JAVA_FRONTEND == cs.JavaFrontend.HEURISTIC,
            call_sites=dp.java_call_sites,
            external_sites=dp.java_external_sites,
            unavailable_log="JAVA_FRONTEND is set to javac but no working JDK was found; using tree-sitter",
            facts_label="javac",
            check_applies=True,
        )

    def _run_python_frontend(self) -> None:
        dp = self.factory.definition_processor
        files = [
            fp for fp, lang in self._parsed_files if lang == cs.SupportedLanguage.PYTHON
        ]
        GraphUpdater._run_call_sites_frontend(
            self,
            cs.SupportedLanguage.PYTHON,
            off=self.python_frontend == cs.PythonFrontend.HEURISTIC,
            call_sites=dp.python_call_sites,
            external_sites=dp.python_external_sites,
            unavailable_log="PYTHON_FRONTEND=jedi but jedi is not installed (python-semantics extra); using heuristics",
            facts_label="Jedi",
            files=files,
            start_log="Jedi Python frontend: resolving semantic call facts",
            fail_log="Jedi Python frontend failed ({error}); using heuristics",
        )

    def _reset_go_semantic_facts(self) -> None:
        dp = self.factory.definition_processor
        dp.go_call_sites.clear()
        dp.go_external_sites.clear()
        dp.go_implements.clear()
        dp.go_analysed_roots.clear()
        dp.go_checked_files.clear()
        dp.go_compared_types.clear()
        dp.go_refuted.clear()
        self._go_types_degraded = ()
        self._go_types_ran = False

    def _apply_go_semantic_facts(self, facts: SemanticFacts) -> None:
        dp = self.factory.definition_processor
        self._go_types_ran = True
        dp.go_call_sites.update(facts.resolved_call_sites)
        dp.go_external_sites.update(facts.external_sites)
        dp.go_implements.extend(facts.implements_pairs)
        dp.go_analysed_roots.update(facts.analysed_roots)
        self._go_types_degraded = tuple(sorted(facts.degraded_roots))
        dp.go_checked_files.update(facts.checked_files)
        dp.go_compared_types.update(facts.compared_types)
        dp.go_refuted.extend(facts.refuted_pairs)

    def _link_go_interfaces(self) -> None:
        """Link the Go index the Rust engine folded at stage 6, and keep it
        for stage 7's calls. Nothing on a run that folded none."""
        held, self._go_engine_index = self._go_engine_index, None
        if held is not None:
            self._link_go_interfaces_on_the_engine(held)
            self._go_engine_calls = held

    def _link_go_interfaces_on_the_engine(
        self, held: engine_frame.GoIndexHandle
    ) -> None:
        """The type checker's join and the interface link, run by the Rust
        engine on the Go index it read for this run, their rows written and
        their tables taken in place of Python's (go_engine.py)."""
        dp = self.factory.definition_processor
        imports = self.factory.import_processor.import_mapping
        go_modules = [
            module_qn
            for module_qn, path in dp.module_qn_to_file_path.items()
            if get_language_for_extension(path.suffix) == cs.SupportedLanguage.GO
        ]
        link = go_engine.go_link(
            held,
            {qn: imports[qn] for qn in go_modules if qn in imports},
            go_engine.other_definitions(self._go_registries()),
            go_engine.GoFacts(
                implements=dp.go_implements,
                analysed_roots=dp.go_analysed_roots,
                checked_files=dp.go_checked_files,
                compared_types=dp.go_compared_types,
                refuted=dp.go_refuted,
            ),
        )
        go_engine.hand_back_link(
            link,
            go_engine.GoLinkRegistries(
                replace_implementers=dp.replace_go_implementers,
                proven=dp.go_proven_pairs,
                guessed=dp.go_guessed_pairs,
                parents=dp.class_inheritance,
                pair_builds=dp.go_pair_builds,
            ),
            self._sink,
        )

    def _join_csharp_members(self) -> None:
        if self._csharp_members is None:
            return
        result = join_members(self._csharp_members, self.factory.definition_processor)
        self._remove_stale_roslyn_methods(
            {
                fact.properties[cs.KEY_QUALIFIED_NAME]
                for fact in result.facts
                if isinstance(fact, NodeFact)
            }
        )
        result.publish(self._sink, self.function_registry)
        self._csharp_members = None

    def _remove_stale_roslyn_methods(self, reported: Container[object]) -> None:
        # Without this an analyzer taken out of the project left its methods on
        # every owner whose own file the sync did not re-parse.
        rows = self._fetch_rehydrate_rows(
            cs.CYPHER_ROSLYN_GENERATED_METHODS,
            {cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT},
            cs.KEY_QUALIFIED_NAME,
        )
        stale = [
            qn
            for row in rows or ()
            if isinstance(qn := row.get(cs.KEY_QUALIFIED_NAME), str)
            and qn not in reported
        ]
        if not stale or not isinstance(self.ingestor, QueryProtocol):
            return
        self.ingestor.execute_write(cs.CYPHER_DELETE_METHODS, {cs.KEY_QNS: stale})
        for qn in stale:
            if qn in self.function_registry:
                del self.function_registry[qn]
        logger.info(f"Removed {len(stale)} C# method(s) no generator writes any more")

    def _join_csharp_partials(self) -> None:
        # Replace the directory-keyed syntactic partial grouping with the
        # Roslyn symbol-identity groups wherever Roslyn saw the type: parts
        # in DIFFERENT directories of one project merge (the syntactic rule
        # deliberately under-merges there), and unrelated same-name types a
        # syntactic merge would conflate split apart (each arrives as its
        # own group). Group lists stay SHARED objects because the resolver
        # compares them by identity.
        if not self._csharp_partial_decls:
            return
        dp = self.factory.definition_processor
        groups: list[list[str]] = []
        covered: set[str] = set()
        for decls in self._csharp_partial_decls:
            qns = sorted({qn for d in decls if (qn := dp.csharp_type_locations.get(d))})
            covered.update(qns)
            if len(qns) > 1:
                groups.append(qns)
        for qn in covered:
            old = dp.csharp_partial_groups.pop(qn, None)
            if old is not None and qn in old:
                # Also shrink the shared syntactic list so members NOT
                # covered by Roslyn stop spanning to this part.
                old.remove(qn)
        for group in groups:
            for qn in group:
                dp.csharp_partial_groups[qn] = group
        if groups:
            logger.info(
                f"C# Roslyn frontend merged {len(groups)} partial-type group(s)"
            )

    def _emit_csharp_query_calls(self) -> None:
        if self._csharp_query_calls:
            if emitted := self._emit_query_calls(self._csharp_query_calls):
                logger.info(
                    f"C# Roslyn frontend emitted {emitted} LINQ query CALLS edge(s)"
                )

    def _emit_scala_query_calls(self) -> None:
        facts = self.factory.import_processor.scala_semanticdb.facts
        if facts and facts.query_calls:
            self._emit_query_calls(facts.query_calls)

    def _emit_query_calls(self, calls: Sequence[QueryCall]) -> int:
        # Implicit calls have no invocation node. Join both ends to the
        # registered declarations and respect the capture filter at _sink.
        dp = self.factory.definition_processor
        rel_to_module = {
            cached_relative_path(path, self.repo_path).as_posix(): qn
            for qn, path in dp.module_qn_to_file_path.items()
        }

        def located(rel_file: str, line: int, col: int) -> FunctionLocation | None:
            module_qn = rel_to_module.get(rel_file) or self._recorded_module_qn(
                rel_file
            )
            return dp.function_locations.get((module_qn, line, col))

        emitted = 0
        for fact in calls:
            caller = located(fact.caller_file, fact.caller_line, fact.caller_col)
            target = located(fact.target_file, fact.target_line, fact.target_col)
            if caller is None or target is None:
                continue
            source = (caller.label, cs.KEY_QUALIFIED_NAME, caller.qualified_name)
            destination = (target.label, cs.KEY_QUALIFIED_NAME, target.qualified_name)
            if fact.site:
                properties: PropertyDict = {
                    cs.KEY_LINE: fact.site[0],
                    cs.KEY_COL: fact.site[1],
                    cs.KEY_END_LINE: fact.site[2],
                    cs.KEY_END_COL: fact.site[3],
                    cs.KEY_RESOLUTION: fact.resolution,
                }
                if fact.resolution == cs.EdgeResolution.HEURISTIC:
                    properties[cs.KEY_HEURISTIC_KIND] = cs.HeuristicKind.IMPLICIT
                self._sink.ensure_relationship_batch(
                    source,
                    cs.RelationshipType.CALLS,
                    destination,
                    properties,
                )
            else:
                self._sink.ensure_relationship_batch(
                    source, cs.RelationshipType.CALLS, destination
                )
            emitted += 1
        return emitted

    def _tightest_containing_span(
        self, rel_path: str, line: int
    ) -> CppDefinitionSpan | None:
        spans = self.factory.definition_processor.cpp_definition_spans
        candidates = spans.get(rel_path)
        if candidates is None and rel_path not in self._reparsed_file_keys:
            # An unchanged file on an incremental run has no fresh spans;
            # its definitions (and their lines) are unchanged too, so the
            # graph-rehydrated spans are exact.
            candidates = self._rehydrated_cpp_spans.get(rel_path)
        containing = [s for s in candidates or () if s.start_line <= line <= s.end_line]
        if not containing:
            return None
        return min(containing, key=lambda s: s.end_line - s.start_line)

    def _resolve_hybrid_macro_calls(self) -> None:
        # Attribute each hybrid macro use to the tightest enclosing
        # TREE-SITTER definition span (recorded during Pass 2), falling back
        # to the use site's Module: the mirror of the libclang frontend's own
        # span resolution, but against the qn scheme the rest of the graph
        # actually uses.
        if not self._pending_cpp_macro_calls:
            return
        spans = self.factory.definition_processor.cpp_definition_spans
        emitted = 0
        for call in self._pending_cpp_macro_calls:
            # The frontend parses every TU each run, but an incremental run
            # records spans only for re-parsed files. An unchanged file has no
            # spans here AND already carries its caller->macro edges, so
            # resolving it would re-attribute in-function uses to the Module.
            if call.rel_path not in self._reparsed_file_keys:
                continue
            # By column too: the edge is located at the use, so a use in the
            # second of two definitions sharing a line must not join the first.
            containing = [
                s
                for s in spans.get(call.rel_path, ())
                if s.contains(call.line, call.col)
                and s.qualified_name != call.callee_qn
            ]
            if containing:
                tightest = min(containing, key=lambda s: s.end_line - s.start_line)
                caller_label, caller_qn = tightest.label, tightest.qualified_name
            else:
                caller_label = cs.NodeLabel.MODULE.value
                caller_qn = call.fallback_module_qn
            # The use's site joins the CALLS MERGE key: tree-sitter parses a
            # function-like use as a call at the same site and emits its own
            # edge, so the two collapse into one located edge rather than a
            # located and a site-less one (issue #2944). An object-like use is
            # an identifier to tree-sitter, so this edge is its only one.
            self._sink.ensure_relationship_batch(
                (caller_label, cs.KEY_QUALIFIED_NAME, caller_qn),
                cs.RelationshipType.CALLS,
                (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, call.callee_qn),
                {
                    cs.KEY_LINE: call.line,
                    cs.KEY_COL: call.col,
                    cs.KEY_END_LINE: call.end_line,
                    cs.KEY_END_COL: call.end_col,
                    cs.KEY_RESOLUTION: cs.EdgeResolution.EXACT,
                },
            )
            emitted += 1
        logger.info(f"Resolved {emitted} hybrid macro CALLS edge(s)")

    def _resolve_hybrid_expansion_calls(self) -> None:
        # A call whose text lives inside a macro body exists only after
        # expansion, so tree-sitter never emits it. Join BOTH ends to
        # tree-sitter definition spans: the caller by expansion site (Module
        # fallback, like macro uses), the callee by its referenced
        # definition's location (dropped when no span contains it, since an
        # unindexed or template-only definition has no tree-sitter node to
        # target).
        if not self._pending_cpp_expansion_calls:
            return
        emitted = 0
        for call in self._pending_cpp_expansion_calls:
            if call.caller_rel_path not in self._reparsed_file_keys:
                continue
            callee = self._tightest_containing_span(
                call.callee_rel_path, call.callee_line
            )
            if callee is None:
                continue
            caller = self._tightest_containing_span(
                call.caller_rel_path, call.caller_line
            )
            if caller is not None:
                caller_label: str = caller.label
                caller_qn = caller.qualified_name
            else:
                caller_label = cs.NodeLabel.MODULE.value
                caller_qn = call.fallback_module_qn
            self._sink.ensure_relationship_batch(
                (caller_label, cs.KEY_QUALIFIED_NAME, caller_qn),
                cs.RelationshipType.CALLS,
                (callee.label, cs.KEY_QUALIFIED_NAME, callee.qualified_name),
            )
            emitted += 1
        logger.info(f"Resolved {emitted} hybrid expansion CALLS edge(s)")

    def _repo_has_c_or_cpp_files(self) -> bool:
        # Early-exit scan: the frontend (and its warnings) only make sense
        # when there is C/C++ to index. The indexer's own walk, not the raw
        # tree: a `.c` under an excluded `vendor/` or a default-ignored
        # `node_modules/` is never parsed, so there is no fidelity to lose
        # and nothing to warn about (issue #2883).
        extensions = set(cs.CPP_EXTENSIONS) | set(cs.C_EXTENSIONS)
        # splitext, not Path(): no object allocation per repo file.
        return any(
            os.path.splitext(fname)[1].lower() in extensions
            for _dirpath, fname, _rel in walk_eligible_files(
                self.repo_path, self.exclude_paths, self.unignore_paths
            )
        )

    def _is_dependency_file(self, file_name: str, filepath: Path) -> bool:
        return (
            file_name.lower() in cs.DEPENDENCY_FILES
            or filepath.suffix.lower() == cs.CSPROJ_SUFFIX
            or is_requirements_manifest(filepath)
        )

    def _resync_dependencies(
        self,
        touched_keys: Iterable[str],
        reparsed_keys: Collection[str],
        manifests: Iterable[tuple[Path, str]] | None = None,
    ) -> None:
        """Rebuild the project's DEPENDS_ON_EXTERNAL edges when a manifest moved.

        Re-parsing a manifest only MERGEs the dependencies it still names, so
        a dependency removed from it, or a whole manifest deleted, kept its
        edge through every later sync while a fresh index dropped it (issue
        #2396). An edge does not record which manifest declared it (two
        manifests can name one package), so the project's edges go and every
        manifest is parsed again; manifests are few and cheap to parse. The
        ones in `reparsed_keys` are skipped because the caller's re-parse
        re-adds them. `manifests` is the caller's own walk when it has one;
        a caller holding a partial file list walks the tree here instead.

        Runs before anything this sync buffers, so the orphan sweep cannot
        race a re-add: a package still declared is MERGEd back afterwards.
        """
        if not isinstance(self.ingestor, QueryProtocol):
            return
        touched = tuple(touched_keys)
        if not any(
            self._is_dependency_file(PurePosixPath(key).name, Path(key))
            for key in touched
        ):
            # Source and prose no requirements file includes, so an edit of
            # one costs no walk.
            other = [
                key
                for key in touched
                if get_language_spec(suffix := PurePosixPath(key).suffix) is None
                and not self.document_tier.handles(suffix)
            ]
            if not other:
                return
            manifests = list(manifests or self._eligible_manifests())
            if not self._includes_requirements(other, manifests):
                return
        logger.info(
            "A dependency manifest changed; rebuilding the external dependencies of '{project}' from every manifest",
            project=self.project_name,
        )
        self.ingestor.execute_write(
            cs.CYPHER_DELETE_PROJECT_DEPENDENCIES,
            {cs.KEY_PROJECT_NAME: self.project_name},
        )
        self.ingestor.execute_write(cs.CYPHER_DELETE_ORPHAN_EXTERNAL_PACKAGES)
        if manifests is None:
            manifests = self._eligible_manifests()
        for path, key in manifests:
            if key not in reparsed_keys and self._is_dependency_file(path.name, path):
                self.factory.definition_processor.process_dependencies(path)

    def _eligible_manifests(self) -> Iterator[tuple[Path, str]]:
        """Every dependency manifest of the tree, for a caller without a walk."""
        for dirpath, fname, rel_path in walk_eligible_files(
            self.repo_path, self.exclude_paths, self.unignore_paths
        ):
            path = Path(f"{dirpath}/{fname}")
            if self._is_dependency_file(fname, path):
                yield path, rel_path

    def _includes_requirements(
        self, keys: Iterable[str], manifests: Iterable[tuple[Path, str]]
    ) -> bool:
        """Whether a requirements file pulls in one of `keys` through `-r`: a
        pin file of any name (`pins.in`) declares dependencies then."""
        included: set[Path] = set()
        for path, _key in manifests:
            if is_requirements_manifest(path):
                included |= requirements_includes(path, self.repo_path)
        return bool(included) and any(
            (self.repo_path / key).resolve() in included for key in keys
        )

    def _place_generated_definitions(self) -> None:
        """What SystemVerilog macros declare, and the definitions the compiler
        frontends' answers name by file and position."""
        from .parsers.systemverilog.macros import materialize

        imports = self.factory.import_processor
        materialize(
            imports.systemverilog,
            self.repo_path,
            self._sink,
            self.function_registry,
            self.simple_name_lookup,
        )
        for bindings in (
            imports.lua_lsp,
            imports.scala_semanticdb,
            imports.dart_analyzer,
            imports.ts_bindings,
        ):
            bindings.join(
                self.factory.definition_processor.function_locations,
                self._recorded_module_qn,
            )

    def _resolve_deferred_definitions(
        self, rehydrate: bool, carried: Sequence[ResultRow] = ()
    ) -> dict[str, str]:
        """Every deferred definition-level resolution that must follow Pass 2.

        Shared by run() and reingest() (issue #1524): a scoped re-ingest
        deletes a file's Module subtree like an incremental run does, so the
        C/C++ macro, containment, forward-declaration, inheritance and
        module-implementation relationships it held have to be rebuilt by
        the same stages, or they vanish until a full update. `carried` are
        the inbound edges captured before that delete, not yet restored.
        Returns the module qn -> path map the IMPORTS flush verifies against.
        """
        # First: every module of the run is named now, and everything below
        # (inheritance, Pass 3) resolves through the import map.
        self._place_generated_definitions()
        self._run_php_frontend()
        self.factory.import_processor.point_imports_at_own_language_siblings(
            self.factory.definition_processor.module_qn_to_file_path
        )
        # Every File node of the pass is buffered by now, so a Markdown link
        # to a file parsed after its document finds its target (issue #2400).
        self.document_tier.emit_pending_links()
        # HYBRID must run after Pass 2: an incremental run deletes each
        # changed file's Module subtree before re-parsing it, so macro
        # nodes and include IMPORTS emitted earlier would be deleted with
        # it and vanish until a forced rebuild.
        if settings.CPP_FRONTEND == cs.CppFrontend.HYBRID:
            self._run_cpp_frontend()
        self._run_emitting_frontends(FrontendPhase.AFTER_DEFINITIONS)

        # What the passes below read of Go's receiver methods stands here in
        # each list, as they are placed once every file is parsed; the engine
        # reads it at the hand-back.
        if self._go_engine_files is not None:
            self._go_facts.mark_receivers(self._go_pending())

        if rehydrate:
            self._rehydrate_registry_from_graph()

        # After rehydration, which reads the impl methods back, and before
        # the walk below, which then follows what the restored maps reach.
        self._restore_unparsed_rust_impl_self_paths()
        # After rehydration, which tells a re-export from a definition, and
        # before every stage below that resolves through the import maps.
        self._restore_reached_import_state(carried)
        # After every registration Go's files make at their places in pass 2
        # and before any stage that reads them, the interface link first.
        self._hand_back_go_index()
        # The same for JS/TS on the engine, with its definition rows,
        # before any stage writes an edge into a JS/TS definition or follows
        # a re-export.
        self._hand_back_js_ts_index()
        self._write_js_ts_definition_rows()
        # The same for Python on the engine.
        self._hand_back_python_index()
        self._write_python_definition_rows()
        # Before any stage that writes an edge into a Go definition, the
        # link's first.
        self._write_go_definition_rows()

        # After rehydration: an incremental run re-parses the `.cpp` holding
        # an out-of-class method while its class stays in an unchanged
        # header, and the class is only known once the registry is read back
        # from the graph. Resolving earlier bound such a method to a
        # module-anchored fallback qn beside its class-anchored node, in a
        # parse-order-dependent way (issue #1552).
        corrected = self.factory.definition_processor.resolve_deferred_cpp_methods()
        if corrected:
            logger.info("Resolved {} deferred C++ out-of-class methods", corrected)

        contained = self.factory.definition_processor.resolve_deferred_cpp_containment()
        if contained:
            logger.info("Resolved {} deferred C++ nested containments", contained)

        # After resolve_deferred_cpp_methods: an out-of-class method's span
        # is recorded only once its class binding resolves, and a macro use
        # inside such a method must attribute to it, not the Module.
        self._resolve_hybrid_macro_calls()

        # After rehydration: an expansion call's callee join needs spans
        # for unchanged files too.
        self._resolve_hybrid_expansion_calls()

        # After rehydration so the "does a real definition exist?" check sees
        # definitions in files an incremental run did not re-parse; otherwise a
        # forward declaration whose definition lives in an unchanged file is
        # kept as a phantom and re-fragments the class.
        kept_forwards = (
            self.factory.definition_processor.resolve_deferred_forward_declarations()
        )
        if kept_forwards:
            logger.info(
                "Registered {} forward-declared C/C++ types with no definition",
                kept_forwards,
            )

        # After rehydration (an incremental run's class may live in an
        # unchanged header) and after forward declarations (a kept
        # forward-declared TYPE also proves the name is a class, not a
        # macro).
        orphan_ctors = (
            self.factory.definition_processor.resolve_deferred_cpp_artifacts()
        )
        if orphan_ctors:
            logger.info("Registered {} recovery-orphaned C++ ctors", orphan_ctors)

        # After artifact resolution so a recovery-registered definition also
        # counts; a prototype duplicating any bodied definition is dropped.
        kept_prototypes = (
            self.factory.definition_processor.resolve_deferred_cpp_prototypes()
        )
        if kept_prototypes:
            logger.info(
                "Registered {} C/C++ function prototypes with no definition",
                kept_prototypes,
            )

        # Bind only after rehydration and deferred out-of-class definitions.
        self.factory.call_processor.cpp_calls = bind_cpp_calls(
            self._pending_cpp_calls,
            self.factory.definition_processor.cpp_definition_spans,
            self._rehydrated_cpp_spans,
            self._reparsed_file_keys,
        )
        self._pending_cpp_calls = []

        # After forward declarations so a base whose only representation is
        # a kept forward declaration still resolves to a real node.
        inherits = self.factory.definition_processor.resolve_deferred_cpp_inherits()
        if inherits:
            logger.info("Resolved {} deferred C++ inheritance bases", inherits)

        # IMPORTS edges and the Rust sub-scope arbitration verify against
        # every module qn this run produced (files, inline modules,
        # rehydrated unchanged files); an internal target that resolves
        # nowhere emits no edge.
        known_module_paths = self.known_module_paths()

        # Inline-mod import maps commit BEFORE the deferred inheritance
        # pass below: it re-resolves module-anchored trait guesses through
        # them.
        self.factory.import_processor.finalise_rust_mod_scope_uses(known_module_paths)
        # Same for Scala: a package import resolves only once every module
        # declaring a package is known, rehydrated ones included (#2450).
        self.factory.import_processor.resolve_scala_project_imports(known_module_paths)

        # Same reasoning for every other language: parents resolve against
        # the full registry (including rehydrated definitions), and an
        # unresolvable parent emits no edge instead of a phantom.
        generic_inherits = self.factory.definition_processor.resolve_deferred_inherits()
        if generic_inherits:
            logger.info(
                "Resolved {} deferred inheritance/implements parents",
                generic_inherits,
            )

        self.factory.definition_processor.resolve_python_properties()

        # Every Go type and method is registered by now, rehydrated ones
        # included, so method sets are complete (issue #2483).
        self._link_go_interfaces()

        # Wait for written C# bases to resolve first: their IMPLEMENTS
        # edges already carry source sites, and must not be duplicated.
        self._join_csharp_members()
        scip = self.factory.import_processor.rust_scip
        if scip.facts:
            scip.join(self.factory.definition_processor).publish(
                self._sink, self.function_registry
            )

        module_impls = (
            self.factory.definition_processor.resolve_deferred_cpp_module_impls()
        )
        if module_impls:
            logger.info("Resolved {} C++20 module implementation links", module_impls)

        with self._go_rows.replacing(self._go_rows_written):
            # Last containment step: every node-registering pass above
            # (deferred C++ methods, Go receivers, kept forward declarations)
            # must finish before parent qns are verified against the registry.
            linked = self.factory.definition_processor.resolve_deferred_parent_links()
        self._go_rows_written = frozenset()
        if linked:
            logger.info("Resolved {} deferred containment parents", linked)
        self._ungroup_rehydrated_non_partials()
        return known_module_paths

    def _recover_requeued_type_facts(self, fact: PendingTypeFact) -> TypeFacts | None:
        """Recover AST annotation spans for a requeued unchanged definition."""
        if fact.path is None or fact.start_line is None:
            return None
        module_paths = self.factory.definition_processor.module_qn_to_file_path
        file_path = module_paths.get(fact.module_qn) or (self.repo_path / fact.path)
        if self._imports_language(file_path) is None:
            return None
        entry = self.ast_cache.load(file_path)
        if entry is None:
            return None
        root_node, language = entry
        return recover_type_facts_at_line(root_node, language, fact)

    def _emit_deferred_type_edges(self) -> None:
        # Return/parameter annotations resolve against the complete registry
        # (issue #1527), after inbound restoration so restored located edges
        # suppress duplicate site-less emissions while un-restored facts still
        # rebuild their edges (issues #1892, #2651).
        self._keep_restored_type_targets()
        self.factory.type_inference.reset_java_memos()
        typed = self.factory.definition_processor.emit_type_edges(
            self._restore_requeued_imports,
            self._recover_requeued_type_facts,
            resolve_java_type=self.factory.type_inference.resolve_java_annotation_type,
        )
        if typed:
            logger.info(
                "Emitted {count} RETURNS/ACCEPTS edges from type annotations",
                count=typed,
            )

    def _engine_claims(
        self,
        files: list[tuple[Path, str]],
        left: Collection[str] = frozenset(),
        asked: Collection[Path] = frozenset(),
    ) -> list[engine_frame.ModuleClaim]:
        """The module claims of a run's walk `files`, as the Rust engine
        names the run's modules: each file of the tree-sitter tier with its
        language, by its place in the walk, but those of `left`.

        A notebook claims a module only when pass 2 parsed it as Python, as
        `_compare_module_plan` builds its claims: one of another language
        registers none (#3944 review). One a sync or a re-ingest leaves alone
        keeps the claim its last parse made: the run seeds its module from
        the graph (`_seed_module_qns_from_graph`), which holds one only for a
        notebook read as Python (PR #3959 review). Those of `asked` claim one
        for the engine to say whether they hold Python (`_read_python_ahead`).
        """
        notebooks = {
            path for path, _language in self._parsed_files if is_notebook_path(path)
        }
        kept = {
            cached_relative_path(path, self.repo_path).as_posix()
            for path in self.factory.definition_processor.module_qn_to_file_path.values()
            if is_notebook_path(path)
        } - self._reparsed_file_keys
        claims: list[engine_frame.ModuleClaim] = []
        for index, (filepath, key) in enumerate(files):
            if key in left:
                continue
            match self._route(filepath):
                case FileRoute(tier=cs.FileTier.TREE_SITTER, language=language) if (
                    language is not None
                ):
                    claims.append(engine_frame.ModuleClaim(index, key, language))
                case FileRoute(tier=cs.FileTier.NOTEBOOK) if (
                    filepath in notebooks or key in kept or filepath in asked
                ):
                    claims.append(
                        engine_frame.ModuleClaim(
                            index, key, cs.SupportedLanguage.PYTHON
                        )
                    )
        return claims

    def _python_engine_ready(self) -> bool:
        """Whether this run reads its Python files on the Rust engine
        (python_engine.py): under a preview that puts Python on Rust, with an
        extension that reads them ahead of pass 2 and folds them. Without one
        the run warns and pass 2 parses them. Asked before the first write."""
        if cs.SupportedLanguage.PYTHON not in self.rust_languages:
            return False
        if python_engine.fold_available():
            return True
        logger.warning(ls.PYTHON_ENGINE_FOLD_MISSING)
        return False

    def _python_folds(self) -> bool:
        """Whether this run fills its Python tables from the engine's fold, due
        at stage 6 or made."""
        return (
            self._python_engine_walk is not None or self.python_engine_index is not None
        )

    def _python_project(self) -> python_engine.PythonProject:
        return python_engine.PythonProject(
            self.project_name, self.factory.import_processor.python_layout
        )

    def _read_python_ahead(
        self,
        walked: list[tuple[Path, str]] | None,
        sources: Mapping[str, bytes],
    ) -> None:
        """Read the run's Python files on the engine before pass 2, notebooks
        too, as `_read_js_ts_ahead` reads JS/TS's: one the run re-parses from
        the bytes it holds of it (`sources`, by path from the root), every
        other from the disk. Nothing where `walked` is None: pass 2 parses
        Python, or a re-ingest or a single file's run touches none."""
        self._python_read = None
        self._python_slots = None
        self._python_unread = set()
        if walked is None:
            return
        self._python_read, self._python_slots = self._read_python_on_the_engine(
            walked, sources
        )

    def _read_python_on_the_engine(
        self, walked: list[tuple[Path, str]], sources: Mapping[str, bytes]
    ) -> tuple[engine_frame.PythonReadHandle, dict[str, PythonSlotFile]]:
        """`python_engine.python_read_ahead` of the files `walked`."""
        return python_engine.python_read_ahead(
            self.repo_path,
            self._python_project(),
            # A notebook the run re-parses claims a module if the engine finds
            # Python in it, which pass 2 has not said yet.
            self._engine_claims(
                walked,
                asked={
                    path
                    for path, key in walked
                    if key in sources and is_notebook_path(path)
                },
            ),
            self.exclude_paths,
            self.unignore_paths,
            sources,
            settings.CAPTURE_FUNCTION_LOCAL_DEFINITIONS,
            self._engine_member_groups(),
        )

    def _register_python_slot(
        self, filepath: Path, key: str, file_bytes: bytes | None
    ) -> bool:
        """Register a Python file at its place in pass 2 from what the engine
        read of it ahead (`_read_python_ahead`), as `_register_js_ts_slot` does
        a JS/TS one: its module, and its definitions as pass 2 registers them
        (`python_hand_back.register_slot`). False for one the engine holds no
        read of. The file is due for its rows before anything of it is
        registered, and its bytes are held for the passes that parse it."""
        file = None if self._python_slots is None else self._python_slots.pop(key, None)
        if file is None:
            return False
        self._python_rows_files.append(filepath)
        if file_bytes is not None:
            self._python_sources[filepath] = file_bytes
        for name in file.cut_names:
            warn_of_truncated_name(name, filepath)
        self._place_python_slot(self.factory, self.function_registry, filepath, file)
        return True

    @staticmethod
    def _place_python_slot(
        factory: ProcessorFactory,
        registry: FunctionRegistryTrie,
        filepath: Path,
        file: PythonSlotFile,
    ) -> None:
        """Register what the engine read of a Python file, as
        `_place_js_ts_slot` does of a JS/TS one."""
        dp = factory.definition_processor
        module_qn = dp.file_module_qn(filepath)
        dp.module_qn_to_file_path[module_qn] = filepath
        factory.import_processor.start_module(module_qn)
        with registry.in_language(cs.SupportedLanguage.PYTHON):
            python_hand_back.register_slot(
                module_qn,
                file,
                python_hand_back.PythonSlotTables(
                    registry=registry,
                    simple_names=factory.simple_name_lookup,
                    locations=dp.function_locations,
                    class_owners=dp.class_owner_module,
                ),
            )

    def _python_claims(
        self, files: list[tuple[Path, str]], reparsed: Collection[Path]
    ) -> list[engine_frame.ModuleClaim]:
        """The claims stage 6 folds the run's Python files by. A file the run
        left alone claims none where the run holds no module of it, which the
        graph then does not either (`_prune_stale_seeded_module_qns`): an edge
        into it would lead to a node that is not there, as pass 2 knows. A
        single file's run has seeded none, and its walk holds no other
        (`_engine_walk`)."""
        if self._single_file is not None:
            return self._engine_claims(files)
        held = {
            *self.factory.definition_processor.module_qn_to_file_path.values(),
            *reparsed,
            *(self.repo_path / key for key in self._python_unread),
        }
        return [
            claim
            for claim in self._engine_claims(files)
            if claim.language != cs.SupportedLanguage.PYTHON
            or self.repo_path / claim.rel_path in held
        ]

    def _hand_back_python_index(self) -> None:
        """Where Python runs on Rust, fold every Python file of the run's walk,
        notebooks too, as the engine read it ahead of pass 2
        (`_read_python_ahead`): its module named by the walk's claims and its
        definitions registered around the names the run's registry holds of
        other languages. Then fill the run's tables from the fold, in place of
        what each file's place in pass 2 registered (python_hand_back.py). The
        rows of the re-parsed files are written next
        (`_write_python_definition_rows`). On any other run, nothing."""
        files = self._python_engine_walk
        if files is None:
            return
        dp = self.factory.definition_processor
        modules = dp.module_qn_to_file_path
        reparsed = set(self._python_rows_files)
        claims = self._python_claims(files, reparsed)
        # By the language each was read as: a script has no suffix to tell.
        read = {
            self.repo_path / claim.rel_path
            for claim in claims
            if claim.language == cs.SupportedLanguage.PYTHON
        }
        python_hand_back.forget_modules_of_no_file(modules, read)
        held = python_engine.held_names(read, self.function_registry, modules)
        parts = python_engine.python_index(
            self.repo_path,
            self._python_project(),
            claims,
            self.exclude_paths,
            self.unignore_paths,
            held,
            (
                (folder.as_posix(), qn)
                for folder, qn in self.factory.structure_processor.structural_elements.items()
            ),
            settings.CAPTURE_FUNCTION_LOCAL_DEFINITIONS,
            self._engine_member_groups(),
            read=self._python_read,
        )
        self.python_engine_index = parts
        reparsed_keys = {
            cached_relative_path(path, self.repo_path).as_posix() for path in reparsed
        }
        python_hand_back.hand_back(
            parts,
            reparsed_keys,
            python_hand_back.PythonTables(
                repo_path=self.repo_path,
                registry=self.function_registry,
                definitions=dp,
                imports=self.factory.import_processor,
                held=[
                    HeldName(qn, natural, line, column, origin)
                    for qn, natural, line, column, origin, _label, _is_type in held
                ],
            ),
        )
        # Filled: a run stopped before here folds again on its way out.
        self._python_engine_walk = None
        self._python_read = None
        self._note_reads_apart(
            _EngineReads(
                family=cs.PYTHON_FAMILY_NAME,
                unread=self._python_unread,
                unreadable=parts.unreadable,
                digests={file.path: file.digest for file in parts.files},
            ),
            reparsed_keys,
        )

    def _write_python_definition_rows(self) -> None:
        """Write the Rust engine's rows for the Python files the run re-parsed,
        as `_write_js_ts_definition_rows` writes JS/TS's, and keep what it read
        of them for the passes after stage 6."""
        parts = self.python_engine_index
        if parts is None or not self._python_rows_files:
            return
        dp = self.factory.definition_processor
        props: dict[str, GoFileProps] = {}
        for path in self._python_rows_files:
            key = cached_relative_path(path, self.repo_path).as_posix()
            props[key] = GoFileProps(
                definition={
                    cs.KEY_PATH: key,
                    cs.KEY_ABSOLUTE_PATH: cached_resolve_posix(path),
                },
                module=dp.module_file_props(path, cs.SupportedLanguage.PYTHON),
            )
        rows = python_engine.definition_rows(
            file for file in parts.files if file.path in props
        )
        js_ts_engine.write_definition_rows(rows, props, self._sink)
        self._python_rows_files = []
        dp.pending_constant_types.extend(js_ts_engine.constant_types(rows))
        self._python_facts = {
            file.path: go_engine.GoDefinitionFacts(
                file.path, file.pending, go_engine.GoPendingFacts([], [], [], [])
            )
            for file in rows
            if file.pending is not None
        }

    def _write_python_rows_on_the_way_out(self) -> None:
        """Write Python's rows for a run stopped before stage 6 wrote them, as
        `_write_js_ts_rows_on_the_way_out` writes JS/TS's."""
        if not self._python_rows_files:
            return
        try:
            self._hand_back_python_index()
        finally:
            self._write_python_definition_rows()

    def _forget_python_rows(self) -> None:
        """Start a run or a re-ingest with nothing of Python's read, rows or
        facts held."""
        self._python_read = None
        self._python_slots = None
        self._python_unread = set()
        self._python_rows_files = []
        self._python_facts = {}
        self._python_sources = {}

    def _hand_back_go_index(self) -> None:
        """Take the Rust engine's Go index in place of what each Go file's
        place in pass 2 registered (go_engine.py), on a run that read Go
        files for it; on a single-file run that read none, nothing."""
        files = self._go_engine_files
        if files is None:
            return
        # A package the run leaves alone is folded nowhere: what the graph
        # holds of it is not what the engine read ahead.
        left = self._go_left_alone
        claims = self._engine_claims(files, left)
        imports = self.factory.import_processor
        into = self._go_registries()
        # As the read was read: a file it could not read registered nothing,
        # and has no rows to write.
        rows_paths = self._go_read_rows
        parts, self._go_engine_index = go_engine.go_index(
            self.repo_path,
            self.project_name,
            {key: filepath for filepath, key in files},
            claims,
            imports.go_module_paths,
            self.exclude_paths,
            self.unignore_paths,
            go_engine.held_names(into),
            definition_props=bool(rows_paths),
            rows_paths=rows_paths,
            parameters=self._go_members(cs.RelationshipType.HAS_PARAMETER),
            fields=self._go_members(cs.RelationshipType.HAS_FIELD),
            # Held until the fold returns: a fold that stops before then is
            # made again from the same read on the way out.
            read=self._go_read,
        )
        # Folded: a run stopped from here writes the rows from this index,
        # and still finishes handing `parts` back before inbound edges restore.
        self._go_engine_parts = parts
        self._go_engine_files = None
        self._go_read = None
        self._finish_go_hand_back(parts, into)
        # Walked by pass 2, out of reach when the engine read it: its
        # definitions are not in the index, so its calls and every call into
        # it from a file the run re-parsed are missing. All of them are read
        # again by the next run (PR #3959 review), and so are the unchanged
        # files whose edges into it cannot be restored
        # (`_restore_inbound_edges`). So does a package the run left alone,
        # which no index of the run holds.
        unreadable = {*parts.unreadable, *left}
        self._go_index_unreadable = frozenset(unreadable)
        if unreadable:
            self._mark_unreadable_for_retry(
                sorted({*unreadable, *self._reparsed_file_keys})
            )
        self._note_go_reads_apart(self._go_unchanged_read_apart(claims))

    def _finish_go_hand_back(
        self, parts: GoIndexParts, into: go_engine.GoRegistries
    ) -> None:
        """Hand folded Go `parts` back into `into`, with what else is recorded
        of its definitions, clearing `_go_engine_parts` only once done."""
        go_modules = go_engine.go_modules(into)
        go_engine.hand_back(parts, into)
        if self._go_engine_index is not None:
            # Pass 2 recorded nothing of Go's definitions but what each
            # file's place registered: the rest is the engine's.
            dp = self.factory.definition_processor
            go_engine.hand_back_records(
                self._go_engine_index,
                go_modules | parts.modules.keys(),
                go_engine.GoRecords(
                    locations=dp.function_locations,
                    return_types=dp.method_return_types,
                    field_types=dp.class_field_types,
                    registry=self.function_registry,
                ),
            )
        self._go_engine_parts = None

    def _go_unchanged_read_apart(
        self, claims: Sequence[engine_frame.ModuleClaim]
    ) -> list[str]:
        """The Go files of `claims` the run leaves alone whose bytes the
        engine's index was read from are not those the run commits to its
        hash cache for them, edited in between: the files the run re-parses
        resolved against the edit, which the graph does not hold. Where pass
        2 reads Go, none: its own read of them is the run's."""
        held = self._go_engine_index
        if held is None or self._go_slots is None:
            return []
        read = go_engine.go_read_digests(
            held,
            [
                claim.rel_path
                for claim in claims
                if claim.language == cs.SupportedLanguage.GO
            ],
        )
        self._go_engine_digests = read
        rows = set(self._go_read_rows)
        return [
            key
            for key, digest in read.items()
            if key not in rows
            and (committed := self._go_committed.get(key)) is not None
            and committed not in (cs.HASH_CACHE_UNREADABLE, digest)
        ]

    def _read_js_ts_ahead(
        self,
        walked: list[tuple[Path, str]] | None,
        sources: Mapping[str, bytes],
    ) -> None:
        """Read the run's JS/TS files on the engine before pass 2, which
        parses none and registers each one the run re-parses from this read at
        its place in the walk (`_register_js_ts_slot`). The fold at stage 6
        takes the same read, so the run reads each JS/TS file once: one it
        re-parses from the bytes it holds of it (`sources`, by path from the
        root), every other from the disk. Nothing where `walked` is None, a
        re-ingest or a single-file run that touches none."""
        self._js_ts_read = None
        self._js_ts_slots = None
        self._js_ts_unread = set()
        if walked is None:
            return
        self._js_ts_read, self._js_ts_slots = js_ts_engine.js_ts_read_ahead(
            self.repo_path,
            self.project_name,
            self._engine_claims(walked),
            self.exclude_paths,
            self.unignore_paths,
            sources,
            self._engine_member_groups(),
        )

    def _register_js_ts_slot(
        self, filepath: Path, key: str, language: cs.SupportedLanguage
    ) -> bool:
        """Register a JS/TS file at its place in pass 2 from what the engine
        read of it ahead (`_read_js_ts_ahead`): its module under the name pass
        2 gives it, and its definitions as pass 2 registers them
        (`js_ts_hand_back.register_slot`), so the files after it name theirs
        around them. False for one the engine holds no read of.

        The file is due for its rows before anything of it is registered: a
        run stopped in between writes on its way out the rows of every file
        it registered a definition of (`_write_js_ts_rows_on_the_way_out`)."""
        file = None if self._js_ts_slots is None else self._js_ts_slots.pop(key, None)
        if file is None:
            self._js_ts_unread.add(key)
            return False
        self._js_ts_rows_files.append((filepath, language))
        for name in file.cut_names:
            warn_of_truncated_name(name, filepath)
        self._place_js_ts_slot(
            self.factory, self.function_registry, filepath, file, language
        )
        return True

    @staticmethod
    def _place_js_ts_slot(
        factory: ProcessorFactory,
        registry: FunctionRegistryTrie,
        filepath: Path,
        file: JsTsSlotFile,
        language: cs.SupportedLanguage,
    ) -> None:
        """Register what the engine read of a JS/TS file in `registry` and
        `factory`'s processors, its module under the name they give it: the
        run's own, or those of a probe (`_probe_held_names`)."""
        dp = factory.definition_processor
        imports = factory.import_processor
        module_qn = dp.file_module_qn(filepath)
        dp.module_qn_to_file_path[module_qn] = filepath
        imports.start_module(module_qn)
        with registry.in_language(language):
            js_ts_hand_back.register_slot(
                module_qn,
                file,
                js_ts_hand_back.JsTsSlotTables(
                    registry=registry,
                    simple_names=factory.simple_name_lookup,
                    locations=dp.function_locations,
                    class_owners=dp.class_owner_module,
                    bindings=imports.ts_bindings,
                ),
            )

    def _hand_back_js_ts_index(self) -> None:
        """Fold every JS/TS file of the run's walk as the engine read it ahead of pass 2
        (`_read_js_ts_ahead`), its modules named by the walk's claims
        and its definitions around the names other languages hold in the
        run's registry, and fill the run's tables from the fold, in place of
        what each file's place in pass 2 registered (js_ts_hand_back.py). The
        rows of the re-parsed files are written next
        (`_write_js_ts_definition_rows`). On a run that touches none,
        nothing."""
        files = self._js_ts_engine_walk
        if files is None:
            return
        dp = self.factory.definition_processor
        modules = dp.module_qn_to_file_path
        walk_indices = {path: index for index, (path, _key) in enumerate(files)}
        claims = self._engine_claims(files)
        held = js_ts_engine.held_names(self.function_registry, modules)
        reparsed = [
            cached_relative_path(path, self.repo_path).as_posix()
            for path, _language in self._js_ts_rows_files
        ]
        parts = js_ts_engine.js_ts_index(
            self.repo_path,
            self.project_name,
            claims,
            self.exclude_paths,
            self.unignore_paths,
            held,
            partial(
                js_ts_engine.other_bases,
                self.function_registry,
                self.simple_name_lookup,
                modules,
                walk_indices,
            ),
            rows_paths=reparsed,
            elements=(
                (folder.as_posix(), qn)
                for folder, qn in self.factory.structure_processor.structural_elements.items()
            ),
            groups=self._engine_member_groups(),
            calls=True,
            compiler=self.factory.import_processor.ts_bindings.links(),
            read=self._js_ts_read,
        )
        # No more of the parts than the passes after read: the run's tables
        # hold the rest, and a large repository's parts take a gigabyte.
        self.js_ts_engine_files = [
            JsTsEngineRead(
                folded.file.path, folded.file.digest, folded.module_qn, folded.language
            )
            for folded in parts.files
        ]
        self._js_ts_engine_rows = parts.rows
        js_ts_hand_back.hand_back(
            parts,
            frozenset(reparsed),
            js_ts_hand_back.JsTsTables(
                repo_path=self.repo_path,
                registry=self.function_registry,
                definitions=dp,
                imports=self.factory.import_processor,
                held=[
                    HeldName(qn, natural, line, column, origin)
                    for qn, natural, line, column, origin, _label in held
                ],
            ),
        )
        self._js_ts_engine_calls = parts.linked
        # Filled: a run stopped before here folds again on its way out.
        self._js_ts_engine_walk = None
        self._js_ts_read = None
        hashes, self._js_ts_walk_hashes = self._js_ts_walk_hashes, None
        self._check_js_ts_resolution_reads(parts, files, hashes)
        self._note_reads_apart(
            _EngineReads(
                family=cs.JS_TS_FAMILY_NAME,
                unread=self._js_ts_unread,
                unreadable=parts.unreadable,
                digests={
                    folded.file.path: folded.file.digest for folded in parts.files
                },
            ),
            reparsed,
        )

    def _note_reads_apart(self, reads: _EngineReads, reparsed: Collection[str]) -> None:
        """Have the next run read again each file of a family on the engine
        that the engine could not read, or read other bytes of than the run
        judged it by (`_js_ts_judged`), edited in between, with every file of
        `reparsed`, the family's files this run re-parsed: they resolved
        against what the graph does not hold, or without what it does. One
        that neither read could and the graph does not hold is no difference:
        the run goes without it, as pass 2 goes without a file it cannot
        read."""
        rows = frozenset(reparsed)
        in_graph = set(
            self.factory.definition_processor.module_qn_to_file_path.values()
        )
        apart = {*reads.unread} | {
            key
            for key in reads.unreadable
            if self._js_ts_judged.get(key) != cs.HASH_CACHE_UNREADABLE
            or self.repo_path / key in in_graph
        }
        for key, digest in reads.digests.items():
            judged = self._js_ts_judged.get(key)
            if key not in rows and judged not in (
                None,
                cs.HASH_CACHE_UNREADABLE,
                digest,
            ):
                apart.add(key)
        if not apart:
            return
        logger.warning(ls.ENGINE_READ_APART, count=len(apart), family=reads.family)
        self._engine_read_apart = True
        self._mark_unreadable_for_retry(sorted(apart | rows))

    def _check_js_ts_resolution_reads(
        self,
        parts: JsTsIndexParts,
        files: Sequence[tuple[Path, str]],
        hashes: FileHashCache | None,
    ) -> None:
        """Mark the run's JS/TS files to be read again when a manifest or
        tsconfig the engine's module resolution read is not what the run's
        walk hashed (`hashes`): edited in between, its rules are not those of
        the state the run records, and no rule of change detection names the
        JS/TS files a manifest or tsconfig governs, so the next run reads them
        all again and resolves them by what is on disk then. One the engine
        could not read is marked itself, as `_retry_unread_js_configs` marks
        those Python's rules could not. A file the walk did not hash, or one
        it could not read and the engine could not either, is no
        difference."""
        changed = js_ts_engine.resolution_reads_changed(parts.resolution_reads, hashes)
        if not changed:
            return
        logger.warning(
            ls.JS_TS_RESOLUTION_READ_CHANGED, count=len(changed), path=changed[0]
        )
        # The next sync reads a marked one again and re-parses every file it
        # governs, as after an edit. The run marked those it could not read.
        unread = {path for path, digest in parts.resolution_reads if digest is None}
        self._mark_unreadable_for_retry([path for path in changed if path in unread])
        if any(
            (hashes or {}).get(path) != cs.HASH_CACHE_UNREADABLE
            for path in changed
            if path not in unread
        ):
            self._mark_unreadable_for_retry(
                sorted(key for path, key in files if js_ts_engine.is_js_ts_path(path))
            )

    def _reingest_needs_js_ts_fold(self, keys: Iterable[str]) -> bool:
        """Whether a scoped re-ingest affects any JS/TS file or resolution
        config and therefore needs a JS/TS engine fold."""
        imports = self.factory.import_processor
        return any(
            js_ts_engine.is_js_ts_path(self.repo_path / key)
            or imports.reads_js_resolution_config(key)
            for key in keys
        )

    def _js_excluded_config_state_path(self) -> Path:
        return self.state_dir / cs.JS_CONFIG_STATE_FILENAME

    def _js_excluded_config_digest(self, key: str) -> str:
        rel = PurePosixPath(key)
        if not key or rel.is_absolute() or cs.PATH_PARENT_DIR in rel.parts:
            return ""
        path = self.repo_path / key
        try:
            raw = read_checkout_bytes(
                self.repo_path, path, allow_in_root_symlinks=False
            )
        except (FileNotFoundError, NotADirectoryError, CheckoutPathRejected):
            return ""
        except OSError:
            return cs.HASH_CACHE_UNREADABLE
        return hashlib.md5(raw, usedforsecurity=False).hexdigest()

    def _js_excluded_config_hashes(self) -> dict[str, str]:
        digests = self.factory.import_processor.js_extended_config_digests()
        return {
            key: digest
            for key, digest in digests.items()
            if self._reingest_ignored(self.repo_path / key)
        }

    def _should_refresh_js_excluded_config_hashes(
        self, touched_keys: Collection[str], *, is_full_build: bool = False
    ) -> bool:
        if is_full_build or self._js_resolution_rules_refreshed:
            return True
        imports = self.factory.import_processor
        return any(imports.reads_js_resolution_config(key) for key in touched_keys)

    def _merge_js_ts_walk_excluded_hashes(self, excluded: Mapping[str, str]) -> None:
        if self._js_ts_walk_hashes is None or not excluded:
            return
        present = {key: digest for key, digest in excluded.items() if digest}
        if present:
            self._js_ts_walk_hashes = {**self._js_ts_walk_hashes, **present}

    @staticmethod
    def _load_excluded_js_config_hashes(state_path: Path) -> dict[str, str] | None:
        if not state_path.is_file():
            return {}
        try:
            raw = loads_json(state_path.read_text(encoding=cs.ENCODING_UTF8))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, dict):
            return None
        entries: dict[str, str] = {}
        for k, v in raw.items():
            if not isinstance(k, str) or not isinstance(v, str):
                return None
            entries[k] = v
        return entries

    def _changed_excluded_js_configs(self) -> set[str]:
        state_path = self._js_excluded_config_state_path()
        previous = self._load_excluded_js_config_hashes(state_path)
        if previous is None:
            # Existing ledger is unreadable or corrupted: force a JS/TS rule
            # refresh rather than silently declaring the checkout in sync.
            return {cs.TSCONFIG_FILENAMES[0]}
        if not previous:
            return set()
        return {
            key
            for key, digest in previous.items()
            if self._js_excluded_config_digest(key) != digest
        }

    def _persist_js_excluded_config_hashes(self, current: dict[str, str]) -> None:
        state_path = self._js_excluded_config_state_path()
        if current:
            _publish_hash_cache(state_path, current, observed_at=None)
        elif state_path.exists():
            state_path.unlink(missing_ok=True)

    def _reingest_skipped_js_configs(self, skipped: Collection[str]) -> set[str]:
        if not skipped:
            return set()
        imports = self.factory.import_processor
        return {key for key in skipped if imports.reads_js_resolution_config(key)}

    def _reingest_js_ts_walk(
        self,
        keys: Collection[str],
        walked: list[tuple[Path, str]] | None,
        held: Collection[str],
    ) -> list[tuple[Path, str]] | None:
        """The files a re-ingest of `keys` folds JS/TS from
        (`_reingest_family_walk`): None for a call that touches no JS/TS
        file."""
        if not self._reingest_needs_js_ts_fold(keys):
            return None
        return self._reingest_family_walk(
            keys, walked, held, js_ts_engine.is_js_ts_path
        )

    def _reingest_python_walk(
        self,
        keys: Collection[str],
        walked: list[tuple[Path, str]] | None,
        held: Collection[str],
    ) -> list[tuple[Path, str]] | None:
        """The files a re-ingest of `keys` folds Python from
        (`_reingest_family_walk`): None for a call that touches no Python
        file, and where pass 2 parses them. What an updater that lives on has
        registered counts with what the graph answers, as pass 2 resolves
        names into it."""
        if not self._python_read_by_engine or not any(
            self._reads_as_python(self.repo_path / key) for key in keys
        ):
            return None
        registered = {
            cached_relative_path(path, self.repo_path).as_posix()
            for path in self.factory.definition_processor.module_qn_to_file_path.values()
        }
        return self._reingest_family_walk(
            keys, walked, registered.union(held), self._reads_as_python
        )

    def _reads_as_python(self, path: Path) -> bool:
        """Whether the engine reads `path` for the Python of a run
        (`_read_python_ahead`): a notebook may hold another language, which
        it says."""
        return (
            is_notebook_path(path)
            or self._tree_sitter_language(path) == cs.SupportedLanguage.PYTHON
        )

    def _reingest_family_walk(
        self,
        keys: Collection[str],
        walked: list[tuple[Path, str]] | None,
        held: Collection[str],
        is_of_family: Callable[[Path], bool],
    ) -> list[tuple[Path, str]]:
        """The files a re-ingest of `keys` folds a family of languages from:
        the repository's walk (`walked`, when read already), but the family's
        files it neither re-parses nor finds among `held`, those the graph
        holds. The next sync indexes those, and until then no node stands for
        what they define."""
        if walked is None:
            walked = self._walked_files()
        return [
            (path, key)
            for path, key in walked
            if key in held or key in keys or not is_of_family(path)
        ]

    def _read_js_ts_and_python_ahead_of_reingest(
        self,
        reparse: Mapping[str, Path],
        keys: Collection[str],
        js_configs: Collection[str],
        walked: list[tuple[Path, str]] | None,
        held: Collection[str],
    ) -> tuple[list[tuple[Path, str]] | None, list[tuple[Path, str]] | None]:
        """`_read_js_ts_and_python_ahead` for a re-ingest of `keys`, which
        re-parses `reparse`: the files each family is folded from, `js_configs`
        the edited configurations JS/TS's are read by."""
        js_ts = self._reingest_js_ts_walk({*keys, *js_configs}, walked, held)
        self._read_js_ts_ahead(
            js_ts,
            {}
            if js_ts is None
            else self._pin_reingest_sources(reparse, js_ts_engine.is_js_ts_path),
        )
        python = self._reingest_python_walk(keys, walked, held)
        self._read_python_ahead(
            python,
            {}
            if python is None
            else self._pin_reingest_sources(reparse, self._reads_as_python),
        )
        return js_ts, python

    def _pin_reingest_sources(
        self, reparse: Mapping[str, Path], is_of_family: Callable[[Path], bool]
    ) -> dict[str, bytes]:
        """The bytes a re-ingest takes of each file of a family it re-parses,
        pinned so the engine folds what the hash cache then records
        (`_reingest_source`): those its interface or flow was judged on, else
        read now, before anything is deleted. A file that cannot be read now
        has none, as for the re-parse, which reports it."""
        pinned = self._reingest_pinned_sources
        sources: dict[str, bytes] = {}
        for key, path in reparse.items():
            if not is_of_family(path):
                continue
            if key not in pinned:
                data = _read_bytes_or_none(path, root=self.repo_path)
                if data is None:
                    continue
                pinned[key] = data
            sources[key] = pinned[key]
        return sources

    def _reingest_js_ts_walk_hashes(
        self,
        hashes: FileHashCache,
        reparse: Mapping[str, Path],
        gone: Mapping[str, Path],
        skipped_js_configs: Collection[str],
    ) -> FileHashCache:
        untouched = {
            key: digest
            for key, digest in hashes.items()
            if key not in reparse and key not in gone
        }
        excluded = _load_hash_cache(self._js_excluded_config_state_path())
        for key, digest in excluded.items():
            if key not in skipped_js_configs and digest:
                untouched[key] = digest
        return untouched

    def _reingest_refresh_js_config_hashes(self, touched_keys: Collection[str]) -> None:
        if not self._should_refresh_js_excluded_config_hashes(touched_keys):
            return
        self._persist_js_excluded_config_hashes(self._js_excluded_config_hashes())

    def _engine_member_groups(self) -> JsTsMemberGroups:
        """The capture groups the run writes JS/TS's and Python's members for,
        which the engine then reads (js_ts_engine.py, python_engine.py): the
        ones whose edges pass 2's emitters check before they write a
        member."""
        return JsTsMemberGroups(
            parameters=self.capture.rel_enabled(cs.RelationshipType.HAS_PARAMETER),
            fields=self.capture.rel_enabled(cs.RelationshipType.HAS_FIELD),
            variants=self.capture.rel_enabled(cs.RelationshipType.HAS_VARIANT),
            constants=self.capture.rel_enabled(cs.RelationshipType.DEFINES_CONSTANT),
            no_local_methods=not settings.CAPTURE_FUNCTION_LOCAL_DEFINITIONS,
        )

    def _write_js_ts_definition_rows(self) -> None:
        """Write the Rust engine's rows for the JS/TS files the run
        re-parsed: their Modules, definitions, parameters, fields, enum
        variants and constants and what contains or declares each, with what
        is their files' (js_ts_engine.py); and keep what the engine read of
        them for the passes after stage 6, which `_release_engine_facts` puts
        in the run's lists at the files' places. The files stay due until
        their rows are written: a run stopped in between writes them on its
        way out (`_write_js_ts_rows_on_the_way_out`)."""
        rows = self._js_ts_engine_rows
        if self.js_ts_engine_files is None or not self._js_ts_rows_files:
            return
        dp = self.factory.definition_processor
        props: dict[str, GoFileProps] = {}
        for path, language in self._js_ts_rows_files:
            key = cached_relative_path(path, self.repo_path).as_posix()
            props[key] = GoFileProps(
                definition={
                    cs.KEY_PATH: key,
                    cs.KEY_ABSOLUTE_PATH: cached_resolve_posix(path),
                },
                module=dp.module_file_props(path, language),
            )
        try:
            js_ts_engine.write_definition_rows(rows, props, self._sink)
        except Exception:
            self._engine_rows_refused = True
            raise
        self._js_ts_rows_files = []
        self._js_ts_engine_rows = ()
        if self._engine_member_groups().constants:
            dp.pending_constant_types.extend(js_ts_engine.constant_types(rows))
        self._js_ts_facts = {
            file.path: go_engine.GoDefinitionFacts(
                file.path, file.pending, go_engine.GoPendingFacts([], [], [], [])
            )
            for file in rows
            if file.pending is not None
        }

    def _write_js_ts_rows_on_the_way_out(self) -> None:
        """Write JS/TS's rows for a run or re-ingest stopped before stage 6
        wrote them, as `_write_go_rows_on_the_way_out` writes Go's: the rows
        of each JS/TS file whose place in pass 2 it reached, folded here
        unless stage 6 had filled the run's tables from the fold already, so
        the edges restored on the way out find their targets. A no-op once
        stage 6 has written them, and on a run that reached no JS/TS file."""
        if not self._js_ts_rows_files:
            return
        try:
            self._hand_back_js_ts_index()
        finally:
            self._write_js_ts_definition_rows()

    def _forget_js_ts_rows(self) -> None:
        """Start a run or a re-ingest with nothing of JS/TS's read, rows or
        facts held."""
        self._js_ts_read = None
        self._js_ts_slots = None
        self._js_ts_unread = set()
        self._js_ts_rows_files = []
        self._js_ts_facts = {}
        self._js_ts_judged = {}

    def _release_engine_facts(
        self, go: Mapping[str, go_engine.GoDefinitionFacts] | None = None
    ) -> None:
        """Put back what pass 2 and the receiver methods queued for the
        passes after stage 6 and the gate held, in one release, each where
        it stood, with the engine's at the places of the JS/TS and Python
        files whose rows it wrote (`_write_js_ts_definition_rows`,
        `_write_python_definition_rows`) and of the Go files of `go`. One
        release for all, as two would put a later file's entries before an
        earlier one's where they held one place (go_engine.GoFactsGate)."""
        js_ts, self._js_ts_facts = self._js_ts_facts, {}
        python, self._python_facts = self._python_facts, {}
        self._go_facts.release(self._go_pending(), {**js_ts, **python, **(go or {})})

    def _write_go_definition_rows(self) -> None:
        """Write the Rust engine's rows for the Go files pass 2 re-parsed:
        their Modules, definitions, parameters and fields and what contains
        or declares each, with what is their files' (go_engine.py); then
        what the run held back for them; and put the engine's type facts,
        members' types and IMPORTS entries in the run's lists at the files'
        places, with JS/TS's (`_release_engine_facts`). On a run that
        re-parsed no Go file, JS/TS's alone.

        The files stay pending until their rows are written: a run stopped
        in between writes them on its way out (`_write_go_rows_on_the_way_out`),
        and writing them again changes nothing the first write wrote."""
        self._write_go_rows_of(self._go_rows_files)
        self._go_rows_files = []

    def _write_go_rows_of(self, files: Sequence[tuple[Path, str | None]]) -> None:
        held = self._go_engine_index
        if held is None or not files:
            self._go_rows.release()
            self._release_engine_facts()
            return
        dp = self.factory.definition_processor
        parsed: dict[str, str | None] = {}
        props: dict[str, GoFileProps] = {}
        for path, digest in files:
            key = cached_relative_path(path, self.repo_path).as_posix()
            parsed[key] = digest
            props[key] = GoFileProps(
                definition={
                    cs.KEY_PATH: key,
                    cs.KEY_ABSOLUTE_PATH: cached_resolve_posix(path),
                },
                module=dp.module_file_props(path, cs.SupportedLanguage.GO),
            )
        found = go_engine.go_definition_rows(
            held,
            list(props),
            (
                (folder.as_posix(), qn)
                for folder, qn in self.factory.structure_processor.structural_elements.items()
            ),
            go_engine.other_definitions(self._go_registries()),
        )
        # The engine's read is the run's only one, so its rows agree with its
        # index, its link and its calls, and are written whatever the digests
        # say; a file it read other bytes of than the run's own read hashed is
        # read again by the next run.
        unmatched = go_engine.unmatched_reads(found, parsed)
        apart = [rows for rows in found if rows.path in unmatched]
        self._note_go_reads_apart(unmatched, go_engine.defined_simple_names(apart))
        self._write_engine_go_rows(found, props, held)

    def _note_go_reads_apart(
        self, keys: Collection[str], names: Collection[str] = ()
    ) -> None:
        """The one rule for a Go file an engine read (ahead of pass 2, or at
        stage 7) saw other bytes of than the run commits to its hash cache,
        or that Python's own read of it disagrees with: the next run reads
        again the file, every file the run re-parsed, and the unchanged files
        waiting on one of `names`, those the engine's read of the file
        defines; and the callers of the edges the run cannot restore into it
        (`_restore_inbound_edges`). What a file declares places what other
        files hang off it, and the plan was made from the run's read: a name
        the engine's read gave the file was never offered to the callers
        waiting on it, and once written the next run's plan finds it in the
        graph already; a name it lacks drops the edges captured into it,
        which nothing finds again once the file has it back."""
        if not keys:
            return
        logger.warning(ls.GO_ENGINE_READ_APART, count=len(keys))
        self._engine_read_apart = True
        self._mark_unreadable_for_retry(
            sorted({*keys, *self._reparsed_file_keys, *self._waiters_of(names)})
        )

    def _write_engine_go_rows(
        self,
        found: Sequence[GoDefinitionRows],
        props: Mapping[str, GoFileProps],
        held: engine_frame.GoIndexHandle,
    ) -> None:
        """Write the engine's rows of `found`, each with what `props` holds of
        its file, then what the run held back for them, and put the engine's
        facts of the same files in the run's lists."""
        files_written = frozenset(props)

        def release_the_rest(
            written: frozenset[tuple[str, str]], refused: frozenset[str]
        ) -> None:
            # Before the engine's relationship rows: a node of what was held
            # may start one.
            # A file one of whose engine nodes the store refused keeps
            # what else was held of it.
            self._engine_rows_refused = self._engine_rows_refused or bool(refused)
            self._go_rows.release(
                files=files_written - refused, written=written, members=True
            )

        self._go_rows_written = go_engine.write_definition_rows(
            found, props, self._sink, then=release_the_rest
        )
        # The same files' facts, as their rows: the engine's where it wrote
        # those.
        self._release_engine_facts(
            {
                read.path: read
                for read in go_engine.go_definition_facts(held, list(props))
            }
        )

    def _write_go_rows_on_the_way_out(self) -> None:
        """Write Go's rows for a run or re-ingest stopped before stage 6 wrote
        them: the rows of each Go file whose
        place in pass 2 it reached, from the engine's index, folded here
        unless stage 6 had folded it already, and handed back into the
        registries if a stop landed between the fold and `hand_back`, so the
        edges restored on the way out find their targets, receiver methods
        included. A no-op once stage 6 has written them, and on a run that
        reached no Go file."""
        try:
            if self._go_engine_parts is not None:
                self._finish_go_hand_back(self._go_engine_parts, self._go_registries())
            elif self._go_slots is not None and self._go_engine_files is not None:
                self._hand_back_go_index()
        finally:
            if self._go_slots is not None and self._go_rows_files:
                self._write_go_definition_rows()

    def _write_engine_rows_on_the_way_out(self) -> None:
        """Write the rows a stopped run or re-ingest owes for the JS/TS,
        Python and Go files it registered from the engine's read, then what
        else it held back or queued. Each step runs whatever the one before it
        raised."""
        _run_each(
            self._write_js_ts_rows_on_the_way_out,
            self._write_python_rows_on_the_way_out,
            self._write_go_rows_on_the_way_out,
            self._go_rows.release,
            self._release_engine_facts,
        )

    def _forget_go_rows(self) -> None:
        """Start a run or a re-ingest with nothing of Go's rows or facts
        held."""
        self._go_rows.discard()
        self._go_facts.discard()
        self._go_rows_files = []
        self._go_rows_written = frozenset()
        self._engine_rows_refused = False
        self._go_engine_parts = None
        self._go_read = None
        self._go_read_rows = []
        self._go_slots = None
        self._go_committed = {}
        self._go_left_alone = set()
        self._slot_route_sources = {}

    def _go_members(self, rel_type: cs.RelationshipType) -> bool:
        """Whether the engine reads the Go members whose edges are
        `rel_type` (HAS_PARAMETER, HAS_FIELD): with the capture group on,
        where its facts are the run's."""
        return self.capture.rel_enabled(rel_type)

    def _go_pending(self) -> go_engine.GoPendingFacts:
        """The run's lists of what the passes after stage 6 read, which hold
        Go's part, and JS/TS's where the engine reads them, from the engine
        while their rows are the engine's."""
        dp = self.factory.definition_processor
        return go_engine.GoPendingFacts(
            dp.pending_type_facts,
            dp.pending_parameter_types,
            dp.pending_field_types,
            self.factory.import_processor.deferred_import_edges,
        )

    def _go_registries(self) -> go_engine.GoRegistries:
        """The run's registries the Go engine's hand-back writes into, and
        what its link reads other languages' definitions from."""
        dp = self.factory.definition_processor
        return go_engine.GoRegistries(
            modules=dp.module_qn_to_file_path,
            registry=self.function_registry,
            import_processor=self.factory.import_processor,
            parents=dp.class_inheritance,
            packages=dp.go_package_names,
            methods=dp.go_methods,
            return_types=dp.go_function_return_types,
            builds=dp.go_builds,
            interfaces=dp.go_interfaces,
            class_owners=dp.class_owner_module,
            locations=dp.function_locations,
            read_back=dp.rehydrated_definition_paths,
        )

    def _restore_reached_import_state(self, carried: Sequence[ResultRow] = ()) -> None:
        """Parse the imports of the unchanged modules re-parsed files reach.

        An incremental run parses only the changed files, yet resolving them
        follows re-exports through the import maps of the modules they import
        from: `from pkg import Client` names `pkg.Client`, which only
        `pkg/__init__.py`'s map turns into `pkg._client.Client`. A clean index
        holds every map; without them the receiver lost its type and the call
        bound by name to whatever else carries it (issue #2559).

        What is read is the import closure of the re-parsed files: each module
        an import names is restored and then walked in turn. A reached
        definition carries the walk on too, since resolving its own
        annotations (`def make() -> Client` in an unchanged module) reads its
        module's map, and that can lead to yet another re-export. A module no
        re-parsed file reaches is never parsed, and a module whose imports
        this updater already holds is not parsed again.

        A C/C++ header is reached the other way too: the files that include
        it, directly or through other headers, decide which `static`
        functions its calls may bind, so their maps are restored first and
        the walk then follows them on to what they include (issue #3802).
        """
        mapping = self.factory.import_processor.import_mapping
        module_paths = self.factory.definition_processor.module_qn_to_file_path
        if all(module_qn in mapping for module_qn in module_paths):
            # A full build or a reused updater: every map is already held.
            return
        restored = self._restore_c_includer_imports(module_paths, carried)
        restored += self._restore_import_closure(module_paths)
        if restored:
            logger.info(
                "Restored the imports of {count} unchanged modules the re-parsed files reach",
                count=restored,
            )

    def _restore_c_includer_imports(
        self, module_paths: Mapping[str, Path], carried: Sequence[ResultRow]
    ) -> int:
        """Restore the imports of every unchanged C/C++ file that includes a
        held one, directly or through other headers.

        A header is compiled inside each file that includes it: util.h's
        `wrap()` may call the `static helper()` of main.c two includes up,
        and the resolver finds main.c by reading every held map
        (`_c_includers`). A new updater held only the re-parsed files' maps,
        and those of the direct includers it re-parsed as dependents, so
        main.c was never found and the edge a fresh index writes was lost.

        When the capture records IMPORTS edges on a queryable graph, those
        saved edges (plus `carried` for deleted subtrees) name the includers
        without reading unrelated C/C++ sources from disk. When IMPORTS is
        disabled or the ingestor is non-querying, the walk falls back to
        scanning unchanged C/C++ sources for spelled file names. Returns how
        many modules had their imports restored.
        """
        mapping = self.factory.import_processor.import_mapping
        frontier = {qn for qn in mapping if _is_c_family(qn, module_paths)}
        if not frontier:
            return 0
        if self.capture.rel_enabled(cs.RelationshipType.IMPORTS) and isinstance(
            self.ingestor, QueryProtocol
        ):
            return self._restore_c_includers_from_graph(
                sorted(frontier), module_paths, carried
            )
        return self._restore_c_includers_from_source(frontier, module_paths)

    def _restore_c_includers_from_graph(
        self,
        frontier: list[str],
        module_paths: Mapping[str, Path],
        carried: Sequence[ResultRow],
    ) -> int:
        """Walk C/C++ includers upward using saved IMPORTS edges in the graph
        and captured inbound edges from deleted subtrees."""
        includers = _captured_includers(carried)
        walked = set(frontier)
        siblings: StemSiblingModules | None = None
        restored = 0
        while frontier:
            reached = {
                *self._graph_importers(frontier),
                *(qn for target in frontier for qn in includers.get(target, ())),
            }
            next_holders = [
                holder
                for holder in sorted(reached - walked)
                if _is_c_family(holder, module_paths)
            ]
            walked.update(reached)
            if next_holders and siblings is None:
                siblings = self.factory.import_processor.stem_sibling_modules(
                    module_paths
                )
            frontier = []
            if siblings is None:
                continue
            for holder in next_holders:
                if self._restore_repointed_imports(holder, module_paths, siblings):
                    restored += 1
                    frontier.append(holder)
        return restored

    def _graph_importers(self, module_qns: list[str]) -> set[str]:
        """The project's modules whose IMPORTS edges end in `module_qns`."""
        if not isinstance(self.ingestor, QueryProtocol):
            return set()
        try:
            rows = self.ingestor.fetch_all(
                cq.CYPHER_GRAPH_IMPORTERS_OF,
                {
                    cs.KEY_QNS: module_qns,
                    cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT,
                },
            )
        except Exception:
            # A full build parsed every file and holds every include, so it
            # goes on. An incremental run that read the outage as "none" lost
            # the calls an includer's statics bind and still committed its
            # hashes, so a retry found nothing to sync; it aborts, as the
            # inbound capture does.
            if not self._is_full_build:
                raise
            logger.warning(
                "Could not read which files include the re-parsed C/C++ headers; a call in one may miss a static function of a file that includes it."
            )
            return set()
        return {
            qn for row in rows if isinstance(qn := row.get(cs.KEY_QUALIFIED_NAME), str)
        }

    def _restore_c_includers_from_source(
        self, frontier: set[str], module_paths: Mapping[str, Path]
    ) -> int:
        """Fallback includer walk when IMPORTS edges are not stored in the
        graph: scan unchanged regular C/C++ sources for spelled file names."""
        imports = self.factory.import_processor
        candidates = self._c_include_candidates(module_paths)
        siblings: StemSiblingModules | None = None
        restored = 0
        while frontier and candidates:
            names = {module_paths[qn].name for qn in frontier}
            reached = sorted(
                qn for qn, spelled in candidates.items() if spelled & names
            )
            step_restored, siblings = self._restore_source_candidates(
                reached, candidates, module_paths, siblings
            )
            restored += step_restored
            displaced = imports.displaced_include_targets()
            includers = {
                module_qn
                for module_qn in reached
                if module_qn in candidates
                and self._includes_one_of(module_qn, frontier, displaced)
            }
            for module_qn in includers:
                del candidates[module_qn]
            frontier = includers
        return restored

    def _restore_source_candidates(
        self,
        reached: Sequence[str],
        candidates: dict[str, frozenset[str]],
        module_paths: Mapping[str, Path],
        siblings: StemSiblingModules | None,
    ) -> tuple[int, StemSiblingModules | None]:
        mapping = self.factory.import_processor.import_mapping
        restored = 0
        for module_qn in reached:
            if module_qn in mapping:
                # Parsed in an earlier step, for a header it spells but
                # does not include.
                continue
            if siblings is None:
                siblings = self.factory.import_processor.stem_sibling_modules(
                    module_paths
                )
            if self._restore_repointed_imports(module_qn, module_paths, siblings):
                restored += 1
            else:
                del candidates[module_qn]
        return restored, siblings

    def _includes_one_of(
        self,
        module_qn: str,
        targets: Collection[str],
        displaced: Mapping[str, frozenset[str]],
    ) -> bool:
        """Whether `module_qn`'s held map includes one of `targets`, read as
        the resolver reads it (`_c_includers`): its bindings and the includes
        a later one displaced, but not its own `module X;` declaration."""
        imports = self.factory.import_processor
        return any(
            target in targets and not imports.declares_cpp_module(module_qn, target)
            for target in (
                *imports.import_mapping.get(module_qn, {}).values(),
                *displaced.get(module_qn, ()),
            )
        )

    def _read_regular_c_source(
        self, path: Path, language: cs.SupportedLanguage
    ) -> bytes | None:
        # Open confined without following any symlink component and validate
        # regular file via fstat (#3721, #4297). Unreadable regular files abort
        # an incremental sync/reingest so incomplete include state is never
        # committed as in sync.
        try:
            raw = read_checkout_bytes(
                self.repo_path, path, allow_in_root_symlinks=False
            )
        except (FileNotFoundError, NotADirectoryError, CheckoutPathRejected):
            return None
        except OSError:
            if not self._is_full_build:
                raise
            return None
        return grammar_bytes(raw, language, path)

    def _c_include_candidates(
        self, module_paths: Mapping[str, Path]
    ) -> dict[str, frozenset[str]]:
        """{unheld C/C++ module: the C/C++ file names its source spells as a
        path segment}, for each one Pass 2 parses that spells any.

        Read and decoded as Pass 2 reads an include's path (`grammar_bytes`,
        `decode_node_text`). A quoted include resolves to a file only through
        a path whose last segment is that file's name, between the quotes and
        the separators, so splitting the source there loses no include; a
        name spelled anywhere else only costs a parse that finds nothing.
        """
        mapping = self.factory.import_processor.import_mapping
        c_family = {
            module_qn: path
            for module_qn, path in module_paths.items()
            if _is_c_family(module_qn, module_paths)
        }
        names = {path.name for path in c_family.values()}
        candidates: dict[str, frozenset[str]] = {}
        for module_qn, path in c_family.items():
            if (
                module_qn in mapping
                or (language := self._imports_language(path)) is None
            ):
                continue
            if (source := self._read_regular_c_source(path, language)) is None:
                continue
            segments = _INCLUDE_PATH_SEPARATORS.split(decode_node_text(source))
            if spelled := names.intersection(segments):
                candidates[module_qn] = frozenset(spelled)
        return candidates

    def _restore_repointed_imports(
        self,
        module_qn: str,
        module_paths: Mapping[str, Path],
        siblings: StemSiblingModules,
    ) -> bool:
        """Restore one unchanged module's imports, re-pointed at its own
        language's stem siblings; False when Pass 2 would not parse them.

        A restored map names a shared stem as written (`proj.shim.Widget`),
        while the module carries its suffix (`proj.shim.py`, issue #2586).
        The re-parsed maps were re-pointed before the walks; a restored one
        must be too before its targets are looked up, or the suffixed module
        is never found and never restored.
        """
        if not self._restore_module_imports(module_qn, module_paths[module_qn]):
            return False
        self.factory.import_processor.point_module_imports_at_own_language_siblings(
            module_qn, module_paths, siblings
        )
        return True

    def _restore_import_closure(self, module_paths: Mapping[str, Path]) -> int:
        """Walk out from every held map, restoring each unheld module reached.

        Returns how many modules had their imports restored.
        """
        import_processor = self.factory.import_processor
        mapping = import_processor.import_mapping
        # Read once: each restored map is re-pointed before the walk reads it.
        siblings = import_processor.stem_sibling_modules(module_paths)
        conftests = conftest_modules(module_paths)
        # A header a later include took the local name of (`a/early.h`, then
        # `b/early.h`) is in no map, yet is still compiled into the file, and
        # the resolver follows it on to what it includes (`_include_closure`).
        # Read again after each restore, which can displace more.
        displaced = import_processor.displaced_include_targets()
        # The walk is a closure, so the order scopes are taken in is moot.
        pending = list(dict.fromkeys((*mapping, *import_processor.js_export_bindings)))
        walked = set(pending)
        restored = 0
        while pending:
            scope = pending.pop()
            targets = self._import_closure_targets(scope, displaced, module_paths)
            # No import joins a test to the conftest.py files above it, whose
            # own names say what their fixtures return.
            targets += conftests_above(module_paths.get(scope), conftests)
            for target in targets:
                holder = _module_holding(target, module_paths)
                if holder is None or holder in walked:
                    continue
                walked.add(holder)
                if holder not in mapping:
                    if not self._restore_repointed_imports(
                        holder, module_paths, siblings
                    ):
                        continue
                    restored += 1
                    displaced = import_processor.displaced_include_targets()
                pending.append(holder)
        return restored

    def _import_closure_targets(
        self,
        scope: str,
        displaced: Mapping[str, frozenset[str]],
        module_paths: Mapping[str, Path],
    ) -> list[str]:
        """What the import walk follows on to from `scope`
        (`_restore_import_closure`)."""
        import_processor = self.factory.import_processor
        # A copy, not a live view: restoring a Rust module commits its
        # inline-`mod` uses under their scope keys until its parse is
        # retracted, and `mod b {}` in `a.rs` keys on the same qn as a
        # cfg-twin `a/b.rs`, so `scope`'s own dict can change mid-loop.
        # Its inline `mod`s' uses join it: they stay held back until the
        # arbitration after this walk, and an import through one
        # (`use crate::api::inner::Widget`) leads on from there.
        targets = [
            *import_processor.import_mapping.get(scope, {}).values(),
            *import_processor.js_namespace_export_targets(scope),
            *import_processor.js_dynamic_import_targets(scope),
            *import_processor.python_runtime_export_targets(scope),
            *displaced.get(scope, ()),
            *import_processor.rust_mod_scope_targets(scope),
            # A Lean import passes the module's own imports on, and its
            # map names each module by its path as written.
            *import_processor.lean_import_targets(scope),
        ]
        targets += _js_entry_modules(targets, module_paths)
        return targets

    def _restore_unparsed_rust_impl_self_paths(self) -> None:
        """Restore Rust impl paths for out-of-module and operator methods.

        A call written with its type's path (`crate::model::Foo::run()`)
        binds such a block only when the block's own self path names that
        type, and parsing records the path only for the files it reads. An
        incremental run that re-parsed only the caller lost the edge into an
        unchanged `impl crate::model::Foo { fn run() }` that a clean index
        emits (PR #2993 review).

        The path is read the way the block's module reads it, so the maps
        that reading follows come back too: the block's file's, where a bare
        `impl Foo` finds its `use`, and the module a written path names,
        whose `pub use` may re-export the type. The import walk after this
        follows each of those maps on to the next re-export.
        """
        modules = self._unparsed_rust_impl_modules()
        if not modules:
            return
        # Read only now: the view loads a grammar on first access, and a
        # project with no Rust must not pay for one.
        lang_queries = self.queries.get(cs.SupportedLanguage.RUST)
        if lang_queries is None:
            return
        dp = self.factory.definition_processor
        for module_qn in sorted(modules):
            path = dp.module_qn_to_file_path.get(module_qn)
            if path is None:
                continue
            # First: restoring a Rust file's imports drops the impl paths it
            # recorded.
            self._restore_unheld_imports(module_qn)
            entry = self.ast_cache.load(path)
            if entry is None:
                continue
            # The block's methods are found among Rust's variants (#3954).
            with self.function_registry.in_language(cs.SupportedLanguage.RUST):
                written_paths = dp.restore_rust_impl_self_paths(
                    entry[0], module_qn, lang_queries
                )
            for written in written_paths:
                self._restore_rust_path_module_imports(written.path, written.module_qn)

    def _restore_rust_path_module_imports(self, path: str, module_qn: str) -> None:
        # `impl crate::facade::Foo` reads `Foo` in `facade`'s map. A head the
        # file imports instead (`impl facade::Foo`) leads there through that
        # import, which the walk follows.
        if cs.SEPARATOR_DOUBLE_COLON not in path:
            return
        module_paths = self.factory.definition_processor.module_qn_to_file_path
        target = self._rust_written_path_qn(path, module_qn, module_paths)
        if target is None:
            return
        holder = _module_holding(target, module_paths)
        if holder is not None:
            self._restore_unheld_imports(holder)

    def _rust_written_path_qn(
        self, path: str, module_qn: str, module_paths: Mapping[str, Path]
    ) -> str | None:
        # Rewritten as the resolver reads it: `crate::`, `self::`, `super::`
        # and a workspace crate head the way a `use` is, and a head naming a
        # module beside the block (`impl inner::Foo` under `mod inner;`)
        # from that module.
        import_processor = self.factory.import_processor
        target = import_processor._rewrite_rust_local_use_path(path, module_qn)
        if target == cs.RUST_UNRESOLVABLE_QN:
            return None
        if cs.SEPARATOR_DOUBLE_COLON not in target:
            return target
        segments = path.split(cs.SEPARATOR_DOUBLE_COLON)
        head_qn = import_processor._rust_resolve_relative(
            module_qn, segments[:1], module_qn
        )
        if head_qn not in module_paths:
            return None
        return import_processor._rust_resolve_relative(module_qn, segments, module_qn)

    def _restore_unheld_imports(self, module_qn: str) -> None:
        if module_qn not in self.factory.import_processor.import_mapping:
            self._restore_requeued_imports(module_qn)

    def _unparsed_rust_impl_modules(self) -> set[str]:
        # A block away from its type needs its written self path. Even a
        # local block needs its trait path for operator syntax: a method
        # named add might be inherent, or one of several Add impls.
        # The same goes for one a re-parsed file names with its trait.
        modules: set[str] = set()
        qualified: set[str] | None = None
        rehydrated = self.factory.definition_processor.rehydrated_definition_paths
        for qn, path in rehydrated.items():
            if (
                not path.endswith(cs.EXT_RS)
                or self.function_registry.get(qn) != NodeType.METHOD
            ):
                continue
            owner, _, method = _natural_qn(qn).rpartition(cs.SEPARATOR_DOT)
            if qualified is None:
                qualified = self._rust_trait_qualified_items()
            if (
                owner not in self.function_registry
                or method in cs.RS_OPERATOR_METHODS
                or method in qualified
            ):
                modules.add(self._recorded_module_qn(path))
        return modules

    def _rust_trait_qualified_items(self) -> set[str]:
        """The items the re-parsed Rust files call as `<Type as Trait>::item`."""
        items: set[str] = set()
        module_paths = self.factory.definition_processor.module_qn_to_file_path
        for module_qn in self.factory.import_processor.import_mapping:
            path = module_paths.get(module_qn)
            if path is None or path.suffix != cs.EXT_RS:
                continue
            if (entry := self.ast_cache.load(path)) and (source := entry[0].text):
                items.update(
                    _RUST_TRAIT_ITEM.findall(source.decode(cs.ENCODING_UTF8, "replace"))
                )
        return items

    def _restore_requeued_imports(self, module_qn: str) -> None:
        """Parse the imports of an unchanged module for its requeued
        annotations, which resolve through them as a fresh index's do: no
        re-parsed file need reach it (#3007 review)."""
        module_paths = self.factory.definition_processor.module_qn_to_file_path
        path = module_paths.get(module_qn)
        if path is None or not self._restore_module_imports(module_qn, path):
            return
        import_processor = self.factory.import_processor
        # Re-pointed as the closure walk re-points what it restores (#2586).
        import_processor.point_module_imports_at_own_language_siblings(
            module_qn, module_paths, import_processor.stem_sibling_modules(module_paths)
        )
        self.factory.type_inference.forget_java_supertypes()

    def _restore_module_imports(self, module_qn: str, path: Path) -> bool:
        """Parse one unchanged module's imports; False when Pass 2 would not,
        and for a file whose map the engine's hand-back writes, Go's
        (go_engine.py), JS/TS's (js_ts_hand_back.py) and, on a run that folds
        them, Python's (python_hand_back.py)."""
        language = self._imports_language(path)
        if (
            language is None
            or language in cs.RUST_ONLY_LANGUAGES
            or (language == cs.SupportedLanguage.PYTHON and self._python_folds())
        ):
            return False
        entry = self.ast_cache.load(path)
        if entry is None:
            return False
        root_node, language = entry
        self.factory.import_processor.restore_unparsed_imports(
            root_node,
            module_qn,
            language,
            self.queries,
            self.factory.definition_processor.function_locations,
        )
        return True

    def _imports_language(self, path: Path) -> cs.SupportedLanguage | None:
        """The language Pass 2 parses the imports of `path` in; None when it
        parses none.

        Pass 2 parses a file's imports only where `_route` sends it to
        tree-sitter, or to the notebook tier, which parses a notebook's code
        cells as Python, so this asks `_route` too: a file libclang emitted,
        or one whose language runs on another engine, is not read back.
        """
        try:
            path.relative_to(self.repo_path)
        except ValueError:
            return None
        route = self._route(path)
        match route.tier:
            case cs.FileTier.TREE_SITTER:
                language = route.language
            case cs.FileTier.NOTEBOOK:
                # A notebook in another language has no Module to restore,
                # and its source reads as no tree (`_load_notebook_ast`).
                language = cs.SupportedLanguage.PYTHON
            case _:
                return None
        if language is None:
            return None
        language_queries = self.queries.get(language)
        if language_queries is None or not language_queries.get(cs.QUERY_IMPORTS):
            return None
        return language

    @property
    def state_dir(self) -> Path:
        """Where this checkout's sync state is read and written.

        Under CGR_HOME rather than in the working tree, where it showed up in
        `git status` and a read-only checkout could not keep it (issue
        #2427). Resolving it moves in what an older cgr left in the tree, so
        the first sync after an upgrade reads the hash cache it had.
        """
        if self._state_dir is None:
            self._state_dir = prepare_state_dir(self.repo_path)
        return self._state_dir

    @property
    def call_pass_failures(self) -> list[Path]:
        """Files the last call pass failed in, whole or in one caller (#3173).

        Each one logged its error and kept every edge it could, so the run
        still completes; the sync summary names them, since an exit-0 "done"
        was the only other signal that a file had lost its calls.
        """
        processor = self.factory._call_processor
        if processor is None:
            return []
        return sorted(processor.failed_call_files)

    @property
    def go_types_degraded(self) -> tuple[str, ...]:
        """The Go module roots (`.` for the repository's own) whose type
        check did not finish in the last run, sorted: the heuristics answered
        for them, and their files are marked for the next run to read again
        (`_mark_go_types_degraded_for_retry`). The sync summary names them,
        since the warning scrolls away and the run still reads "done"."""
        return self._go_types_degraded

    def _require_repo_dir(self) -> None:
        """Raise `FileNotFoundError` unless `self.repo_path` is a directory.

        `run` checks this before `holds_sync_lock` takes the lock, so a
        missing root is reported as missing, and no state directory is made
        for it under CGR_HOME (issues #1651, #2441).
        """
        if not self.repo_path.is_dir():
            raise FileNotFoundError(
                f"Repository path {self.repo_path} does not exist as a file or a directory; nothing was indexed"
            )

    def _reset_common_run_state(self) -> None:
        """Reset per-run transient caches and flags shared by run() and reingest()."""
        self._go_engine_files = None
        self._js_ts_engine_walk = None
        self._js_ts_walk_hashes = None
        self.js_ts_engine_files = None
        self._js_ts_engine_rows = ()
        self.python_engine_index = None
        self._python_engine_walk = None
        self._js_resolution_rules_refreshed = False
        self._pending_js_config_hashes = None
        self._pending_python_layout = None
        self._go_engine_index = None
        self._go_engine_calls = None
        self._js_ts_engine_calls = None
        self._forget_go_rows()
        self._forget_js_ts_rows()
        self._forget_python_rows()
        self._start_source_capture()
        self._unreadable_for_retry.clear()
        self._previous_call_failures.clear()
        self._go_types_degraded = ()
        self._go_index_unreadable = frozenset()
        self._engine_read_apart = False
        self._go_engine_digests = {}
        self._python_read_by_engine = self._python_engine_ready()
        self._clear_python_inference_caches()
        self._missing_grammar_files.clear()
        self.ast_grep_tier.reset_unparsed()
        self._registered_projects = None
        self._registry_unread = False
        self._exposes_cleanup_skipped = False
        self._exposes_cleanup_unrecorded = False
        self._exposes_map_kept = False
        self._prune_settled = False

    def _emit_progress(
        self,
        phase: IndexingPhase,
        *,
        files_processed: int | None = None,
        files_total: int | None = None,
        items_processed: int | None = None,
        items_total: int | None = None,
        detail: str | None = None,
    ) -> None:
        if files_processed is not None or files_total is not None:
            self._last_files_processed = files_processed
            self._last_files_total = files_total
        if self._progress_callback is None:
            return
        event = IndexingProgressEvent(
            phase=phase,
            elapsed_seconds=max(0.0, time.monotonic() - self._run_started_at),
            files_processed=files_processed,
            files_total=files_total,
            items_processed=items_processed,
            items_total=items_total,
            nodes_created=self._go_rows.nodes_emitted,
            relationships_created=self._go_rows.relationships_emitted,
            detail=detail,
        )
        try:
            self._progress_callback(event)
        except Exception as exc:
            logger.debug("Ignoring indexing progress callback error: {err}", err=exc)

    @holds_sync_lock(require=_require_repo_dir)
    @engine_frame.one_run
    @collects_less_often
    def run(self, force: bool = False) -> None:
        """Ingest the repository; ``force`` rebuilds instead of updating incrementally.

        Raises `FileNotFoundError` when `self.repo_path` -- the target
        directory, or the project root of a single-file target -- is not a
        directory. The constructor recognises a single-file target only
        while the file exists, so a deleted or mistyped path fell through as
        a directory run rooted at a non-directory: the walk yielded nothing
        and the run reported success having indexed nothing (issue #1651).
        Raising here rather than in the constructor keeps construction cheap
        and side-effect free for callers that never run. A single-file
        target deleted AFTER construction passes this check (its root
        exists) and is a separate decision (#1737). `holds_sync_lock` runs
        the check (`_require_repo_dir`) before it opens the lock, so the
        missing path is what the caller is told about.

        Raises `SyncInProgressError`, before anything is written, while
        another writer holds the checkout's sync lock, which
        `holds_sync_lock` takes around the whole run (issue #2441),
        `UnsafeSyncLockError` when that lock file is a symbolic link, and
        `SyncLockUnavailableError` when it is there but cannot be opened
        even read-only. The lock lives in the checkout's state directory;
        when there is none and CGR_HOME cannot be written to create it, the
        run goes ahead without it, after a warning.

        `committed` turns True once the run has nothing left that could leave
        the graph partial: at the commit point, or on the in-sync fast path.
        A Ctrl+C can land after that and before the return (#2442), so where
        the interrupt surfaced does not say whether the graph is whole.
        """
        # First, so an interrupt anywhere below reads this run's answer, not
        # a reused updater's previous one.
        self.committed = False
        self._go_rows.reset_counts()
        self._run_started_at = time.monotonic()
        self._last_files_processed = None
        self._last_files_total = None
        self._emit_progress(IndexingPhase.PREPARING)
        self._reset_common_run_state()
        self._clear_run_artifacts()
        # Reset per-run parse tracking so a reused updater does not reprocess
        # a previous run's files in Pass 3.
        self._parsed_files.clear()
        self._js_ts_claim_scope = None
        # Per-run for the same reason: the set records what THIS run parsed,
        # so a reused updater must not treat a previous run's interfaces as
        # unflushed writes that rehydration has to preserve.
        self.factory.definition_processor.cpp_interfaces_parsed_this_run.clear()
        self.factory.definition_processor.unparsable_manifests.clear()
        self.factory.definition_processor.parsed_build_files.clear()
        # Per-run for the same reason: set on the in-sync early return below
        # and previously cleared only in `__init__`, so a reused instance kept
        # reporting a previous run's skip. `cli.py` reads it to decide what to
        # report, so a stale True describes a run that did real work as
        # already in sync (#1620).
        self.skipped_because_in_sync = False
        # Read before the write below replaces it: the root the graph's
        # project was last indexed from decides whether this repo's cache
        # still describes it (#2411).
        previous_root = self._previous_project_root(force)
        self._embeddings_interrupted = False
        # Before the write below as well: it creates the Project whose
        # absence shows that the graph was wiped.
        self._discard_trace_edges_of_a_lost_graph()
        self._ensure_project_node()
        logger.info("Ensuring Project: {name}", name=self.project_name)

        # Reset BEFORE the discard below, which is what SETS it (issue #1647).
        self._cache_discarded_in_memory = False
        self._parser_changed = False
        self._hashes_of_last_parse = {}
        self._note_places = []
        self._reconcile_cache_before_run(force=force, previous_root=previous_root)

        # Discovery must precede the in-sync check: a build that appeared
        # since the cached run changes the eligible set, and the check walks
        # with the same unignore patterns the indexing pass will use.
        self._register_generated_sources()
        # Per-run, and reset here rather than in __init__: the memo answers
        # "did the set move since the last COMPLETED run", and this run writes
        # a new stamp at the end, so an instance used for a second run must
        # re-read rather than reuse an answer about the stamp its own previous
        # run replaced. Reset after _register_generated_sources so the answer
        # is always computed against the effective unignore set.
        self._exclusion_match = None
        self._cache_project_match = None
        self._graph_state_unknown = False
        # Per-run for the same reason (issue #1620's shape): a run that raised
        # between `_process_files` and the commit point leaves its cache
        # stashed on the instance. `_process_files` has exactly one raise, the
        # deferred first parse failure, and it sits AFTER the observed-at
        # stash and BEFORE the two cache stashes, so a raising run leaves
        # `_pending_cache_observed_at` set and the other two None; `run`
        # returns only at the in-sync fast path below, above the commit
        # point. This reset is what makes that leftover harmless on a reused
        # instance, and the first early `return` added to either function
        # is covered by it too.
        self._pending_hash_cache = None
        self._pending_dir_mtimes = None
        self._pending_cache_observed_at = None
        self._pending_parser_fingerprint = None
        self._pending_flow_state = None
        self._had_prior_hash_cache = False
        self._python_flow_rebuilt_this_run = False
        self._flow_unreadable_py = False
        self._flow_call_sites_this_run = {}
        self._flow_reparsed_files = []
        self._captured_trace_edges = []
        self._trace_gone_paths = frozenset()
        # Before the in-sync check, which a retry still owed refuses.
        self._read_go_types_owed()
        if not force and self._is_already_in_sync():
            self._finish_in_sync_run()
            self._retire_legacy_dotted_project()
            self._emit_progress(IndexingPhase.COMPLETED, detail="already in sync")
            return

        # Cleared only when a REAL indexing run begins: an in-sync no-op above
        # must keep the last run's ownership map, which a later watch-event
        # prefix sweep still reads (issue #1025 review).
        self.function_registry.clear_sources()

        logger.info(ls.PASS_1_STRUCTURE)
        self._emit_progress(IndexingPhase.STRUCTURE)
        # Read BEFORE Pass 1: identify_structure emits this run's Package
        # nodes, so a read after it could not tell a new package from an old
        # one (issue #1570).
        self._packages_before_run = None if force else self._package_paths()
        structure = self.factory.structure_processor.identify_structure()
        logger.info(
            f"Identified {structure.packages} packages and {structure.folders} folders"
        )

        # Cleared here, not only in _run_cpp_frontend: in HYBRID that method
        # runs AFTER Pass 2, so its reset is too late for a REUSED updater
        # whose previous run was LIBCLANG. _process_files consumes this set to
        # skip files, and a stale entry makes it skip a file whose Module
        # subtree was just deleted -- leaving only a generic File node that the
        # later hybrid pass cannot repair, because it never produced the
        # tree-sitter definitions to restore.
        self._cpp_frontend_covered = frozenset()

        self._emit_progress(IndexingPhase.FRONTENDS)
        # LIBCLANG must run before Pass 2: _process_files consumes the
        # covered-file set to skip those files.
        if settings.CPP_FRONTEND != cs.CppFrontend.HYBRID:
            self._run_cpp_frontend()
        self._run_emitting_frontends(FrontendPhase.BEFORE_DEFINITIONS)

        # The C# Roslyn frontend must run before Pass 2: it produces a
        # base-classification oracle that split_csharp_bases consults while
        # ingesting each type's INHERITS/IMPLEMENTS edges during Pass 2.
        self._run_csharp_frontend()
        # Go facts are read at Pass 3 and the name-alias target index is filled
        # during Pass 2, so loading them here (before Pass 2) is correct.
        self._run_go_frontend()

        logger.info(ls.PASS_2_FILES)
        try:
            self._process_files(force=force)
            self._log_generated_modules()
            self._mark_run_go_types_degraded_for_retry()
            # Before the partial join on an incremental run: rebuild the type
            # locations for unchanged .cs files so a partial part living in one
            # still joins its group (issue #1229). Pass-2 entries for re-parsed
            # files are already present and take precedence. A cacheless full build
            # (force=False but _is_full_build) already re-parsed every file, so the
            # project-wide query would be wasted work -- skip it.
            if not force and not self._is_full_build:
                self._rehydrate_csharp_type_locations()
                self._rehydrate_function_locations()

            # Partial groups join AFTER Pass 2: the Roslyn declaration
            # locations resolve against the Class qns Pass 2 just registered.
            self._join_csharp_partials()

            # The Jedi Python frontend runs AFTER Pass 2 (its facts join Pass 3
            # calls against the function_locations Pass 2 just filled) and needs
            # the parsed-file list, which Pass 2 produced (issue #1183).
            self._run_python_frontend()

            # Same posture for Java (issue #1181): the facts resolve against the
            # method name-token locations Pass 2 registered.
            self._run_java_frontend()

            # Before known_module_paths is built from the map: the seed pass only
            # ever adds, so a reused updater carries qns whose Module another
            # writer has since deleted.
            #
            # A forced run prunes too. It re-parses every file but does NOT clear
            # the map, so on a reused updater a qn whose Module and file are both
            # gone survives a full rebuild -- measured, and the reason this is not
            # gated on `not force`. Nothing this run parsed can be dropped
            # (`_parsed_files` exempts it) and an unreadable or empty read is
            # already a no-op, so the first full build of an empty graph is
            # unaffected.
            self._prune_stale_seeded_module_qns()

            known_module_paths = self._resolve_deferred_definitions(
                rehydrate=not force, carried=self._pending_inbound_edges
            )
            self._write_project_index(known_module_paths)
        finally:
            # After the deferred stages, as `_reingest_resolve` does, so an
            # edge into a re-parsed Go receiver method finds it registered
            # (#3270). In `finally`, with Pass 2 inside the `try`: a run
            # stopped by a failing file, by the cache stash that closes Pass 2
            # or by a later stage cannot capture these edges again, since
            # their targets' subtrees are already gone, so it restores them
            # on the way out, Go receiver methods included.
            self._restore_pending_inbound_edges()
            self._go_engine_files = None
            self._go_engine_index = None
            self._go_engine_parts = None
        self._emit_deferred_type_edges()

        logger.info(
            "\n--- Found {count} functions/methods in codebase ---",
            count=len(self.function_registry),
        )
        # The resolver memoises name -> qn answers and module languages
        # across files; on a reused updater (any caller that holds one across
        # `run()` calls, as the tests do) those answers can name definitions
        # this run deleted or renamed, so every run starts Pass 3 with empty
        # caches, as the watcher's per-event pass already does (issue #1575).
        self.factory.call_processor.reset_resolution_caches()
        # A run that re-parses every file re-walks every file, so the
        # callable-flow records start empty: a reused updater's records for a
        # file deleted since would otherwise keep emitting its call sites'
        # edges. An incremental run keeps them, since finalize still needs the
        # seeds of files it does not re-walk.
        if self._is_full_build:
            self.factory.call_processor.reset_callable_flow()
        logger.info(ls.PASS_3_CALLS)
        self.factory.import_processor.recover_unparsed_csharp_state(known_module_paths)
        self._process_function_calls()

        # IMPORTS flush AFTER Pass 3: a C# namespace import lands on the
        # modules the file actually resolved entities from, and those
        # resolutions are recorded during call processing (issue #1347).
        imports_emitted = self.factory.import_processor.flush_deferred_import_edges(
            known_module_paths
        )
        if imports_emitted:
            logger.info("Emitted {} verified IMPORTS edges", imports_emitted)

        # LINQ query-operator edges join AFTER Pass 3 with the complete
        # function-location registry (both ends must be registered nodes).
        self._emit_csharp_query_calls()
        self._emit_scala_query_calls()
        self._write_unresolved_references()

        self._emit_progress(
            IndexingPhase.FINALIZING,
            files_processed=self._last_files_processed,
            files_total=self._last_files_total,
        )
        self.factory.definition_processor.process_all_method_overrides(
            self._csharp_type_scopes, self.known_module_paths()
        )

        # Deferred endpoint emission: every module is parsed now, so router
        # mount prefixes (possibly cross-module) can resolve (issue #877).
        self._emit_pending_endpoints()

        # Call-registered routes (Express, net/http, echo, gin) become
        # endpoints too, so JS and Go servers are linkable (issue #886).
        self._emit_route_call_endpoints()
        self._record_exposes_cleanup(cleared_by_this_run=True)

        # ast-grep findings post-pass (opt-in FINDINGS group). Links to the
        # Modules the definition pass already emitted, and to those the
        # ast-grep tier did, so no dangling edges.
        self.finding_analyzer.analyze(self._analysable_modules())

        self._warn_missing_grammars()
        # Once per sync, after every file was seen: files the ast-grep tier
        # would parse but could not, for want of its extra (issue #2634).
        self.ast_grep_tier.warn_unparsed()
        self._flush_analysis_results()
        # After that flush: the carry reads the static edges Pass 3 just
        # wrote to decide which observations confirm one (issue #2429).
        self._carry_trace_edges(self._captured_trace_edges, self._trace_gone_paths)
        self._captured_trace_edges = []

        resolved = self._link_endpoint_resources()
        self._refresh_source_facts(force=force)
        self._refresh_deployment(resolved, force=force)

        self._prune_orphan_nodes()
        self._reanchor_glosses()
        self._stamp_complete_capture_if_migrated()
        # The prune issues its own deletes and has no flush of its own, so the
        # flush above cannot cover them (issue #1645). Without this they are
        # still queued when the caches commit below, and a run that stops in
        # between tells its successor the tree was reconciled while the
        # deletes never became durable: the successor takes the in-sync fast
        # path, never re-issues them, and the orphan survives until a full
        # rebuild. Same invariant as #1615, on the writes that pass fixed.
        self.ingestor.flush_all()
        # A complete prune settles an owed one only once its deletes are
        # durable: cleared before this flush, a failed flush would leave the
        # orphan AND an unmarked tree the next run skips (CodeRabbit, #2125).
        self._settle_prune_marker()

        self._generate_semantic_embeddings()
        self._prepare_pending_flow_state()

        # Nothing parses a file of this run any more.
        self._python_sources = {}
        self._retry_unread_js_configs()
        self._emit_progress(
            IndexingPhase.COMMITTING,
            files_processed=self._last_files_processed,
            files_total=self._last_files_total,
        )
        self._commit_run_state()
        if self._embeddings_interrupted:
            raise ex.EmbeddingsInterrupted
        self._retire_legacy_dotted_project()
        self._emit_progress(
            IndexingPhase.COMPLETED,
            files_processed=self._last_files_processed,
            files_total=self._last_files_total,
        )

    def _clear_run_artifacts(self) -> None:
        if self.handoff_dir is not None:
            clear_handoffs(self.handoff_dir)
        # Per-run as well: an in-sync run walks no calls, and must not report
        # a previous run's failures as its own.
        if self.factory._call_processor is not None:
            self.factory._call_processor.failed_call_files.clear()

    def _reconcile_cache_before_run(
        self, *, force: bool, previous_root: str | None
    ) -> None:
        if not force and self._single_file is None:
            self._drop_cache_if_graph_lost(previous_root)
            self._reparse_all_if_parser_changed()

    def _flush_analysis_results(self) -> None:
        logger.info("\n--- Analysis complete. Flushing all data to database... ---")
        # A snapshot joins its own buffered rows. Publish it only once the
        # post-pass links are complete, at the final flush.
        if not isinstance(self.ingestor, ProtobufFileIngestor):
            self.ingestor.flush_all()

    def _previous_project_root(self, force: bool) -> str | None:
        """The root the graph's project was last indexed from, on a run that
        may keep this repository's hash cache: not a forced or single-file
        run, nor one with no cache to keep."""
        if (
            force
            or self._single_file is not None
            or not (self.state_dir / cs.HASH_CACHE_FILENAME).is_file()
        ):
            return None
        return self._stored_project_root()

    def _failed_call_keys(self) -> list[str]:
        return [
            path.relative_to(self.repo_path).as_posix()
            for path in self.call_pass_failures
            if path.is_relative_to(self.repo_path)
        ]

    def _record_sync_time(self, files: FileHashCache | None = None) -> None:
        """Stamp the Project with when this sync completed (issue #2444).

        Every whole-project sync commits in `_commit_run_state` or
        `_finish_in_sync_run`, the CLI's, MCP's and the watcher's alike, and
        stamps there, so `cgr status` reads the time from the graph it
        reports on instead of a log that outlived deleted projects and mixed
        in other graphs'. Part of the commit, so a Ctrl+C that lands after it
        still finds the sync recorded (#2442). A single-file run brings one
        file up to date, not the project, and a write-only sink has no graph
        to stamp. Best effort: the sync is complete and durable by now.
        """
        if self._single_file is not None or not isinstance(
            self.ingestor, QueryProtocol
        ):
            return
        try:
            self.ingestor.execute_write(
                cq.CYPHER_RECORD_PROJECT_SYNC,
                {
                    cs.KEY_PROJECT_NAME: self.project_name,
                    cs.KEY_LAST_SYNCED_AT: datetime.now(UTC).isoformat(),
                    # Only a complete file list can establish that the last
                    # Python file is gone. A no-op sync has no such list.
                    cs.KEY_CLEAR_PYTHON_FRONTEND: files is not None
                    and not any(path.endswith(cs.PY_EXTENSIONS) for path in files),
                    # Unchanged Python files keep their previous frontend.
                    cs.KEY_PYTHON_FRONTEND: self.python_frontend.value
                    if any(
                        lang == cs.SupportedLanguage.PYTHON
                        for _, lang in self._parsed_files
                    )
                    else None,
                    cs.KEY_CALL_PASS_FAILURES: self._failed_call_keys() or None,
                },
            )
        except Exception as exc:
            logger.warning(
                f"The sync of {self.project_name} completed, but its sync time could not be recorded in the graph: {exc}. The next sync records it."
            )

    def _clear_python_inference_caches(self) -> None:
        py_engine = self.factory.type_inference._python_type_inference
        if py_engine is not None:
            py_engine._available_classes_cache.clear()
            py_engine._answers.clear()
            py_engine._definition_indexes.clear()
            py_engine._enum_members.clear()
        clear_scope_facts()

    def _finish_in_sync_run(self) -> None:
        logger.info(
            "Knowledge graph already in sync (hash cache matches every file). Skipping passes."
        )
        self.skipped_because_in_sync = True
        # The re-anchor runs here too: a run whose re-anchor failed still
        # published its cache, so the next unchanged run takes this path,
        # and "re-attached by the next run" (the re-anchor's own contract)
        # would otherwise be false for exactly the run that needs it. Two
        # statements, no-ops when every note is attached (issue #1808).
        self._reanchor_glosses()
        self.ingestor.flush_all()
        # Clears nothing, but replaces a record that could not be read, which
        # would otherwise be warned of on every run that finds the graph in sync.
        self._settle_go_types_owed()
        if self._single_file is None and not self._graph_state_unknown:
            self._stamp_exclusion_state(only_if_changed=True)
        self._record_sync_time()
        # Nothing to save on this path, and nothing left half-written.
        self.committed = True

    def _publish_pending_hash_cache(self, observed_at: float | None) -> bool:
        if self._pending_hash_cache is None:
            return True
        # The file parsed, but some CALLS are missing. Retry even when
        # its bytes are unchanged so a second strict sync cannot pass
        # merely because it found the first run's cache (#3173).
        cache_path, new_hashes = self._pending_hash_cache
        waiting = self._settle_call_failures(new_hashes)
        # A single-file run answers for its own file alone.
        if self._single_file is None:
            self.factory.call_processor.failed_call_files.update(
                self.repo_path / key for key in waiting
            )
        self._mark_for_retry(self._failed_call_keys())
        self._pending_hash_cache = None
        # A single-file run may UPDATE an existing cache but must never
        # CREATE one, for the same reason it does not record the
        # exclusion state below: it walked one file and cannot describe
        # a directory's contents.
        #
        # Creating one is actively harmful since #1775, because the
        # cache is what marks a project root. A cache created under
        # `pkg/` by a run targeting `pkg/module_a.py` makes every later
        # single-file run below `pkg/` root THERE, which preserves
        # exactly the misrooting #1775 removes. Measured in review: the
        # stray held all three sibling files, so it is indistinguishable
        # by content from a genuine project's cache and cannot be
        # filtered out after the fact -- it has to not be written.
        #
        # Updating an existing one stays correct: such a run is rooted
        # at the ancestor that owns that cache, so the entries it writes
        # are keyed against the same root every other run uses.
        if self._single_file is not None and not cache_path.is_file():
            logger.info(
                "Single-file run: not creating a hash cache at {path}, which would mark that directory as a project root.",
                path=cache_path,
            )
            return True
        if self._exposes_map_kept:
            # Neither the marker nor a dropped map owes the cleanup, so
            # the cache does: every file unconfirmed, none left out.
            return _publish_hash_cache(
                cache_path, _unconfirmed(new_hashes), observed_at
            )
        return _publish_hash_cache(cache_path, new_hashes, observed_at)

    def _settle_call_failures(self, hashes: FileHashCache) -> set[str]:
        """Record every file whose calls are missing, before the cache that
        has them read again; return those an earlier run left missing.

        An unreadable file had no opportunity to repair its missing calls. It
        stays recorded until a successful read or deletion, whether or not
        the graph took the earlier run's list.
        """
        path = self.state_dir / cs.CALL_FAILURES_STATE
        waiting = {
            key
            for key in self._previous_call_failures | call_failures.read(path)
            if hashes.get(key) == cs.HASH_CACHE_UNREADABLE
        }
        call_failures.write(path, waiting.union(self._failed_call_keys()))
        return waiting

    def _prepare_pending_flow_state(self) -> None:
        if self._single_file is not None and self._pending_hash_cache is None:
            return
        self._pending_flow_state = self._build_updated_flow_state(
            self._trace_gone_paths,
            is_full_build=self._is_full_build and self._single_file is None,
        )

    def _commit_sidecar_state_files(self) -> None:
        # The delombok state commits ONLY here, after every pass and the
        # graph flush succeeded: a run that dies mid-way must not convince
        # its successor that the overlay-affected files were reprocessed.
        # Single-file runs never commit it.
        if self._delombok_state_changed and self._single_file is None:
            _save_delombok_state(
                self.state_dir / cs.DELOMBOK_STATE_FILENAME,
                self._delombok_state_candidate,
            )
        if self._pending_js_config_hashes is not None and self._single_file is None:
            self._persist_js_excluded_config_hashes(self._pending_js_config_hashes)
            self._pending_js_config_hashes = None
        self._keep_python_layout()

        self._commit_pending_flow_state()

        # The parser fingerprint commits here too, for the same reason
        # (issue #1634). `_reparse_all_if_parser_changed` compares the stored stamp
        # with the current fingerprint to tell the user the graph was built by
        # different parser code; a stamp written inside `_process_files`, before
        # the flushes above, survived a full build that died in between and
        # claimed this parser's edges were in a graph that held none of them,
        # so the very run that failed was the one the warning stayed silent
        # for. Set by a full build or a parser-changed re-index
        # (`_process_files`), so ordinary incremental runs keep the stale
        # stamp and the warning with it.
        if self._pending_parser_fingerprint is not None:
            _save_parser_fingerprint(
                self.state_dir / cs.PARSER_FINGERPRINT_FILENAME,
                self._pending_parser_fingerprint,
            )
            self._pending_parser_fingerprint = None

    def _commit_pending_flow_state(self) -> None:
        if self._pending_flow_state is None:
            return
        is_whole_full = self._is_full_build and self._single_file is None
        cacheless_full = is_whole_full and not self._had_prior_hash_cache
        try:
            self._persist_flow_state(
                self._pending_flow_state, force_write=is_whole_full
            )
        except OSError as exc:
            if not cacheless_full:
                raise
            # A cacheless full build on an unwritable CGR_HOME is explicitly
            # supported (`checkout_state.py`): warn and complete without
            # publishing an incremental baseline (CodeRabbit, PR #3900).
            logger.warning(
                "Failed to save callable-flow state for {}; withholding hash cache: {}",
                self.project_name,
                exc,
            )
            with suppress(OSError):
                (self.state_dir / cs.HASH_CACHE_FILENAME).unlink(missing_ok=True)
            with suppress(OSError):
                (self.state_dir / cs.DIR_MTIMES_FILENAME).unlink(missing_ok=True)
            self._pending_hash_cache = None
            self._pending_dir_mtimes = None
            return
        self._pending_flow_state = None

    def _commit_run_state(self) -> None:
        self._commit_sidecar_state_files()

        # Same commit point, for the same reason. The module deletions a newly
        # excluded file triggers are execute_write calls that only become
        # durable at the flush above; stamping back in _process_files would let
        # a run that died in between tell its successor the exclusion was
        # already reconciled, and the successor would fast-path over a subtree
        # still in the graph. Deferring the stamp buys only that: the successor
        # RUNS. It does not on its own make the successor delete anything:
        # the cache commits below, after this flush (issue #1615), so a run
        # that died earlier leaves no cache at all and its successor re-hashes
        # from scratch. What names a file whose exclusion predates the cache
        # is the graph-backed reconciliation in _process_files, which the
        # changed exclusion set turns on; the two are needed together.
        # Recorded on EVERY completed project run, not full builds only: an
        # incremental run that narrowed the set must record it, or the next run
        # reads that run's own result as a change. A single-file run walks one
        # file and cannot speak for the project's exclusion set.
        # Committed here, not in `_process_files` (issue #1615), so a run that
        # dies before the flush leaves a cache that still names the deleted
        # file and its successor re-issues the delete. Deliberately NOT inside
        # the single-file guard below: a single-file run writes the cache today
        # and must keep doing so. Written even when `_graph_state_unknown` is
        # set, because the cache only claims which files were parsed at which
        # hashes, which stays true; the withheld exclusion stamp is what tells
        # the next run that deletions were not reconciled, and that alone both
        # fails the sync check and turns graph-backed reconciliation on.
        observed_at = self._pending_cache_observed_at
        # Hash cache FIRST, directory mtimes LAST, because a stop between the
        # two leaves a mismatched pair that is only detected in one direction.
        # `_is_already_in_sync` iterates the entries the map RECORDS, so it
        # never reaches a directory the map has no entry for. What catches an
        # addition is the recorded entry for the directory that DIRECTLY
        # CONTAINS it, whose stored mtime no longer matches disk: that sends
        # the frame's change detection into it to find the new child. For a new
        # subdirectory that containing entry is the parent; for a file added
        # to a directory already in the map it is that directory's own entry,
        # and the parent contributes nothing. Measured both shapes by
        # refreshing one entry at a time: refreshing the containing entry
        # alone hides the addition, refreshing any other leaves it visible.
        # Checked on all three shapes: a new subdirectory, a file added to a
        # directory already recorded, and a file added at the repo root.
        # A stale map holds every entry's old mtime, so the addition surfaces
        # either way. A FRESH map records them all as current, nothing is
        # compared, and the file loop only walks keys the hash cache already
        # names, so a file added in the gap is never indexed. Publishing the
        # hash cache first leaves the harmless window.
        # A failed publish leaves the PREVIOUS hash cache on disk, so advancing
        # the map anyway would build exactly the fresh-map/stale-cache pair the
        # ordering above exists to avoid: nothing would be compared, and a file
        # added during the run would never be indexed. Withholding the map
        # keeps both artefacts one run behind, which only costs a rescan.
        new_hashes = self._pending_hash_cache[1] if self._pending_hash_cache else None
        hash_cache_published = self._publish_pending_hash_cache(observed_at)
        # The missing map is what owes an unrecorded EXPOSES cleanup.
        if (
            self._pending_dir_mtimes is not None
            and hash_cache_published
            and not self._exposes_cleanup_unrecorded
        ):
            _save_dir_mtimes(*self._pending_dir_mtimes)
        self._pending_dir_mtimes = None
        self._pending_cache_observed_at = None
        # Whether or not the hash cache published: the modules it cleared
        # were read again, with their type check, into the graph just
        # flushed, and those still owed were written when the run met them.
        self._settle_go_types_owed()

        if self._single_file is None:
            if self._graph_state_unknown:
                logger.warning(
                    "The graph could not be asked for its module paths, so newly excluded files may still be indexed; the exclusion set is not recorded and the next run will reconcile again."
                )
            else:
                self._stamp_exclusion_state()
        self._record_sync_time(new_hashes)
        # Last, so an interrupt anywhere above still reads as a partial run.
        if self._is_full_build:
            self._settings_read_error = None
        self.committed = True

    def _stamp_exclusion_state(self, *, only_if_changed: bool = False) -> None:
        """Record this run's scope as the last run's and as this project's own.

        `only_if_changed` serves the in-sync fast path, which reconciles
        nothing and so has no scope to change, but may still carry a
        different `named` provenance than the stamp (a derived name first
        indexed unnamed, then synced with --project-name), or run on a stamp
        written before the per-project map existed. Rewriting then keeps
        `cgr check` reading the right owner; rewriting an identical stamp
        would only churn the file (CodeRabbit, PR #2251).
        """
        path = self.state_dir / cs.EXCLUSION_STATE_FILENAME
        state = _exclusion_state(
            self.exclude_paths,
            self.unignore_paths,
            self.project_name,
            named=self.project_named,
        )
        if only_if_changed:
            # The loaders drop an empty `named`, so compare in that shape.
            expected = {k: v for k, v in state.items() if k != "named" or v}
            if (
                _load_exclusion_state(path) == expected
                and _load_project_stamps(path).get(self.project_name) == expected
            ):
                return
        _save_exclusion_state(path, state)

    def _emit_pending_endpoints(self, only: set[str] | None = None) -> None:
        # `only` (a scoped re-ingest, issue #1524) limits the AST loads to
        # those modules plus the router modules their mounts need; the
        # mount-prefix registry is still built from every Python module the
        # graph knows, but through the disk-backed cache only for the
        # scoped set.
        if not self.capture.rel_enabled(cs.RelationshipType.EXPOSES):
            return
        dp = self.factory.definition_processor
        known_files, inventory_complete = self._python_module_files_checked()
        if only is None:
            module_files = known_files
            module_asts = self._python_module_asts(module_files)
        else:
            # The router modules a mounting module's mounts need are the
            # ones it imports, transitively (a mount chain main -> api ->
            # routes needs all three); they load through the cache, and
            # their handlers rehydrate below so a mount-prefix edit
            # re-emits them.
            module_files, module_asts = self._scoped_module_closure(only, known_files)
        entries = list(dp.pending_endpoints)
        # A mount-only incremental change re-parses just the mounting module;
        # the unchanged handlers must still re-emit under the new prefix, so
        # they come back from the graph. A full build queued them all already.
        if not self._is_full_build:
            entries.extend(
                self._rehydrated_endpoint_entries(
                    entries, only, known_files, module_asts
                )
            )
        django = self._django_routes(
            known_files, module_asts, only, inventory_complete=inventory_complete
        )
        if not entries and not django:
            return
        self._drop_stale_handler_exposes(
            [qn for _label, qn, _decorators, _module in entries]
        )
        registry = build_router_registry(
            module_asts, _package_modules({**known_files, **module_files})
        )
        for label, qn, decorators, module_qn in entries:
            # Test modules stay in the stale-EXPOSES drop above (so a
            # legacy graph sheds their endpoints) but emit nothing: a route
            # spun up inside a test is not a production endpoint (#910).
            # Rehydrated handlers live in graph-backed modules absent from
            # the re-parse map, so the merged python-files map goes first.
            if self._is_test_module(
                module_files.get(module_qn or "")
                or dp.module_qn_to_file_path.get(module_qn or "")
            ):
                continue
            emit_endpoints(
                self._sink,
                label,
                qn,
                decorators,
                module_qn=module_qn,
                prefix_resolver=registry.mount_prefixes,
            )
        for endpoint in django:
            _emit_endpoint(
                self._sink,
                endpoint.label,
                endpoint.handler,
                endpoint.identity,
                origin=django_routes.ORIGIN,
            )
        dp.pending_endpoints.clear()

    def _previous_django_handlers(self) -> tuple[list[str], bool]:
        if not isinstance(self.ingestor, QueryProtocol):
            return [], True
        try:
            rows = self.ingestor.fetch_all(
                django_routes.CYPHER_PREVIOUS,
                {cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT},
            )
        except Exception:
            self._exposes_cleanup_skipped = True
            return [], False
        return (
            [
                qn
                for row in self._owned_rows(rows, cs.KEY_QUALIFIED_NAME)
                if isinstance(qn := row.get(cs.KEY_QUALIFIED_NAME), str)
            ],
            True,
        )

    def _should_skip_django_scan(
        self,
        known: Mapping[str, Path],
        loaded: Mapping[str, Node],
        previous: list[str],
        previous_ok: bool,
    ) -> bool:
        if previous or not previous_ok:
            return False
        has_candidate, unreadable = self._has_django_candidate(known, loaded)
        if unreadable:
            self._mark_unreadable_for_retry(unreadable)
            self._exposes_cleanup_skipped = True
        return not has_candidate

    def _load_django_asts(
        self,
        known: Mapping[str, Path],
        loaded: Mapping[str, Node],
        only: set[str] | None,
    ) -> tuple[dict[str, Node], list[str]]:
        asts = dict(loaded)
        if only is not None:
            asts.update(
                self._python_module_asts(
                    {qn: p for qn, p in known.items() if qn not in asts}
                )
            )
        unreadable_sources = self._unreadable_python_keys(known, asts)
        if unreadable_sources:
            self._mark_unreadable_for_retry(unreadable_sources)
            self._exposes_cleanup_skipped = True
        return asts, unreadable_sources

    def _django_routes(
        self,
        known: Mapping[str, Path],
        loaded: Mapping[str, Node],
        only: set[str] | None,
        *,
        inventory_complete: bool = True,
    ) -> list[django_routes.Endpoint]:
        # An include may refer to another URLconf by a string, with no
        # Python import to follow. A prefix edit moves every view below it.
        previous, previous_ok = self._previous_django_handlers()
        if only is not None and not inventory_complete:
            self._exposes_cleanup_skipped = True
            return []
        if only is not None and self._should_skip_django_scan(
            known, loaded, previous, previous_ok
        ):
            return []
        asts, unreadable_sources = self._load_django_asts(known, loaded, only)
        found = django_routes.collect_checked(
            {
                qn: root
                for qn, root in asts.items()
                if not self._is_test_module(known.get(qn))
            },
            _package_modules(known),
        )
        can_cleanup = found.complete and inventory_complete and not unreadable_sources
        if not can_cleanup:
            self._exposes_cleanup_skipped = True
        # A module that does not parse keeps its routes too, but owes no run a
        # cleanup: the edit that mends it scans them all again.
        if previous and can_cleanup and found.parsed:
            self._drop_stale_exposes(django_routes.CYPHER_DROP, {"qns": previous})
        return found.endpoints

    def _rel_key_for_path(self, path: Path) -> str | None:
        try:
            return path.relative_to(self.repo_path).as_posix()
        except ValueError:
            return None

    @staticmethod
    def _path_present_on_disk(path: Path) -> bool:
        return not _vanished(path)

    def _unreadable_python_keys(
        self, known: Mapping[str, Path], asts: Mapping[str, Node]
    ) -> list[str]:
        keys: list[str] = []
        for qn, path in known.items():
            if qn in asts or self._is_test_module(path):
                continue
            if self._path_present_on_disk(path) and (
                rel := self._rel_key_for_path(path)
            ):
                keys.append(rel)
        return sorted(keys)

    def _check_django_candidate_file(self, path: Path, unreadable: list[str]) -> bool:
        if (entry := self.ast_cache.cache.get(path)) is not None:
            return django_routes.candidate(entry[0])
        raw = _read_bytes_or_none(path, root=self.repo_path)
        if raw is not None:
            return django_routes.has_candidate_bytes(raw)
        if self._path_present_on_disk(path) and (rel := self._rel_key_for_path(path)):
            unreadable.append(rel)
        return False

    def _has_django_candidate(
        self, known: Mapping[str, Path], loaded: Mapping[str, Node]
    ) -> tuple[bool, list[str]]:
        if any(django_routes.candidate(root) for root in loaded.values()):
            return True, []
        unreadable: list[str] = []
        for qn, path in known.items():
            if qn in loaded or self._is_test_module(path):
                continue
            if self._check_django_candidate_file(path, unreadable):
                return True, unreadable
        return False, sorted(unreadable)

    def _scoped_module_closure(
        self, only: set[str], known: Mapping[str, Path]
    ) -> tuple[dict[str, Path], dict[str, Node]]:
        # `only` plus every known module reachable through their imports,
        # resolved from the ASTs the way the router registry resolves them.
        files: dict[str, Path] = {}
        asts: dict[str, Node] = {}
        pending = [qn for qn in only if qn in known]
        module_qns = set(known)
        while pending:
            qn = pending.pop()
            if qn in files:
                continue
            files[qn] = known[qn]
            loaded = self._python_module_asts({qn: known[qn]})
            if qn not in loaded:
                continue
            asts[qn] = loaded[qn]
            pending.extend(
                target
                for target in imported_module_qns(
                    qn,
                    loaded[qn],
                    module_qns,
                    is_package=known[qn].name in cs.PY_PACKAGE_INIT_FILES,
                )
                if target not in files
            )
        return files, asts

    def _drop_stale_handler_exposes(self, handler_qns: list[str]) -> None:
        # Re-emitted handlers drop their previous EXPOSES first, so a
        # template that changed prefix loses its stale anchor and the orphan
        # cleanup prunes the outdated endpoint node.
        self._drop_stale_exposes(CYPHER_DELETE_HANDLER_EXPOSES, {"qns": handler_qns})

    def _drop_stale_exposes(self, query: str, params: PropertyParams) -> None:
        if not isinstance(self.ingestor, QueryProtocol):
            return
        # With the registry unread, ownership degrades to the prefix rule and
        # `svc.v2`'s handlers can pass as `svc`'s (a seeded module map can hold
        # a sibling project's modules the same way), so no delete runs at all;
        # emission only MERGEs, and the next healthy run cleans up
        # (CodeRabbit, PR #2129).
        if self._registry_unread:
            self._exposes_cleanup_skipped = True
            return
        try:
            self.ingestor.execute_write(query, params)
        except Exception:
            # A delete that failed is owed exactly like one that was skipped.
            self._exposes_cleanup_skipped = True
            logger.debug("Stale EXPOSES cleanup unavailable; emission continues")

    def _record_prune_pending(self, pending: bool) -> None:
        """Owe a cut-short orphan prune to the next run, or mark it settled.

        Owing is written at once. Settling only notes that this run's prune
        was complete: the prune covers the whole project every time it runs,
        so it settles whatever an earlier run left, but not until its deletes
        are flushed (`_settle_prune_marker`).
        """
        self._prune_settled = not pending
        if not pending:
            return
        try:
            (self.state_dir / cs.PRUNE_PENDING_FILENAME).touch()
        except OSError:
            # Best effort, like the EXPOSES marker: a read-only tree must not
            # lose the run to a marker it could not write.
            logger.debug(ls.PRUNE_PENDING_NOT_UPDATED)

    def _settle_prune_marker(self) -> None:
        """Remove an owed-prune marker once a complete prune's deletes flush."""
        if not self._prune_settled:
            return
        self._prune_settled = False
        try:
            (self.state_dir / cs.PRUNE_PENDING_FILENAME).unlink(missing_ok=True)
        except OSError:
            logger.debug(ls.PRUNE_PENDING_NOT_UPDATED)

    def _record_exposes_cleanup(self, cleared_by_this_run: bool) -> None:
        """Owe a skipped EXPOSES cleanup to the next run, or settle it.

        A batch run's endpoint passes cover every module, so one that ran
        its cleanups settles whatever an earlier run owed; any run that
        skipped one leaves the marker for the next (issue #2193).
        """
        marker = self.state_dir / cs.EXPOSES_CLEANUP_PENDING_FILENAME
        if self._exposes_cleanup_skipped:
            try:
                marker.touch()
            except OSError as e:
                # A marker an earlier run left still owes the cleanup, even
                # when its mtime cannot be refreshed: only a missing one needs
                # the fallback, which costs the next run a full re-parse.
                if not marker.exists():
                    self._owe_exposes_cleanup_without_marker(marker, e)
            return
        # Only a run that could delete settles the debt. With EXPOSES capture
        # off both passes return before their cleanups, and a sink that cannot
        # query deletes nothing; settling there would let the next run take
        # the in-sync path past edges nobody removed.
        if not (cleared_by_this_run and self._can_clean_exposes()):
            return
        try:
            marker.unlink(missing_ok=True)
        except OSError:
            # A marker left in place only costs the next run a rescan.
            logger.debug("EXPOSES cleanup marker not updated")

    def _can_clean_exposes(self) -> bool:
        return self.capture.rel_enabled(cs.RelationshipType.EXPOSES) and isinstance(
            self.ingestor, QueryProtocol
        )

    def _owe_exposes_cleanup_without_marker(self, marker: Path, error: OSError) -> None:
        """Keep a skipped cleanup owed when its marker cannot be written.

        A run with no directory-mtime map cannot take the in-sync path, and
        nothing but that check reads the map, so dropping it costs the next
        run its shortcut and nothing else: it hashes as usual and its
        endpoint passes cover every module. The hash cache stays, because a
        single-file run finds its project root by it (Greptile, PR #3625).
        Dropped now rather than at the commit, so a run that stops before
        committing cannot leave the old map trusted either; the commit then
        writes none (`_commit_run_state`).
        """
        self._exposes_cleanup_unrecorded = True
        logger.warning(
            f"Could not record a skipped EXPOSES cleanup in {marker} ({error}). This run keeps no directory-mtime map instead, so the next run cannot treat the project as in sync and retries the cleanup."
        )
        snapshot = self.state_dir / cs.DIR_MTIMES_FILENAME
        try:
            snapshot.unlink(missing_ok=True)
        except OSError as e:
            self._exposes_map_kept = True
            logger.warning(
                f"Could not remove {snapshot} ({e}). The hash cache marks every file unconfirmed instead, so the next run re-parses the project and retries the cleanup. If the cache cannot be written either, that run may treat the project as in sync: delete the file by hand, or re-run once the path is writable."
            )

    def _emit_route_call_endpoints(
        self,
        only: set[str] | None = None,
        *,
        refresh_php: bool = False,
        prefetched_php_paths: list[tuple[str, Path]] | None = None,
    ) -> None:
        if not self.capture.rel_enabled(cs.RelationshipType.EXPOSES):
            return
        modules, php_complete = self._route_module_asts(
            only=only,
            refresh_php=refresh_php,
            prefetched_php_paths=prefetched_php_paths,
        )
        if not php_complete:
            self._exposes_cleanup_skipped = True
        if not modules:
            return
        # Cleanup keyed on every scanned module, BEFORE emission:
        # a module whose last route disappeared (or whose attribution moved)
        # still sheds its old EXPOSES edges even though it contributes no new
        # registrations. When PHP discovery or AST loading is incomplete, keep
        # existing PHP controller EXPOSES edges intact until the retry run.
        drop_modules = [
            qn
            for qn, (_root, lang, _path) in modules.items()
            if php_complete or lang != cs.SupportedLanguage.PHP
        ]
        if drop_modules:
            self._drop_stale_module_exposes(sorted(drop_modules))
        registrations = {
            module_qn: (
                collect_php_routes(
                    root,
                    path.relative_to(self.repo_path),
                    self.factory.call_processor._resolver,
                )
                if language == cs.SupportedLanguage.PHP
                else collect_route_registrations(root, language)
            )
            for module_qn, (root, language, path) in modules.items()
            # Kept in the cleanup above, skipped for emission (#910).
            if not self._is_test_module(path)
        }
        file_routes = FileRoutes(self.repo_path, self.parsers)
        for module_qn, routes in registrations.items():
            root, language, path = modules[module_qn]
            if language in cs.JS_TS_LANGUAGES:
                routes.extend(file_routes.registrations(path, root))
        inline = self._inline_route_handlers(registrations)
        for module_qn, module_registrations in registrations.items():
            for registration in module_registrations:
                label, source_qn = self._route_source(module_qn, registration, inline)
                identity = f"{registration.method} {registration.path}"
                _emit_endpoint(self._sink, label, source_qn, identity)

    def _inline_route_handlers(
        self, registrations: Mapping[str, list[RouteRegistration]]
    ) -> dict[FunctionSpanKey, tuple[cs.NodeLabel, str]]:
        # The node of every inline handler, keyed by where the function
        # starts (issue #2521): recorded by this run's definition pass, else
        # read back from the graph for a module this run did not parse. A
        # re-parsed module's old subtree is deleted before its parse, so the
        # graph never answers for it with a previous parse's node.
        found: dict[FunctionSpanKey, tuple[cs.NodeLabel, str]] = {}
        unrecorded: set[str] = set()
        for module_qn, module_registrations in registrations.items():
            for registration in module_registrations:
                if registration.handler_start is None:
                    continue
                row, col = registration.handler_start
                key = (module_qn, row + 1, col)
                if (source := self._recorded_function_at(key)) is not None:
                    found[key] = source
                else:
                    unrecorded.add(module_qn)
        if unrecorded:
            for key, source in self._graph_function_starts(unrecorded).items():
                found.setdefault(key, source)
        return found

    def _recorded_function_at(
        self, key: FunctionSpanKey
    ) -> tuple[cs.NodeLabel, str] | None:
        # The function this run's definition pass recorded starting at `key`.
        dp = self.factory.definition_processor
        location = dp.function_locations.get(key)
        if location is None:
            return None
        node_type = dp.function_registry.get(location.qualified_name)
        if node_type is None:
            return None
        return _route_label(node_type), location.qualified_name

    def _graph_function_starts(
        self, module_qns: set[str]
    ) -> dict[FunctionSpanKey, tuple[cs.NodeLabel, str]]:
        if not isinstance(self.ingestor, QueryProtocol):
            return {}
        try:
            rows = self.ingestor.fetch_all(
                CYPHER_MODULE_FUNCTION_STARTS, {"module_qns": sorted(module_qns)}
            )
        except Exception:
            # The next rung of the ladder still anchors the endpoint.
            logger.debug(
                "Could not read inline route handler positions from the graph; those routes are exposed by their registering function or module this run."
            )
            return {}
        out: dict[FunctionSpanKey, tuple[cs.NodeLabel, str]] = {}
        for row in rows:
            module_qn = row.get(cs.KEY_MODULE_QN)
            qn = row.get(cs.KEY_QUALIFIED_NAME)
            line = _persisted_int(row.get(cs.KEY_START_LINE))
            col = _persisted_int(row.get(cs.KEY_START_COL))
            if not (
                isinstance(module_qn, str)
                and isinstance(qn, str)
                and line is not None
                and col is not None
            ):
                continue
            label = (
                cs.NodeLabel.METHOD
                if row.get(cs.KEY_LABEL) == cs.NodeLabel.METHOD.value
                else cs.NodeLabel.FUNCTION
            )
            out[(module_qn, line, col)] = (label, qn)
        return out

    def _drop_stale_module_exposes(self, module_qns: list[str]) -> None:
        # Ownership is the DEFINES containment closure from each Module
        # node, so prefix-sharing sibling modules keep their endpoints.
        self._drop_stale_exposes(
            CYPHER_DELETE_MODULE_EXPOSES, {"module_qns": module_qns}
        )

    def _route_source(
        self,
        module_qn: str,
        registration: RouteRegistration,
        inline: Mapping[FunctionSpanKey, tuple[cs.NodeLabel, str]],
    ) -> tuple[cs.NodeLabel, str]:
        # Attribution ladder: the handler function (an inline one by where
        # it starts, a named one in the registering scope before the
        # module), else the registering call's enclosing function, else the
        # module, so the endpoint stays anchored and the trace lands at the
        # wiring site.
        if registration.handler_qn is not None:
            return cs.NodeLabel.METHOD, registration.handler_qn
        if registration.handler_start is not None:
            row, col = registration.handler_start
            source = inline.get((module_qn, row + 1, col))
            if source is not None:
                return source
        registry = self.factory.definition_processor.function_registry
        scope_qn = (
            f"{module_qn}{cs.SEPARATOR_DOT}{registration.scope}"
            if registration.scope
            else None
        )
        candidates = []
        if registration.handler_name:
            if scope_qn is not None:
                candidates.append(
                    f"{scope_qn}{cs.SEPARATOR_DOT}{registration.handler_name}"
                )
            candidates.append(
                f"{module_qn}{cs.SEPARATOR_DOT}{registration.handler_name}"
            )
        if scope_qn is not None:
            candidates.append(scope_qn)
        for qn in candidates:
            node_type = registry.get(qn)
            if node_type is not None:
                return _route_label(node_type), qn
        return cs.NodeLabel.MODULE, module_qn

    def _route_module_files(
        self,
        only: set[str] | None,
        *,
        refresh_php: bool,
        prefetched_php_paths: list[tuple[str, Path]] | None = None,
    ) -> tuple[dict[str, Path], bool]:
        dp = self.factory.definition_processor
        files: dict[str, Path] = dict(dp.module_qn_to_file_path)
        if only is None:
            graph_paths, ok = self._discover_graph_route_module_paths()
            for qn, path in graph_paths:
                files.setdefault(qn, path)
            return files, ok
        files = {qn: p for qn, p in files.items() if qn in only}
        if not refresh_php:
            return files, True
        # A removed registration can leave its EXPOSES on a controller
        # in another file. Rebuild the PHP set together, including
        # unchanged registrations pointing to the same controller.
        if prefetched_php_paths is not None:
            php_paths, ok = prefetched_php_paths, True
        else:
            php_paths, ok = self._discover_graph_route_module_paths(cs.PHP_EXTENSIONS)
        for qn, path in php_paths:
            files.setdefault(qn, path)
        return files, ok

    def _load_route_module_ast(
        self,
        path: Path,
        key: str,
        engine_read: Mapping[str, str | None],
        apart: list[str],
    ) -> tuple[Node, cs.SupportedLanguage] | None:
        if key not in engine_read:
            if self._safe_graph_route_path(key) is None:
                return None
            entry = self._slot_route_ast(path, key) or self.ast_cache.load(path)
            if entry is None and path.suffix.lower() in cs.PHP_EXTENSIONS:
                apart.append(key)
            return entry
        digest = engine_read[key]
        go = cs.SupportedLanguage.GO
        if (root := self._engine_tree(path, go, digest)) is not None:
            return root, go
        # Read as other bytes than the engine read, or not at all: mark it for
        # retry, and where this run re-parsed it (deleting its old EXPOSES
        # edges), parse the bytes the engine folded so its routes stay.
        apart.append(key)
        fallback = self._go_route_fallback(path, key, digest)
        return None if fallback is None else (fallback, go)

    def _route_module_asts(
        self,
        only: set[str] | None = None,
        *,
        refresh_php: bool = False,
        prefetched_php_paths: list[tuple[str, Path]] | None = None,
    ) -> tuple[dict[str, tuple[Node, cs.SupportedLanguage, Path]], bool]:
        files, php_complete = self._route_module_files(
            only,
            refresh_php=refresh_php,
            prefetched_php_paths=prefetched_php_paths,
        )
        engine_read = self._go_route_digests(files.values())
        languages = ROUTE_CALL_LANGUAGES | cs.JS_TS_LANGUAGES | CONTROLLER_LANGUAGES
        out: dict[str, tuple[Node, cs.SupportedLanguage, Path]] = {}
        apart: list[str] = []
        for qn, path in files.items():
            key = cached_relative_path(path, self.repo_path).as_posix()
            entry = self._load_route_module_ast(path, key, engine_read, apart)
            if entry is None:
                if path.suffix.lower() in cs.PHP_EXTENSIONS:
                    php_complete = False
                continue
            if entry[1] in languages:
                out[qn] = (entry[0], entry[1], path)
        self._slot_route_sources.clear()
        self._mark_unreadable_for_retry(sorted(apart))
        return out, php_complete

    def _slot_route_ast(
        self, path: Path, key: str
    ) -> tuple[Node, cs.SupportedLanguage] | None:
        """The tree of the bytes the engine folded of a JS/TS file this run
        re-parsed, whose definitions the scan names handlers by; None for any
        other file."""
        held = self._slot_route_sources.get(key)
        language = None if held is None else self._tree_sitter_language(path)
        if held is None or language is None:
            return None
        root = self._parse_tree(path, language, held[1])
        return None if root is None else (root, language)

    def _go_route_fallback(
        self, path: Path, key: str, digest: str | None
    ) -> Node | None:
        pinned = self._slot_route_sources.get(key)
        if pinned is None or digest is None or pinned[0] != digest:
            return None
        return self._parse_tree(path, cs.SupportedLanguage.GO, pinned[1])

    def _go_route_digests(self, paths: Iterable[Path]) -> dict[str, str | None]:
        """The md5 of the bytes the engine's index was read from, of each Go
        file of `paths`, by its path from the root, where pass 2 parsed no Go
        file (`_read_go_ahead`): the route scan reads those files from disk,
        and takes only those bytes. None for one the index did not fold, as
        a package the run left alone; empty on any other run."""
        if self._go_slots is None:
            return {}
        digests = self._go_engine_digests
        return {
            key: digests.get(key)
            for path in paths
            if get_language_for_extension(path.suffix) == cs.SupportedLanguage.GO
            and (key := cached_relative_path(path, self.repo_path).as_posix())
        }

    def _is_test_module(self, path: Path | None) -> bool:
        # Judged on the repo-relative POSIX path; an unknown path (a
        # rehydrated legacy handler) stays permissive. The repo-relative cut
        # keeps a `/tmp/pytest-*/` parent from classifying the whole run.
        if path is None:
            return False
        try:
            relative = path.relative_to(self.repo_path)
        except ValueError:
            # Outside the repo means the repo-relative judgement is
            # impossible; stay permissive rather than matching absolute
            # segments like a `/tmp/tests/` parent.
            return False
        return matches_test_path(relative.as_posix())

    def _safe_graph_route_path(self, rel_path: str) -> Path | None:
        # Graph rows are stored paths, not freshly walked entries: reject
        # absolute/escaping paths, symlinks or escaping junctions on any
        # segment below repo_path, and anything resolving outside repo_path.
        rel = Path(rel_path)
        if rel.is_absolute() or ".." in rel.parts:
            return None
        current = self.repo_path
        for part in rel.parts:
            current = current / part
            if path_utils.is_symlink_entry(current) or path_utils.is_junction_left_out(
                current, self.repo_path
            ):
                return None
        try:
            resolved = current.resolve()
            root = self.repo_path.resolve()
        except OSError:
            return None
        if not resolved.is_relative_to(root):
            return None
        return current

    def _discover_graph_route_module_paths(
        self, extensions: tuple[str, ...] = ROUTE_MODULE_EXTENSIONS
    ) -> tuple[list[tuple[str, Path]], bool]:
        # Unchanged modules come back from the graph on an incremental run,
        # already narrowed to route-capable extensions at the query.
        if not isinstance(self.ingestor, QueryProtocol):
            return [], True
        params = {
            cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT,
            "extensions": list(extensions),
        }
        try:
            rows = list(self.ingestor.fetch_all(CYPHER_PROJECT_MODULES, params))
        except Exception:
            return [], False
        out: list[tuple[str, Path]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            qn, rel_path = row.get(cs.KEY_QUALIFIED_NAME), row.get(cs.KEY_PATH)
            # `svc.` also selects `svc.v2`'s modules (issues #2126, #1991).
            if (
                isinstance(qn, str)
                and isinstance(rel_path, str)
                and self._owns(qn)
                and (safe_path := self._safe_graph_route_path(rel_path)) is not None
            ):
                out.append((qn, safe_path))
        # These modules feed the EXPOSES cleanup, a DELETE. With the registry
        # unread, ownership degrades to the prefix rule and `svc.v2`'s
        # modules pass as `svc`'s, so read nothing, as a failed module read
        # does; the next healthy run cleans up (CodeRabbit, PR #2129).
        if self._registry_unread:
            return [], False
        return out, True

    def _graph_route_module_paths(
        self, extensions: tuple[str, ...] = ROUTE_MODULE_EXTENSIONS
    ) -> list[tuple[str, Path]]:
        return self._discover_graph_route_module_paths(extensions)[0]

    def _rehydrated_endpoint_entries(
        self,
        entries: list[tuple[cs.NodeLabel, str, list[str], str | None]],
        only: set[str] | None,
        known_files: Mapping[str, Path],
        module_asts: Mapping[str, Node],
    ) -> list[tuple[cs.NodeLabel, str, list[str], str | None]]:
        pending_qns = {qn for _label, qn, _decorators, _module in entries}
        if only is None:
            return self._rehydrated_route_handlers(pending_qns, set(module_asts))
        # Scoped: only the handlers of the router modules pulled in above; a
        # module in `only` re-parsed and queued its own. Handlers are
        # attributed against every module the graph knows, never the partial
        # scoped set, or a package `__init__` pulled in by an import would
        # stand in for its unloaded children and claim unrelated routers'
        # handlers.
        return [
            entry
            for entry in self._rehydrated_route_handlers(pending_qns, set(known_files))
            if entry[3] in module_asts and entry[3] not in only
        ]

    def _rehydrated_route_handlers(
        self, already_pending: set[str], module_qns: set[str]
    ) -> list[tuple[cs.NodeLabel, str, list[str], str | None]]:
        if not isinstance(self.ingestor, QueryProtocol):
            return []
        params = {cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT}
        try:
            rows = list(self.ingestor.fetch_all(CYPHER_PROJECT_ROUTE_HANDLERS, params))
        except Exception:
            return []
        out: list[tuple[cs.NodeLabel, str, list[str], str | None]] = []
        # `svc.` also selects `svc.v2`'s handlers (issue #2126).
        for row in self._owned_rows(rows, cs.KEY_QUALIFIED_NAME):
            if not isinstance(row, dict):
                continue
            entry = _route_handler_entry(row, already_pending, module_qns)
            if entry is not None:
                out.append(entry)
        return out

    def _python_module_files(self) -> dict[str, Path]:
        return self._python_module_files_checked()[0]

    def _python_module_files_checked(self) -> tuple[dict[str, Path], bool]:
        # Re-parsed files first; on an incremental run the unchanged modules
        # come back from the graph's Module nodes.
        dp = self.factory.definition_processor
        files: dict[str, Path] = {
            qn: path
            for qn, path in dp.module_qn_to_file_path.items()
            if path.suffix == ".py"
        }
        graph_modules, ok = self._load_graph_python_modules()
        for qn, path in graph_modules:
            files.setdefault(qn, path)
        return files, ok

    def _python_module_asts(self, files: Mapping[str, Path]) -> dict[str, Node]:
        # Loaded through the disk-backed AST cache.
        asts: dict[str, Node] = {}
        for qn, path in files.items():
            entry = self.ast_cache.load(path)
            if entry is not None and entry[1] == cs.SupportedLanguage.PYTHON:
                asts[qn] = entry[0]
        return asts

    def _graph_python_modules(self) -> list[tuple[str, Path]]:
        return self._load_graph_python_modules()[0]

    def _load_graph_python_modules(self) -> tuple[list[tuple[str, Path]], bool]:
        if not isinstance(self.ingestor, QueryProtocol):
            return [], True
        params = {cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT}
        try:
            rows = list(self.ingestor.fetch_all(CYPHER_PROJECT_PY_MODULES, params))
        except Exception:
            return [], False
        out: list[tuple[str, Path]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            qn, rel_path = row.get(cs.KEY_QUALIFIED_NAME), row.get(cs.KEY_PATH)
            # `svc.` also selects `svc.v2`'s modules (issues #2126, #1991).
            if isinstance(qn, str) and isinstance(rel_path, str) and self._owns(qn):
                out.append((qn, self.repo_path / rel_path))
        return out, True

    def _start_source_capture(self) -> None:
        self._message_plan = None
        if self.capture.node_enabled(cs.NodeLabel.TABLE) or self.capture.topics_enabled:
            self._source_symbols = SourceSymbols()
            self._go_rows.observe_node = self._source_symbols.record

    def _prepare_message_plan(self) -> None:
        """Read the topics' names and handlers before the calls that use them."""
        if self._source_symbols is None or not self.capture.topics_enabled:
            return
        from .messaging.graph import prepare

        selected = None
        if self._single_file is not None:
            selected = frozenset(key for _, key in self._collect_eligible_files())
        self._message_plan = prepare(
            self.repo_path,
            self._source_fact_files(),
            self.parsers,
            self.capture,
            selected,
        )

    def _source_fact_files(self) -> list[tuple[Path, str]]:
        """The files the schema and the topics are read from.

        A sync of one file reads the project's others too: a migration
        decides what a column is in all of them, and a topic can be a constant
        of another file. Only those the graph holds, as such a sync adds no
        file but its own.
        """
        if self._single_file is None:
            return self._walked_files()
        chosen = self._collect_eligible_files()
        if not isinstance(self.ingestor, QueryProtocol):
            return chosen
        rows = self.ingestor.fetch_all(
            cs.CYPHER_REPO_FILE_PATHS,
            self._repo_scope_params(self.repo_path.resolve().as_posix()),
        )
        held = {key for _, key in chosen} | {str(row.get(cs.KEY_PATH)) for row in rows}
        return [(path, key) for path, key in self._walked_files() if key in held]

    def _clear_uncaptured_facts(self) -> None:
        """Drop the tables and topics of an earlier run that captured them."""
        if not self.capture.node_enabled(cs.NodeLabel.TABLE) and isinstance(
            self.ingestor, QueryProtocol
        ):
            from .database_schema.graph import clear_schema

            clear_schema(self.ingestor, self.project_name)
        # Topic cleanup reads the other projects' routing rules before it
        # deletes anything. Leave them intact if a full rebuild has already
        # found the graph unreadable.
        if not self.capture.topics_enabled and not (
            self._is_full_build and self._graph_state_unknown
        ):
            from .messaging.graph import clear_topics

            clear_topics(self.ingestor, self.project_name)

    def _refresh_source_facts(self, *, force: bool = False) -> None:
        symbols = self._source_symbols
        tables = self.capture.node_enabled(cs.NodeLabel.TABLE)
        if self._parser_changed or force:
            self._clear_uncaptured_facts()
        if symbols is None:
            return
        self._go_rows.observe_node = None
        self._source_symbols = None
        self.ingestor.flush_all()
        plan = self._message_plan
        files = plan.paths if plan else self._source_fact_files()
        if tables:
            from .database_schema.graph import index_schema

            if not self._is_full_build and isinstance(self.ingestor, QueryProtocol):
                symbols.load(self.ingestor, self.project_name, self._owns)
            index_schema(
                self._sink,
                self.ingestor,
                self.project_name,
                self.repo_path,
                files,
                self.parsers,
                symbols,
            )
        if self.capture.topics_enabled:
            from .messaging.graph import index_topics, prepare

            loads = not tables and not self._is_full_build
            index_topics(
                self._sink,
                self.ingestor,
                self.project_name,
                plan or prepare(self.repo_path, files, self.parsers, self.capture),
                symbols,
                owns=self._owns if loads else None,
            )
            self._message_plan = None

    def _reads_deployment(self, *, reset: bool) -> bool:
        """Whether this run looks at the services at all."""
        if self.capture.node_enabled(cs.NodeLabel.SERVICE):
            return True
        # An unreadable graph leaves the reconciliation stamp pending. A
        # full rebuild without deployment capture must still finish, and
        # cannot decide which earlier services to clear until the retry.
        if self._is_full_build and self._graph_state_unknown:
            return False
        return (
            reset
            or self.capture.io_enabled
            or self.capture.node_enabled(cs.NodeLabel.TABLE)
        )

    def _refresh_deployment(self, resolved: int | None, *, force: bool = False) -> None:
        enabled = self.capture.node_enabled(cs.NodeLabel.SERVICE)
        reset = self._parser_changed or self._is_full_build or force
        if not self._reads_deployment(reset=reset):
            return
        from .deployment.graph import clear, publish
        from .deployment.linking import active, refresh

        queryable = isinstance(self.ingestor, QueryingIngestorProtocol)
        was_active = not enabled and queryable and active(self.ingestor)
        if not (enabled or was_active):
            if resolved:
                logger.info(ls.DEPLOYED_CLIENT_URLS, resolved, 0, resolved)
            return
        # A one-file run can relink its changed reads, but has no authority
        # over the other files that make up a deployment.
        replace = self._single_file is None
        plan = None
        if enabled and replace:
            from .deployment.sources import discover

            plan = discover(self.repo_path, self._walked_files())
        if replace and (enabled or reset) and isinstance(self.ingestor, QueryProtocol):
            clear(self.ingestor, self.project_name)
        if plan:
            publish(self._sink, plan, self.project_name)
        if isinstance(self.ingestor, QueryingIngestorProtocol):
            refresh(self.ingestor, self.project_name, self.capture)

    def _link_endpoint_resources(self) -> int | None:
        # After flush_all so this run's Resource nodes are queryable; NETWORK
        # resources of previously indexed projects join here too, which is
        # what makes client-URL-to-endpoint edges cross-project (issue #425).
        # The raw ingestor bypasses the capture filter, so gate explicitly.
        if not self.capture.rel_enabled(cs.RelationshipType.RESOLVES_TO):
            return
        if isinstance(self.ingestor, ProtobufFileIngestor):
            from .parsers.protobuf_links import link_index_resources

            if self.capture.rel_enabled(cs.RelationshipType.EXPOSES):
                link_index_resources(
                    self.ingestor,
                    self.repo_path,
                    self.project_name,
                    self.exclude_paths,
                    self.unignore_paths,
                )
            return
        if not isinstance(self.ingestor, QueryingIngestorProtocol):
            return
        created = link_endpoints(self.ingestor)
        if created:
            self.ingestor.flush_all()
        # Contract files name the operations the generated artefacts on both
        # sides implement, so they anchor after the artefacts exist.
        anchored = link_contracts(
            self.ingestor,
            self.repo_path,
            self.project_name,
            self.exclude_paths,
            self.unignore_paths,
        )
        if anchored:
            logger.info("Anchored {} artefacts to contract operations", anchored)
            self.ingestor.flush_all()
        return created

    def _recorded_module_qn(self, path: str) -> str:
        """The module qualified name the graph records for `path`.

        A requeued type fact must carry the owner the clean pass gave it.
        `base_module_qn` runs BEFORE disambiguation, so it cannot reproduce
        a suffixed name (`proj.lib.d.ts` beside `proj.lib`, `proj.settings.py`
        beside `proj.settings`): the fact would then resolve its annotation
        through the BARE module's scope and gain an edge to the other file's
        type, an edge a clean index never has (issue #1935). The graph knows
        the answer; it is read once per rehydration, and the derivation is
        only the fallback for a path the graph does not hold.
        """
        if self._module_qns_by_path is None:
            self._module_qns_by_path = self._read_module_qns_by_path()
        recorded = self._module_qns_by_path.get(path)
        if recorded is not None:
            return recorded
        return base_module_qn(Path(path), self.project_name)

    def _read_module_qns_by_path(self) -> dict[str, str]:
        # Scoped in the query: the shared graph holds every project, and a
        # module of another project may record the same relative path.
        # A bodied Rust inline module (`mod alpha { .. }`) records its
        # enclosing FILE's path too, so several modules can share one path;
        # the clean pass owns a definition by the file module, which is the
        # shortest of those names (the inline ones nest under it), so the
        # shortest wins here and the requeue agrees with a clean index
        # (bot review on PR #1967: keyed on the last row returned, an
        # unrelated edit rehydrated `alpha.make` under `beta`).
        if not isinstance(self.ingestor, QueryProtocol):
            return {}
        # The same posture as every other read in `_rehydrate_registry_from_graph`
        # (local review): a full build parsed every file and degrades to the
        # bare derivation with a warning; an incremental run would requeue
        # under the wrong owner, so the outage aborts it.
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_PROJECT_MODULE_PATHS,
                {
                    cs.KEY_PROJECT_NAME: self.project_name,
                    cs.KEY_PROJECT_PREFIX: f"{self.project_name}{cs.SEPARATOR_DOT}",
                },
            )
        except Exception as exc:
            if not self._is_full_build:
                # The module paths are unknown, the same outage the reingest
                # guard reports, so it says so rather than leaking the raw error.
                raise RuntimeError(ls.REINGEST_MODULE_PATHS_UNKNOWN) from exc
            logger.warning(ls.REHYDRATE_QUERY_FAILED)
            return {}
        found: dict[str, str] = {}
        for row in rows:
            qn = row.get(cs.KEY_QUALIFIED_NAME)
            path = row.get(cs.KEY_PATH)
            if not isinstance(qn, str) or not isinstance(path, str) or not path:
                continue
            if _is_inline_module_path(path):
                continue
            # The read is prefix-scoped, and `svc.` selects `svc.v2`'s
            # modules too; a nested project's module must not become this
            # file's recorded owner (#1970; bot review).
            if not self._owns(qn):
                continue
            if path not in found or (len(qn), qn) < (len(found[path]), found[path]):
                found[path] = qn
        return found

    def _requeue_type_facts(
        self, node_type: NodeType, qn: str, path: str, row: ResultRow
    ) -> None:
        if node_type not in (NodeType.FUNCTION, NodeType.METHOD):
            return
        return_type = row.get(cs.KEY_RETURN_TYPE)
        chain = row.get(cs.KEY_CHAIN_RETURN_TYPE)
        if path.endswith(cs.EXT_DART) and isinstance(chain, str) and chain:
            # Restore the same facts as the declaration pass. A static
            # factory can return the class too, but only a constructor
            # creates an INSTANTIATES edge at the call site.
            definitions = self.factory.definition_processor
            definitions.method_return_types.setdefault(qn, chain)
            if (
                node_type == NodeType.METHOD
                and cs.KEYWORD_CONSTRUCTOR in _stored_strings(row.get(cs.KEY_MODIFIERS))
            ):
                definitions.dart_constructor_qns.add(qn)
        param_types = row.get(cs.KEY_PARAM_TYPES)
        if not return_type and not param_types:
            return
        start_line = _persisted_int(row.get(cs.KEY_START_LINE))
        start_col = _persisted_int(row.get(cs.KEY_START_COL))
        self.factory.definition_processor.pending_type_facts.append(
            PendingTypeFact(
                node_type.value,
                qn,
                self._recorded_module_qn(path),
                return_type if isinstance(return_type, str) else None,
                [str(p) for p in param_types]
                if isinstance(param_types, list)
                else None,
                path,
                *self._resolved_targets_of(qn),
                start_line=start_line,
                start_col=start_col,
            )
        )

    def _resolved_targets_of(self, qn: str) -> tuple[frozenset[str], frozenset[str]]:
        # (RETURNS targets, ACCEPTS targets), as PendingTypeFact takes them.
        by_rel = self._resolved_type_targets.get(qn, {})
        return (
            frozenset(by_rel.get(cs.RelationshipType.RETURNS.value, ())),
            frozenset(by_rel.get(cs.RelationshipType.ACCEPTS.value, ())),
        )

    def _keep_restored_type_targets(self) -> None:
        # An unchanged file's RETURNS/ACCEPTS edge into a re-parsed file was
        # just restored with its site properties by `_restore_inbound_edges`.
        # Mark those actually-restored targets as resolved on requeued facts so
        # `emit_type_edges` does not emit a duplicate site-less edge beside the
        # restored located one, while keeping the fact fallback live whenever
        # restore did not run or skipped an edge (issues #1892, #2651).
        restored = self._restored_type_targets
        self._restored_type_targets = {}
        if not restored:
            return
        pending = self.factory.definition_processor.pending_type_facts
        for index, fact in enumerate(pending):
            if fact.return_span is not None or fact.param_spans is not None:
                continue
            by_rel = restored.get(fact.qualified_name)
            if not by_rel:
                continue
            kept_returns = {
                target
                for target in by_rel.get(cs.RelationshipType.RETURNS.value, ())
                if target in self.function_registry
            }
            kept_accepts = {
                target
                for target in by_rel.get(cs.RelationshipType.ACCEPTS.value, ())
                if target in self.function_registry
            }
            if kept_returns or kept_accepts:
                pending[index] = fact._replace(
                    resolved_returns=fact.resolved_returns | kept_returns,
                    resolved_accepts=fact.resolved_accepts | kept_accepts,
                )

    def _read_resolved_type_targets(self, project_params: PropertyParams) -> None:
        # What each unchanged definition's annotations already resolved to,
        # when its file was last parsed with its imports. Requeuing re-resolves
        # without them, so a bound name is left alone (issue #3007).
        self._resolved_type_targets = {}
        if self._is_full_build or not isinstance(self.ingestor, QueryProtocol):
            return
        rows = self._owned_rows(
            self.ingestor.fetch_all(
                cs.CYPHER_PROJECT_TYPE_EDGE_TARGETS, project_params
            ),
            cs.KEY_QUALIFIED_NAME,
        )
        for row in rows:
            qn, target = row.get(cs.KEY_QUALIFIED_NAME), row.get(cs.KEY_TARGET_QN)
            rel = row.get(cs.KEY_REL_TYPE)
            if isinstance(qn, str) and isinstance(target, str) and isinstance(rel, str):
                self._resolved_type_targets.setdefault(qn, {}).setdefault(
                    rel, set()
                ).add(target)

    def _requeue_member_types[
        P: (PendingParameterType, PendingFieldType, PendingConstantType)
    ](
        self,
        query: str,
        project_params: PropertyParams,
        pending: list[P],
        requeued: set[str],
        make: Callable[[str, str, str, str], P],
        *,
        require_registry_read: bool = False,
    ) -> None:
        # OF_TYPE for Parameter, Field, and Constant nodes of unchanged files
        # (issues #1527, #1806): keyed on the file so re-parsed files re-emit
        # their own annotations and unchanged files rebuild theirs from the graph.
        if (
            self._is_full_build
            or not self.capture.rel_enabled(cs.RelationshipType.OF_TYPE)
            or not isinstance(self.ingestor, QueryProtocol)
        ):
            return
        rows = self._owned_rows(
            self.ingestor.fetch_all(query, project_params),
            cs.KEY_QUALIFIED_NAME,
        )
        # When project list was unread, `_owns` degrades to the prefix rule and
        # could let sibling-project rows write permanent cross-project OF_TYPE.
        if require_registry_read and self._registry_unread:
            return
        for row in rows:
            qn = row.get(cs.KEY_QUALIFIED_NAME)
            type_name = row.get(cs.KEY_TYPE_NAME)
            path = row.get(cs.KEY_PATH)
            if not (
                isinstance(qn, str)
                and isinstance(type_name, str)
                and isinstance(path, str)
            ):
                continue
            if path in self._reparsed_file_keys:
                continue
            # A class or inline module may own a constant. Type names still
            # resolve in the file's disambiguated module, just as at ingest.
            pending.append(make(qn, self._recorded_module_qn(path), type_name, path))
            requeued.add(qn)

    def _fetch_rehydrate_rows(
        self,
        query: str,
        params: PropertyParams,
        owner_key: str,
        *,
        registered_only: bool = False,
    ) -> list[ResultRow] | None:
        """Fetch project-owned rows for rehydration; degrade to None on full build."""
        if not isinstance(self.ingestor, QueryProtocol):
            return None
        try:
            rows = self._owned_rows(self.ingestor.fetch_all(query, params), owner_key)
            if registered_only:
                rows = self._registered_rows(rows)
        except Exception:
            if not self._is_full_build:
                raise
            logger.warning(ls.REHYDRATE_QUERY_FAILED)
            return None
        return rows

    def _graph_rows(self, query: str, params: PropertyParams | None) -> list[ResultRow]:
        # A write-only sink (the protobuf exporter) has no graph to read, and
        # every caller already handles a failed read with its safe answer.
        if not isinstance(self.ingestor, QueryProtocol):
            raise TypeError(f"{type(self.ingestor).__name__} has no graph to read.")
        return self.ingestor.fetch_all(query, params)

    def _registered_project_names(self) -> list[str]:
        """Every project the graph holds, longest name first, read once per
        run. Degrades to this project alone, which keeps the prefix rule."""
        if self._registered_projects is not None:
            return self._registered_projects
        names: set[str] = {self.project_name}
        try:
            rows = self._graph_rows(cq.CYPHER_LIST_PROJECTS, None)
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="registered projects")
            self._registry_unread = True
            rows = []
        for row in rows:
            name = row.get(cs.KEY_NAME)
            if isinstance(name, str) and name:
                names.add(name)
        registered = sorted(names, key=str.__len__, reverse=True)
        self._registered_projects = registered
        return registered

    def _owns(self, qn: str) -> bool:
        """Whether this project, not another whose name it is a dotted prefix
        of, owns `qn`. Every rehydration read is scoped by `STARTS WITH
        $project_prefix`, and `svc.` selects `svc.v2`'s rows too; the owner
        is the LONGEST registered project name the qn sits under, the way
        `gloss_repair._projects_of` decides it (issue #1970)."""
        if qn != self.project_name and not qn.startswith(
            f"{self.project_name}{cs.SEPARATOR_DOT}"
        ):
            return False
        for name in self._registered_project_names():
            if qn == name or qn.startswith(f"{name}{cs.SEPARATOR_DOT}"):
                return name == self.project_name
        return True

    def _owned_rows(self, rows: list[ResultRow], key: str) -> list[ResultRow]:
        """`rows` whose `key` names a qualified name this project owns."""
        return [
            row
            for row in rows
            if isinstance(qn := row.get(key), str) and self._owns(qn)
        ]

    def _project_module_rows(self) -> list[ResultRow]:
        """This project's Module paths and qns, read from the graph.

        Scoped to the project: the seeded-map prune read every module of every
        project in the shared graph on each sync, which made a three-file
        repo sync ten times slower beside thirty other projects (issue
        #2404). Raises when the read fails; callers decide what that means.
        """
        if not isinstance(self.ingestor, QueryProtocol):
            return []
        return self._owned_rows(
            self.ingestor.fetch_all(
                cs.CYPHER_PROJECT_MODULE_PATHS,
                {
                    cs.KEY_PROJECT_PREFIX: f"{self.project_name}{cs.SEPARATOR_DOT}",
                    cs.KEY_PROJECT_NAME: self.project_name,
                },
            ),
            cs.KEY_QUALIFIED_NAME,
        )

    def _parsing_registers(self, path: str) -> bool:
        """Whether parsing the file at `path` registers its module and its
        definitions, as every tier but the ast-grep and the document tier
        does: a fresh run's tables hold only those (issue #3790)."""
        return self._route(self.repo_path / path).tier not in _TIERS_OUTSIDE_THE_INDEX

    def _registered_rows(self, rows: list[ResultRow]) -> list[ResultRow]:
        """`rows` less those whose `path` names a file parsing registers
        nothing of. A row with no path is kept, as before."""
        verdicts: dict[str, bool] = {}
        kept: list[ResultRow] = []
        for row in rows:
            path = row.get(cs.KEY_PATH)
            if isinstance(path, str) and path:
                # Once per file: the definition rows come many to a file.
                if path not in verdicts:
                    verdicts[path] = self._parsing_registers(path)
                if not verdicts[path]:
                    continue
            kept.append(row)
        return kept

    def _rehydrate_registry_from_graph(self) -> None:
        # Incremental runs populate the function registry only from re-parsed
        # files. Read every definition's qualified name back from the graph and
        # re-register the ones missing locally, so calls and instantiations
        # into files that were not re-parsed still resolve and their edges are
        # re-emitted. Without this, editing one file drops cross-file CALLS /
        # INSTANTIATES into any unchanged file (issue #532, outbound half).
        # Read back below, as entries: the hold kept them through the
        # definition pass and the deferred Go methods only.
        self.function_registry.hold_unparsed(frozenset())
        if not isinstance(self.ingestor, QueryProtocol):
            return
        # Read afresh each run: a module may have gained or lost its suffix
        # since the last one, and the requeues below all consult this.
        self._module_qns_by_path = None
        project_params = {cs.KEY_PROJECT_PREFIX: self.project_name + "."}
        rows = self._fetch_rehydrate_rows(
            cs.CYPHER_ALL_DEFINITION_QNS,
            project_params,
            cs.KEY_QUALIFIED_NAME,
            registered_only=True,
        )
        if rows is None:
            return
        self._read_resolved_type_targets(project_params)
        restored: list[ResultRow] = []
        for row in rows:
            if self._rehydrate_definition_row(row):
                restored.append(row)
        self._rehydrate_same_definitions(restored)
        if restored:
            logger.info(
                "Rehydrated {count} definitions from the graph for resolution",
                count=len(restored),
            )
        # After the loop: whether a method's owner is a trait needs the whole
        # registry, and its rows arrive in no particular order.
        self._rehydrate_rust_return_types(restored)
        # Module qns from unchanged files: deferred import verification and
        # C++20 module-impl resolution must count them as real targets, or
        # an incremental run would drop edges a clean index emits.
        module_rows = self._fetch_rehydrate_rows(
            cs.CYPHER_ALL_MODULE_QNS,
            project_params,
            cs.KEY_QUALIFIED_NAME,
            registered_only=True,
        )
        if module_rows is None:
            return
        self._rehydrate_module_qns(module_rows)
        self._rehydrate_class_inheritance_from_graph()
        # run() holds the inbound edges for the restore after the deferred
        # stages (#3270), so an unchanged impl of a re-parsed trait that only
        # its OVERRIDES edge records (`impl crate::Trait for u64`) is not in
        # the graph yet: the held rows count as read, as reingest's captured
        # ones do.
        self._rehydrate_interface_implementers(
            project_params, carried=self._pending_inbound_edges
        )
        dp = self.factory.definition_processor
        self._requeue_member_types(
            cs.CYPHER_PROJECT_PARAMETER_TYPES,
            project_params,
            dp.pending_parameter_types,
            dp.requeued_parameter_qns,
            PendingParameterType,
        )
        self._requeue_member_types(
            cs.CYPHER_PROJECT_FIELD_TYPES,
            project_params,
            dp.pending_field_types,
            dp.requeued_field_qns,
            PendingFieldType,
        )
        self._requeue_member_types(
            cs.CYPHER_PROJECT_CONSTANT_TYPES,
            project_params,
            dp.pending_constant_types,
            dp.requeued_constant_qns,
            PendingConstantType,
            require_registry_read=True,
        )

    def _rehydrate_interface_implementers(
        self, project_params: PropertyParams, carried: Iterable[ResultRow] = ()
    ) -> None:
        # Parsing records implementer -> interface pairs only for the files it
        # reads. A call typed to an interface with ONE implementer also reaches
        # that implementer's method, so a run that re-parsed only the caller
        # saw no implementer and dropped the edge a clean index emits: gson's
        # getFieldNames into FieldNamingPolicy, serde_json's
        # u64::error_halfscale() (issue #2403).
        implements = self._fetch_rehydrate_rows(
            cs.CYPHER_ALL_IMPLEMENTS, project_params, cs.KEY_CHILD_QN
        )
        if implements is None:
            return
        rust_overrides = self._fetch_rehydrate_rows(
            cs.CYPHER_ALL_RUST_OVERRIDES, project_params, cs.KEY_FROM_QN
        )
        if rust_overrides is None:
            return
        required = self._fetch_rehydrate_rows(
            cs.CYPHER_RUST_TRAITS_WITH_REQUIRED_METHODS,
            project_params,
            cs.KEY_QUALIFIED_NAME,
        )
        if required is None:
            return
        carried_implements, carried_overrides = _carried_pair_rows(carried)
        implements += self._owned_rows(carried_implements, cs.KEY_CHILD_QN)
        rust_overrides += self._owned_rows(carried_overrides, cs.KEY_FROM_QN)
        pairs = [
            (child, base)
            for row in implements
            if isinstance(child := row.get(cs.KEY_CHILD_QN), str)
            and isinstance(base := row.get(cs.KEY_BASE_QN), str)
        ]
        pairs.extend(self._nodeless_rust_impls(rust_overrides))
        closed = {
            qn
            for row in required
            if isinstance(qn := row.get(cs.KEY_QUALIFIED_NAME), str)
        }
        # Rebuilt, not accumulated, and cleared only once the rows are in
        # hand: the _rehydrate_module_qns posture.
        rehydrated = self.factory.definition_processor.rehydrated_interface_implementers
        rehydrated.clear()
        for implementer, interface in pairs:
            if not self._may_hide_rust_impls(interface, closed):
                rehydrated.setdefault(interface, set()).add(implementer)

    def _may_hide_rust_impls(self, interface_qn: str, closed: set[str]) -> bool:
        # An impl of a Rust trait whose every method has a default body may
        # define nothing, and one for a type with no node (`impl Visit for ()
        # {}`) then leaves no trace in the graph: the pairs read back would
        # count one implementer short and invent a sole-implementer edge a
        # clean index does not emit. Such a trait, read back rather than
        # parsed, keeps to its parsed pairs as before. A trait parsed this run
        # has every implementer that left a trace re-parsed beside it.
        dp = self.factory.definition_processor
        path = dp.rehydrated_definition_paths.get(interface_qn)
        return (
            path is not None and path.endswith(cs.EXT_RS) and interface_qn not in closed
        )

    def _nodeless_rust_impls(
        self, override_rows: list[ResultRow]
    ) -> Iterable[tuple[str, str]]:
        """(implementer, trait) for each Rust impl whose type has no node."""
        # `impl FloatErrors for u64` has no node to hang an IMPLEMENTS edge
        # on, so its methods' OVERRIDES name the pair. Only such a type: one
        # with a node has its IMPLEMENTS edge, and a trait's default method
        # overriding a supertrait's names no implementer at all.
        for row in override_rows:
            method = row.get(cs.KEY_FROM_QN)
            base = row.get(cs.KEY_TO_QN)
            if not isinstance(method, str) or not isinstance(base, str):
                continue
            implementer = method.rpartition(cs.SEPARATOR_DOT)[0]
            trait = base.rpartition(cs.SEPARATOR_DOT)[0]
            if (
                implementer
                and implementer not in self.function_registry
                and self.function_registry.get(trait) == NodeType.INTERFACE
            ):
                yield implementer, trait

    def _rehydrate_module_qns(self, module_rows: list[ResultRow]) -> None:
        """Rebuild the module and interface qn sets from the graph's rows."""
        # Rebuild rather than accumulate. A reused updater runs this on every
        # incremental pass, and remove_file_from_state only discards the qns
        # this updater removed itself; a Module deleted from the graph by
        # anything else (a second updater, delete_project then a re-index)
        # would linger here and keep being offered to deferred import
        # verification as a live target. Cleared only now that the rows are
        # in hand, so a failed query above leaves the previous set intact.
        self._rehydrated_module_qns.clear()
        # Same rebuild for the interface set the loop below fills from these
        # same rows. A stale entry defeats the membership check in
        # resolve_deferred_cpp_module_impls, which is what stops an IMPLEMENTS
        # edge being minted to a ModuleInterface the graph no longer holds.
        #
        # Interfaces THIS run parsed are put back: their node writes may still
        # be in the ingestor's buffer and so absent from the rows just
        # fetched, and dropping one loses the IMPLEMENTS edge for an interface
        # and implementation added together. That is not hypothetical -- an
        # earlier attempt at this cleared the set outright and did exactly
        # that.
        dp = self.factory.definition_processor
        dp.cpp_module_interfaces.clear()
        dp.cpp_module_interfaces |= dp.cpp_interfaces_parsed_this_run
        for row in module_rows:
            qn = row.get(cs.KEY_QUALIFIED_NAME)
            label = row.get(cs.KEY_LABEL)
            if not isinstance(qn, str) or not isinstance(label, str):
                continue
            if label == cs.NodeLabel.MODULE_INTERFACE.value:
                self.factory.definition_processor.cpp_module_interfaces.add(qn)
            else:
                self._rehydrated_module_qns.add(qn)
            # An unchanged PHP file's declared namespace, which a
            # `use function App\\Util\\slug` is matched against (issue #3277).
            if (
                isinstance(namespace := row.get(cs.KEY_PHP_NAMESPACE), str)
                and namespace
            ):
                self.factory.import_processor.php_module_namespaces[qn] = namespace

    def _rehydrate_same_definitions(self, rows: list[ResultRow]) -> None:
        """Re-pair the names an unchanged file registers one function under.

        Only parsing marks `View.prototype.lookup = function lookup()` as one
        definition with two names, and the call fan-out to the twin needs that
        mark (issue #3174). Both nodes start at the same line and column of
        the same file and end on the same line, under the same leaf name,
        which no two separate definitions do: `class A { get() {} } class B
        { get() {} }` on one line differ only by column (#3174 review). A row
        without a column (written before it was recorded) pairs nothing. The
        leaf is compared without its duplicate marker, as parsing pairs
        `View.lookup` with `view.lookup@5` when a free `lookup` came first.
        """
        spans: defaultdict[tuple[str, int, int, int, str], list[str]] = defaultdict(
            list
        )
        for row in rows:
            qn, path = row.get(cs.KEY_QUALIFIED_NAME), row.get(cs.KEY_PATH)
            start, end = row.get(cs.KEY_START_LINE), row.get(cs.KEY_END_LINE)
            col = row.get(cs.KEY_START_COL)
            if (
                row.get(cs.KEY_LABEL) in (cs.NodeLabel.FUNCTION, cs.NodeLabel.METHOD)
                and isinstance(qn, str)
                and isinstance(path, str)
                and isinstance(start, int)
                and isinstance(end, int)
                and isinstance(col, int)
            ):
                leaf = _natural_qn(qn).rpartition(cs.SEPARATOR_DOT)[2]
                spans[(path, start, col, end, leaf)].append(qn)
        for qns in spans.values():
            for first, second in itertools.combinations(qns, 2):
                self.function_registry.mark_same_definition(first, second)

    def _rehydrate_compiler_type(
        self, node_type: NodeType, qn: str, row: ResultRow
    ) -> None:
        """Give a compiler frontend the place of a stored type it can name."""
        path = row.get(cs.KEY_PATH)
        line, col = row.get(cs.KEY_START_LINE), row.get(cs.KEY_START_COL)
        if not (
            isinstance(path, str) and isinstance(line, int) and isinstance(col, int)
        ):
            return
        if path.endswith(cs.EXT_RS):
            if settings.RUST_FRONTEND != cs.RustFrontend.TREESITTER and (
                node_type in _NAMED_TYPES or node_type == NodeType.TYPE
            ):
                self.factory.import_processor.rust_scip.register_type(
                    path, line, col, node_type.value, qn
                )
        elif bindings := self._compiler_types(node_type, path):
            bindings.register_type(
                self._recorded_module_qn(path), line, col, node_type.value, qn
            )

    def _compiler_types(
        self, node_type: NodeType, path: str
    ) -> TsBindings | ScalaBindings | DartBindings | None:
        """The frontend in use whose answers name such a type of this file."""
        imports = self.factory.import_processor
        if path.endswith(cs.TS_COMPILER_SOURCES):
            return imports.ts_bindings if node_type in _CLASS_LIKE_TYPES else None
        if node_type not in _NAMED_TYPES:
            return None
        if path.endswith(cs.SCALA_EXTENSIONS):
            in_use = settings.SCALA_SEMANTICDB_ROOT is not None
            return imports.scala_semanticdb if in_use else None
        if path.endswith(cs.EXT_DART):
            in_use = settings.DART_FRONTEND != cs.DartFrontend.TREESITTER
            return imports.dart_analyzer if in_use else None
        return None

    def _rehydrate_definition_row(self, row: ResultRow) -> bool:
        """Re-register one definition row missing locally; True when added."""
        qn = row.get(cs.KEY_QUALIFIED_NAME)
        label = row.get(cs.KEY_LABEL)
        if not isinstance(qn, str) or not isinstance(label, str):
            return False
        if self._is_reread_cpp_definition(row):
            return False
        try:
            node_type = NodeType(label)
        except ValueError:
            return False
        # A TS type and a value hold one qualified name under two labels
        # (issue #2520). Skipping the second row left whichever the store
        # returned first as the name's only kind, so an `interface Box` read
        # back before `class Box` made every `new Box()` bind the interface.
        if qn in self.function_registry and not (
            self.function_registry.claim_other_space(qn, node_type)
        ):
            return False
        # Before the registry claims the qn: the PHP restore can read the
        # graph and fail, and a retry skips a qn already registered, which
        # left its class-index entry missing (PR #3652 review).
        self._rehydrate_compiler_type(node_type, qn, row)
        self._rehydrate_php_class(node_type, qn, row)
        self.function_registry[qn] = node_type
        # Its file's language, as parsing records it: a re-parsed caller fans
        # out only over the variants of its own language (issue #3954).
        if (
            language := _stored_language(row.get(cs.KEY_PATH), self.repo_path)
        ) is not None:
            self.function_registry.mark_language(qn, language)
        # A `@line` variant rejoins its natural qn's duplicate list: a call
        # into the name fans out to every same-named definition, and one read
        # back as a plain entry left the incremental graph with a single edge
        # where a clean index has one per definition (issue #2403).
        self.function_registry.restore_variant(qn)
        self._rehydrate_name_index(qn, row)
        self._rehydrate_registry_marks(qn, row)
        self._rehydrate_internal_linkage(node_type, qn, row)
        self._rehydrate_extension_method(qn, row)
        # Restore an unchanged class's field types: only parsing records them,
        # and a re-parsed file's field-hop receiver (`args.mode.update()`)
        # types through them (issue #3004).
        if isinstance(fields := row.get(cs.KEY_FIELD_TYPES), list):
            self._rehydrate_class_field_types(qn, fields)
        # Record the defining file so _is_cpp_defined can language-check
        # rehydrated candidates (deferred C++ INHERITS resolution runs
        # after this and must reach bases in UNCHANGED headers).
        if isinstance(path := row.get(cs.KEY_PATH), str):
            self._rehydrate_definition_path(node_type, qn, path, row)
        return True

    def _rehydrate_name_index(self, qn: str, row: ResultRow) -> None:
        # Parsing indexes a definition under its name as well as its qn's
        # last segment, which for `ILog.Info(string)` is not `Info` and for
        # the variant `Limb@6` is not `Limb`; without it a re-parsed caller's
        # name lookup misses the definition (#3261, #2403). A C#
        # explicit interface implementation is left out, as a parse leaves it
        # out (issue #2619): only its interface's receiver reaches it, and its
        # qn (`Runner.IRun#Go(int)`) says it is one (CodeRabbit, PR 2814).
        name = row.get(cs.KEY_NAME)
        if not isinstance(name, str) or not name:
            return
        path = row.get(cs.KEY_PATH)
        if (
            isinstance(path, str)
            and path.endswith(cs.EXT_CS)
            and csharp_utils.is_explicit_member_qn(qn)
        ):
            return
        self.function_registry.index_name(qn, name)

    def _rehydrate_js_ts_modifiers(self, qn: str, row: ResultRow) -> None:
        if (
            _stored_language(row.get(cs.KEY_PATH), self.repo_path)
            not in cs.JS_TS_LANGUAGES
        ):
            return
        stored_mods = _stored_strings(row.get(cs.KEY_MODIFIERS))
        if cs.TS_SET_ACCESSOR_KEYWORD in stored_mods:
            self.function_registry.mark_setter(qn)
        if cs.TS_STATIC in stored_mods:
            self.function_registry.mark_static(qn)

    def _rehydrate_member_aliases(self, qn: str, row: ResultRow) -> None:
        if not isinstance(aliases := row.get(cs.KEY_MEMBER_ALIASES), list):
            return
        owner_qn = qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        for alias in aliases:
            self.function_registry.add_member_alias(
                f"{owner_qn}{cs.SEPARATOR_DOT}{alias}", qn
            )

    def _rehydrate_registry_marks(self, qn: str, row: ResultRow) -> None:
        # Restore the property-name set for unchanged files: property-dispatch
        # resolution (`obj.prop`) consults it, so a re-parsed file's call to a
        # @property defined elsewhere would otherwise drop.
        if row.get(cs.KEY_IS_PROPERTY):
            self.function_registry.mark_property(qn)
        elif (
            isinstance(path := row.get(cs.KEY_PATH), str)
            and path.endswith(cs.EXT_DART)
            and cs.TS_SET_ACCESSOR_KEYWORD in _stored_strings(row.get(cs.KEY_MODIFIERS))
        ):
            self.function_registry.mark_setter(qn)
        self._rehydrate_js_ts_modifiers(qn, row)
        decorators = _stored_strings(row.get(cs.KEY_DECORATORS))
        if (
            decorators
            and _stored_language(row.get(cs.KEY_PATH), self.repo_path)
            == cs.SupportedLanguage.PYTHON
        ):
            self.function_registry.mark_python_accessor(qn, decorators)
        # Restore the abstract mark of a member that never runs (a TS
        # `abstract` member, an @abstractmethod stub): without it, an untyped
        # call that sees it beside its one override reads as ambiguous after a
        # caller-only sync and loses the edge a fresh index gives it (#2524).
        if parser_utils.is_stored_abstract_member(
            decorators,
            _stored_strings(row.get(cs.KEY_MODIFIERS)),
            _stored_language(row.get(cs.KEY_PATH), self.repo_path),
        ):
            self.function_registry.mark_abstract(qn)
        # Restore the object-member set for unchanged files, or a re-parsed
        # file's bare call binds by name to a JS/TS object literal's function
        # value that only its object reaches (issue #2435).
        if row.get(cs.KEY_IS_OBJECT_MEMBER):
            self.function_registry.mark_object_member(qn)
        # Restore a C++ member's overload signature for unchanged headers, or
        # a re-parsed out-of-class definition cannot tell which overload it
        # defines and lands every one on the plain-named node (issue #2455).
        if isinstance(signature := row.get(cs.KEY_SIGNATURE), str):
            self.function_registry.restore_overload(
                qn, signature, bool(row.get(cs.KEY_DECLARED_IN_CLASS))
            )
        # Restore the class-body aliases of an unchanged method (`run =
        # _plain`), or a re-parsed file's `obj.run()` binds to nothing
        # (issue #2620).
        self._rehydrate_member_aliases(qn, row)
        # And the values an unchanged class body binds (`run = None`), or a
        # re-parsed file's `Sub().run()` reaches the base's `run` they hide.
        if isinstance(names := row.get(cs.KEY_NON_METHOD_MEMBERS), list):
            self.function_registry.set_non_method_members(
                qn, [name for name in names if isinstance(name, str)]
            )
        # And an unchanged C++ type's callable data members (`int (*cb)()`),
        # or a re-parsed file's `o->cb()` loses the free `cb` it reaches.
        add_callable_fields(
            self.factory.definition_processor.cpp_callable_fields,
            qn,
            _stored_strings(row.get(cs.KEY_CALLABLE_FIELDS)),
        )
        # Restore the macro-namespace set for unchanged files: the Rust
        # macro/fn gate consults it, so a re-parsed file's invocation of a
        # macro defined elsewhere would otherwise drop.
        if row.get(cs.KEY_IS_MACRO):
            self.factory.definition_processor.macro_qns.add(qn)
        # Restore the body-scoped-name set for unchanged files, or a
        # re-parsed file's bare call binds by name to a function expression
        # only its own body can call by that name (issue #2402).
        if row.get(cs.KEY_IS_BODY_SCOPED_NAME):
            self.function_registry.mark_body_scoped_name(qn)

    def _rehydrate_internal_linkage(
        self, node_type: NodeType, qn: str, row: ResultRow
    ) -> None:
        # Restore C/C++ internal linkage for unchanged files: a re-parsed
        # file's bare call must not bind another file's `static` (#3154).
        path = row.get(cs.KEY_PATH)
        if (
            node_type == NodeType.FUNCTION
            and isinstance(path, str)
            and get_language_for_extension(PurePosixPath(path).suffix)
            in cs.C_FAMILY_LANGUAGES
            and has_internal_linkage(row)
        ):
            self.function_registry.mark_internal_linkage(
                qn, self._recorded_module_qn(path)
            )

    def _rehydrate_extension_method(self, qn: str, row: ResultRow) -> None:
        # Restore a C# extension method's index entry for unchanged files, or
        # a re-parsed `b.Describe()` finds no extension and gets no edge
        # (issue #3275).
        if isinstance(receiver := row.get(cs.KEY_EXTENSION_RECEIVER), str) and receiver:
            namespace = row.get(cs.KEY_EXTENSION_NAMESPACE)
            arity = row.get(cs.KEY_EXTENSION_RECEIVER_ARITY)
            csharp_utils.add_extension_method(
                self.factory.definition_processor.csharp_extension_methods,
                qn,
                receiver,
                namespace if isinstance(namespace, str) else "",
                arity if isinstance(arity, int) else 0,
            )

    def _rehydrate_class_field_types(self, qn: str, fields: Sequence[object]) -> None:
        field_types: dict[str, str] = {}
        guard_inner: dict[str, str] = {}
        for entry in fields:
            # `name<TAB>type`, plus `<TAB>inner` for a Rust guard field.
            name, _, rest = str(entry).partition(cs.FIELD_TYPE_SEPARATOR)
            type_name, _, inner = rest.partition(cs.FIELD_TYPE_SEPARATOR)
            if name and type_name:
                field_types[name] = type_name
                if inner:
                    guard_inner[name] = inner
        dp = self.factory.definition_processor
        # A re-parsed class's fresh maps win, its guard inner types included.
        if not field_types or qn in dp.class_field_types:
            return
        dp.class_field_types[qn] = field_types
        if guard_inner:
            dp.class_field_guard_inner[qn] = guard_inner

    def _is_reread_cpp_definition(self, row: ResultRow) -> bool:
        """A C++ member known only from a definition this run re-parses.

        Its node hangs off a class in an unchanged header, so the graph still
        holds it, but its definition is being read again and will register
        whatever it is now. Read back as well, it would be the name a changed
        or newly added overload is measured against, and a clean index has
        no such stale entry (issue #2455). A member its class body declared
        stays: that declaration is not re-read.
        """
        return (
            isinstance(row.get(cs.KEY_SIGNATURE), str)
            and not row.get(cs.KEY_DECLARED_IN_CLASS)
            and row.get(cs.KEY_PATH) in self._reparsed_file_keys
        )

    def _rehydrate_rust_return_types(self, rows: list[ResultRow]) -> None:
        # Pass 2 records a Rust fn's return type only while it parses the
        # file, and a chained or call-bound receiver (`Get::new(k).m()`,
        # `let b = Builder::new(); b.m()`) types from that record. Without it
        # an unchanged file's fn types nothing, and the method falls to a
        # name-only match a clean index never makes (issue #2559).
        records = [
            (_registration_order(row), record)
            for row in rows
            if (record := self._rust_return_type_record(row)) is not None
        ]
        records.sort(key=lambda ordered: ordered[0])
        if not records:
            return
        # Read only now: the parser view loads a grammar on first access, and
        # a project with no Rust must not pay for one.
        parser = self.parsers.get(cs.SupportedLanguage.RUST)
        if parser is None:
            return
        reduced: dict[tuple[str, str | None], str | None] = {}
        restored: dict[str, str] = {}
        # Methods of two trait impls on one type share a key (`S.run` and
        # `S.run@13`), and parsing writes each one's type over the last in
        # registration order. The rows come in no fixed order, so they are
        # replayed in that order and the last typed one stands (#2805 review).
        for _position, (key, annotation, impl_target) in records:
            if (annotation, impl_target) not in reduced:
                reduced[(annotation, impl_target)] = (
                    rs_utils.return_type_name_from_annotation(
                        parser, annotation, impl_target
                    )
                )
            if name := reduced[(annotation, impl_target)]:
                restored[key] = name
        return_types = self.factory.definition_processor.method_return_types
        for key, name in restored.items():
            # A re-parsed file's own record is current; keep it.
            return_types.setdefault(key, name)

    def _rust_return_type_record(
        self, row: ResultRow
    ) -> tuple[str, str, str | None] | None:
        """(record key, return annotation, impl target) for a Rust fn row."""
        qn = row.get(cs.KEY_QUALIFIED_NAME)
        label = row.get(cs.KEY_LABEL)
        path = row.get(cs.KEY_PATH)
        annotation = row.get(cs.KEY_RETURN_TYPE)
        if not (
            isinstance(qn, str)
            and isinstance(path, str)
            and isinstance(annotation, str)
            and annotation
            and path.endswith(cs.EXT_RS)
        ):
            return None
        if label == cs.NodeLabel.FUNCTION.value:
            # A free fn has no impl, so its `Self` names nothing.
            return qn, annotation, None
        if label != cs.NodeLabel.METHOD.value:
            return None
        # Pass 2 keys an impl method by its impl target and name, which the
        # natural qn spells, and records none for a trait's own methods.
        natural = _natural_qn(qn)
        owner = natural.rpartition(cs.SEPARATOR_DOT)[0]
        if self.function_registry.get(owner) == NodeType.INTERFACE:
            return None
        return natural, annotation, owner.rpartition(cs.SEPARATOR_DOT)[2]

    def _rehydrate_definition_path(
        self, node_type: NodeType, qn: str, path: str, row: ResultRow
    ) -> None:
        """Restore the path-keyed state of a rehydrated definition."""
        self.factory.definition_processor.rehydrated_definition_paths[qn] = path
        # A private declaration in an unchanged star source must stay private,
        # or it counts as re-exported and makes the exported one a barrel
        # names ambiguous.
        mark_js_ts_module_private(
            self.function_registry,
            qn,
            # A row written before the flag existed reads as exported: the
            # star lookup then counts it, as it did before.
            row.get(cs.KEY_IS_EXPORTED) is not False,
            get_language_for_extension(Path(path).suffix),
        )
        # An unchanged Rust function's declared visibility, or a re-parsed
        # caller's glob call binds it exactly where a clean index does not.
        mark_rust_visibility(
            self.function_registry, qn, row.get(cs.KEY_RUST_VISIBILITY)
        )
        # The C# declared-form index (issue #1629) is filled only by
        # parsing; an unchanged type must stay reachable by `N.Widget`
        # from a re-parsed base list or receiver (bot review).
        if node_type not in (
            NodeType.FUNCTION,
            NodeType.METHOD,
        ) and path.endswith(cs.EXT_CS):
            self._rehydrate_csharp_declared_form(qn, path, row)
        if path.endswith(cs.EXT_CS):
            self._rehydrate_csharp_ranking_facts(node_type, qn, path, row)
        # Persisted annotations of UNCHANGED definitions rejoin the
        # type-edge queue (issue #1527): a changed file can add the
        # first resolvable type an old annotation names, and MERGE
        # makes re-emitting the already-known edges harmless.
        self._requeue_type_facts(node_type, qn, path, row)
        # Spans for hybrid expansion-call callee joins: only C/C++
        # Function/Method rows carry a usable span.
        start = row.get(cs.KEY_START_LINE)
        end = row.get(cs.KEY_END_LINE)
        if (
            node_type in (NodeType.FUNCTION, NodeType.METHOD)
            and isinstance(start, int)
            and isinstance(end, int)
            and os.path.splitext(path)[1].lower() in _CPP_SPAN_FILE_EXTENSIONS
        ):
            self._rehydrated_cpp_spans.setdefault(path, []).append(
                CppDefinitionSpan(
                    start,
                    end,
                    node_type.value,
                    qn,
                    _persisted_int(row.get(cs.KEY_START_COL)) or 0,
                )
            )
        if path.endswith(cs.EXT_LEAN):
            # Which file declares it, which a qualified name alone cannot
            # say when two modules' names overlap (LeanNames._owning_module).
            self.factory.import_processor.lean_declaration_modules[qn] = (
                self._lean_module_of(path)
            )

    def _lean_module_of(self, path: str) -> str:
        # The module qn the definition pass gave the file: the one its path
        # makes, unless two files made the same one and this file's was
        # told apart (DefinitionProcessor._disambiguate_module_qn).
        module_paths = self.factory.definition_processor.module_qn_to_file_path
        file_path = self.repo_path / path
        module_qn = base_module_qn(Path(path), self.project_name)
        if module_paths.get(module_qn) in (None, file_path):
            return module_qn
        return next(
            (qn for qn, known in module_paths.items() if known == file_path),
            module_qn,
        )

    def _csharp_type_scopes(
        self, type_qn: str, member_parameters: Collection[str]
    ) -> Scope | None:
        # Where a C# declaration in `type_qn` resolves the type names it
        # writes (PR 2814 review); the engine is built only when a C#
        # override asks.
        return self.factory.type_inference.csharp_type_inference.scope_of(
            type_qn, member_parameters
        )

    def _rehydrate_csharp_ranking_facts(
        self, node_type: NodeType, qn: str, path: str, row: ResultRow
    ) -> None:
        """Restore what C# overload ranking reads of an unchanged definition.

        Only a parse fills these tables, so an edited caller ranked the
        overloads of an unchanged file without them and bound other
        overloads than a fresh index did (PR 2814 review).
        """
        processor = self.factory.definition_processor
        if node_type == NodeType.METHOD:
            _restore_csharp_method_facts(processor, qn, row)
            return
        # The file a type's member and operator types resolve in.
        if module := csharp_module_qn_from_graph(qn, path, self.project_name):
            processor.csharp_class_owner_module[qn] = module
        if (shape := csharp_graph_facts.type_shape(row)) is not None:
            processor.csharp_generic_shapes[qn] = shape
            if shape.parameters:
                processor.csharp_class_generic_arity[qn] = len(shape.parameters)

    def _rehydrate_php_class(
        self, node_type: NodeType, qn: str, row: ResultRow
    ) -> None:
        # Unchanged PHP files are not re-parsed, so the FQCN index built at
        # class ingest would otherwise forget them and a re-parsed file's
        # `App\\Resolver::m` would miss (issue #3117). Freshly parsed classes
        # are already in the registry and never reach here.
        if node_type not in (
            NodeType.FUNCTION,
            NodeType.CLASS,
            NodeType.INTERFACE,
            NodeType.ENUM,
        ):
            return
        path = row.get(cs.KEY_PATH)
        if not isinstance(path, str) or not path.endswith(cs.EXT_PHP):
            return
        namespace = row.get(cs.KEY_NAMESPACE)
        if node_type == NodeType.FUNCTION:
            name = row.get(cs.KEY_NAME)
            if (
                isinstance(name, str)
                and name
                and not name.startswith(cs.PREFIX_ANONYMOUS)
            ):
                self.factory.import_processor.php_functions.register(
                    self._recorded_module_qn(path),
                    qn,
                    namespace if isinstance(namespace, str) else None,
                    name,
                )
            return
        simple = qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        self.factory.import_processor.register_php_class(
            namespace if isinstance(namespace, str) else None,
            simple,
            qn,
            self._recorded_module_qn(path),
        )

    def _rehydrate_csharp_declared_form(
        self, qn: str, path: str, row: ResultRow
    ) -> None:
        """Rejoin an unchanged C# type to its declared-form indexes."""
        namespace = row.get(cs.KEY_NAMESPACE)
        namespaced = csharp_namespaced_from_graph(
            qn,
            path,
            self.project_name,
            namespace if isinstance(namespace, str) else None,
        )
        processor = self.factory.definition_processor
        # The arity a parse records, so `new PB<int>()` in a re-parsed file
        # finds the generic twin in an unchanged one (issue #2579).
        arity = row.get(cs.KEY_GENERIC_ARITY)
        arity = arity if isinstance(arity, int) else 0
        if arity:
            processor.csharp_class_generic_arity[qn] = arity
            processor.csharp_class_owner_module[qn] = self._recorded_module_qn(path)
        # Rejoin the partial group parsing would have given it,
        # under the same key, so a declared name spanning
        # unchanged parts stays one type; a lone type's group of
        # one reads exactly as no group (bot review).
        if key := csharp_partial_key_from_graph(qn, path, self.project_name, arity):
            group = processor._csharp_partial_index.setdefault(key, [])
            group.append(qn)
            processor.csharp_partial_groups[qn] = group
        if namespaced:
            processor.csharp_class_namespaced[qn] = namespaced
            processor.csharp_namespaced_qns.setdefault(namespaced, set()).add(qn)

    def _seedable_graph_modules(self, eligible_paths: set[str]) -> dict[str, str]:
        """Graph modules owned by this project whose files survive this run."""
        if not isinstance(self.ingestor, QueryProtocol):
            return {}
        # Only incremental runs seed (full builds process every file), so a
        # failed read here always aborts: a missing seed can silently let an
        # added file overwrite a sibling module's qn.
        seedable: dict[str, str] = {}
        for row in self.ingestor.fetch_all(cs.CYPHER_ALL_MODULE_PATHS_INTERNAL):
            qn = row.get(cs.KEY_QUALIFIED_NAME)
            path = row.get(cs.KEY_PATH)
            if (
                not isinstance(qn, str)
                or not isinstance(path, str)
                or not path
                or not self._owns(qn)
                or _is_inline_module_path(path)
                or path not in eligible_paths
                or not self._parsing_registers(path)
            ):
                continue
            seedable[qn] = path
        return seedable

    def _seed_module_qns_from_graph(
        self,
        eligible_paths: set[str],
        flux_stems: frozenset[str] | set[str] = frozenset(),
    ) -> None:
        # Cross-language module-qn disambiguation (definition_processor.
        # _disambiguate_module_qn) only sees files processed this run. On an
        # incremental ADD of a file whose basename collides with an already-
        # indexed sibling of another language (shapes.rs owns proj.shapes,
        # then shapes.cpp is added), the added file would re-claim the bare qn
        # and overwrite the existing module under the qualified_name
        # constraint. Seed the qn->file map from the graph BEFORE processing so
        # the disambiguator sees taken qns; a re-parsed file keeps its bare qn.
        if not isinstance(self.ingestor, QueryProtocol):
            return
        module_map = self.factory.definition_processor.module_qn_to_file_path
        seedable = self._seedable_graph_modules(eligible_paths)
        on_disk = {qn: self.repo_path / path for qn, path in seedable.items()}
        inline_by_file: dict[Path, set[str]] = {}
        for qn, path in seedable.items():
            # A bodied inline `mod` is written with its file's path, under a
            # qn nested in the file's own (`lib.inner`, `lib.inner.deeper`).
            # A fresh run knows it only as a scope declared in that module;
            # seeded, it was a module of its own, which the project index
            # listed (issue #3810). Kept under its file, whose state drop
            # forgets it with the file's own qn.
            if _file_module_holding(qn, on_disk) != qn:
                inline_by_file.setdefault(on_disk[qn], set()).add(qn)
                continue
            # A survivor of a stem in flux re-parses unseeded (issue #1569),
            # on the same terms `_forget_flux_stem_qns` applies to an
            # in-memory claim: one that cannot be opened is not re-parsed and
            # keeps its qn, and one that opens has its claim recorded so a
            # failed read can restore it. A fresh updater holds no in-memory
            # claim, so without this the graph's was the only copy, and an
            # added sibling took the bare qn from under the unread survivor's
            # subtree (issue #2232).
            if _on_flux_stem(path, flux_stems):
                self._seed_flux_survivor(qn, path)
                continue
            module_map.setdefault(qn, on_disk[qn])
        # Reconcile each seeded file's inline-mod set with what the graph holds
        # now, so a retained updater drops a name that moved out to its own
        # file module before a sweep of the old host file can erase it.
        for rel_path in eligible_paths:
            disk_path = self.repo_path / rel_path
            if mods := inline_by_file.get(disk_path):
                self._graph_inline_mods[disk_path] = mods
            else:
                self._graph_inline_mods.pop(disk_path, None)

    def _seed_flux_survivor(self, qn: str, path: str) -> None:
        # An unopenable survivor is not re-parsed and keeps its graph claim;
        # one that opens re-parses unseeded, its claim recorded for
        # `_restore_unreadable_flux_claims` should its read fail later.
        survivor = self.repo_path / path
        if not _opens_for_reading(survivor, root=self.repo_path):
            self.factory.definition_processor.module_qn_to_file_path.setdefault(
                qn, survivor
            )
        else:
            self._forgotten_flux_claims.setdefault(path, (qn, survivor))
            self._pending_flux_sweep.setdefault(path, (qn, survivor))
            # A scoped re-ingest read the module qns back before this, and the
            # survivor's old one need not come back: beside a sibling in another
            # language neither file keeps the bare qn, so left here it is
            # offered to import verification as a live module the re-parse
            # just deleted (issue #2586). A re-parse that keeps the qn records
            # it again; an unreadable survivor gets it back with its claim.
            self._rehydrated_module_qns.discard(qn)

    def _delete_stale_subtrees(self, keys: Iterable[str]) -> None:
        """Delete the old subtree of every re-parsed or deleted file.

        A method of its own so the phase-order guard can pin it before the
        re-parse: `_delete_module_entities` also runs after the parse, for
        the late deletion pass, and a name-keyed guard cannot tell the two
        call sites apart (issue #1584).

        The subtrees go a batch at a time (`CYPHER_DELETE_MODULES`), and the
        resource flows they hold are all read first: a flow two subtrees
        share is held once, as the reads between the deletes held it.
        """
        if not isinstance(self.ingestor, QueryProtocol):
            return
        paths = list(dict.fromkeys(keys))
        scope: PropertyDict = {
            cs.KEY_PROJECT_NAME: self.project_name,
            cs.KEY_PROJECT_PREFIX: self.project_name + ".",
            cs.KEY_NESTED_PROJECTS: self._nested_project_names(),
        }
        by_path = self._use_path_subtree_queries()
        if self.capture.rel_enabled(cs.RelationshipType.FLOWS_TO):
            for path in paths:
                self._remember_prior_flows(
                    self.ingestor, {cs.KEY_PATH: path, **scope}, by_path=by_path
                )
        if by_path:
            for path in paths:
                self.ingestor.execute_write(
                    cs.CYPHER_DELETE_FILE_DEFINITIONS,
                    {cs.KEY_PATH: path, **scope},
                )
            return
        for batch in itertools.batched(paths, cs.DELETE_MODULES_BATCH):
            self.ingestor.execute_write(
                cs.CYPHER_DELETE_MODULES,
                {cs.CYPHER_PARAM_PATHS: list(batch), **scope},
            )

    def _forget_flux_stem_qns(self, flux_stems: set[str]) -> None:
        """Drop the module-qn claims of every file on a stem in flux.

        Seeding skips a flux-stem survivor so it re-parses unseeded, but a
        reused updater (the watcher, the MCP server) still holds the claim
        its previous run wrote: `util.h` keeps `proj.util`, so an added
        `util.c` is suffixed to `proj.util.c` where a clean index gives it
        the bare qn (issue #2022). Its definitions stay registered under the
        old qn too, so the re-parse marks the new owner's same-named
        function as a duplicate. Every file on the stem re-parses this run
        and writes its state again in walk order, so the old state goes
        first; `remove_file_from_state` finds it through the recorded qn,
        so it runs before the claim is dropped.

        Survivors only: a file deleted this run keeps its state until the
        deletion step, since the foreign-definer lookup reads it to find the
        files that define into the departing module (issue #1660). A
        survivor that cannot be opened keeps its claim as well: the run
        leaves its graph subtree in place, and the added sibling would
        otherwise take the bare qn over a Module still defining the
        survivor's functions.

        In LIBCLANG mode the frontend has already registered a covered
        file's current definitions and the file pass will skip it, so its
        frontend registrations are kept, as in the re-parse loop.
        """
        if not flux_stems:
            return
        module_map = self.factory.definition_processor.module_qn_to_file_path
        on_stem: dict[Path, str] = {}
        for path in module_map.values():
            try:
                key = cached_relative_path(path, self.repo_path).as_posix()
            except ValueError:
                continue
            if _on_flux_stem(key, flux_stems) and _opens_for_reading(
                path, root=self.repo_path
            ):
                on_stem[path] = key
        # Recorded first: `remove_file_from_state` drops the claim itself.
        for qn, path in module_map.items():
            if path in on_stem:
                self._forgotten_flux_claims[on_stem[path]] = (qn, path)
        for path in sorted(on_stem):
            self.remove_file_from_state(
                path, frontend_current=on_stem[path] in self._cpp_frontend_covered
            )
        for qn in [qn for qn, path in module_map.items() if path in on_stem]:
            del module_map[qn]

    def _restore_unreadable_flux_claims(self, unreadable_keys: set[str]) -> None:
        """Give an unreadable flux-stem survivor back the claim it lost.

        `_forget_flux_stem_qns` checks that a survivor opens, but the read
        that decides whether it is parsed comes later and can still fail. The
        run then leaves the survivor's subtree in place, and without its
        claim an added same-stem sibling would take the bare qn over a Module
        still defining the survivor's functions. Runs before any file is
        parsed, so the sibling is suffixed as it is when the survivor does
        not open at all.
        """
        module_map = self.factory.definition_processor.module_qn_to_file_path
        for key in unreadable_keys & self._forgotten_flux_claims.keys():
            qn, path = self._forgotten_flux_claims[key]
            module_map.setdefault(qn, path)

    def _prune_stale_seeded_module_qns(
        self, exempt_paths: set[Path] | None = None
    ) -> None:
        """Drop map entries for modules the graph no longer holds.

        `_seed_module_qns_from_graph` only ever adds, so on a reused updater
        (the watcher, the MCP server) a qn whose Module was deleted by another
        writer -- a second updater, `delete_project` then a re-index, a run in
        another clone -- stays in the map for the life of the process and keeps
        being offered by `known_module_paths`, where it carries a real path and
        so wins the Rust sub-scope arbitration outright.

        An entry absent from the graph is dropped unless this run parsed its
        file: a re-parsed file writes its own entry directly and its Module
        node may not be flushed yet, so the graph read cannot see it. Anything
        else the next run that parses the file re-adds.

        Not folded into the seed helper: `reingest` calls that twice with
        different path sets, the second covering only the gone files, so a
        prune running inside it would delete what the first call seeded.

        `reingest` calls this too (issue #1712), passing the paths IT
        re-parsed as `exempt_paths`. It cannot use the default: the exemption
        means "parsed by this operation, so the Module node may be
        unflushed", and `_parsed_files` only carries that meaning on `run()`,
        which clears it per run. `reingest` never clears it -- deliberately,
        because `_hydrate_for_reingest` reads it as a LIVENESS PROXY
        (non-empty means "this updater already has live state, skip the
        rehydration read"). So on a retained updater the default would exempt
        every file parsed since the process started, and the map would never
        shrink -- the accumulation #1712 is about, in a fix that looks
        correct and does nothing from the second call onwards.
        """
        if not isinstance(self.ingestor, QueryProtocol):
            return
        dp = self.factory.definition_processor
        module_map = dp.module_qn_to_file_path
        parsed_this_run = (
            exempt_paths
            if exempt_paths is not None
            else {path for path, _lang in self._parsed_files}
        )
        # Only an entry this run did not parse can be dropped. On a first
        # sync every entry is one it parsed, so there is nothing to decide
        # and no read to make; reading anyway found the brand-new graph empty
        # and warned on the first run every new user makes (issue #2404).
        if not any(path not in parsed_this_run for path in module_map.values()):
            return
        # No rows is "no verdict", never "the graph is empty". A read that
        # fails or comes back empty against a populated map is the unflushed
        # or transient case, and pruning on it would drop every entry except
        # the handful this run re-parsed -- on a one-file incremental run over
        # a large repo, almost the whole map. Same posture as
        # _rehydrate_registry_from_graph, where a failed query leaves the
        # previous state intact.
        try:
            rows = self._project_module_rows()
        except Exception:
            logger.warning(ls.SEED_PRUNE_NO_VERDICT)
            return
        in_graph = {
            qn for row in rows if isinstance(qn := row.get(cs.KEY_QUALIFIED_NAME), str)
        }
        if not in_graph:
            logger.warning(ls.SEED_PRUNE_NO_VERDICT)
            return
        for qn in [qn for qn in module_map if qn not in in_graph]:
            # A file this run parsed writes its own entry and its Module node
            # may still be unflushed, so the read above cannot see it.
            if module_map[qn] not in parsed_this_run:
                del module_map[qn]

    def _rehydrate_class_inheritance_from_graph(self) -> None:
        # Restore child->bases map for unchanged files so Pass 3 protocol
        # dispatch and inherited-method resolution match a clean index (#532).
        rows = self._fetch_rehydrate_rows(
            cs.CYPHER_ALL_INHERITS,
            {cs.KEY_PROJECT_PREFIX: self.project_name + "."},
            cs.KEY_CHILD_QN,
        )
        if rows is None:
            return
        class_inheritance = self.factory.definition_processor.class_inheritance
        for child, bases in self._rehydrated_bases_by_child(
            rows, class_inheritance
        ).items():
            class_inheritance[child] = bases

    @staticmethod
    def _rehydrated_bases_by_child(
        rows: list[ResultRow], existing: dict[str, list[str]]
    ) -> dict[str, list[str]]:
        # Group persisted INHERITS rows into child -> ordered bases, restoring
        # source order from base_index. Skip children already present locally
        # (freshly re-parsed). A class with more than one base needs a reliable
        # order (method resolution / override attribution are first-match-wins
        # over the base list); if any of its edges lacks a base_index (e.g. an
        # INHERITS written by an older index before base_index existed) the
        # order cannot be trusted, so that class is NOT rehydrated and falls
        # back to name-based resolution rather than risk the wrong base.
        # Single-base classes are order-independent and always safe.
        collected: dict[str, list[tuple[int | None, str]]] = {}
        for row in rows:
            child = row.get(cs.KEY_CHILD_QN)
            base = row.get(cs.KEY_BASE_QN)
            if not isinstance(child, str) or not isinstance(base, str):
                continue
            if child in existing:
                continue
            raw_index = row.get(cs.KEY_BASE_INDEX)
            index = raw_index if isinstance(raw_index, int) else None
            collected.setdefault(child, []).append((index, base))
        result: dict[str, list[str]] = {}
        for child, pairs in collected.items():
            if len(pairs) > 1 and any(index is None for index, _ in pairs):
                continue
            pairs.sort(key=lambda pair: (pair[0] is None, pair[0] or 0))
            result[child] = [base for _index, base in pairs]
        return result

    def _rehydrate_csharp_type_locations(self) -> None:
        # Restore (path, start_line) -> qn for unchanged .cs files so partial
        # joins find unchanged parts (#1229). Fresh Pass-2 entries win.
        rows = self._fetch_rehydrate_rows(
            cs.CYPHER_ALL_CSHARP_TYPE_LOCATIONS,
            {cs.KEY_PROJECT_PREFIX: self.project_name + "."},
            cs.KEY_QUALIFIED_NAME,
        )
        if rows is None:
            return
        positions = self.factory.definition_processor.csharp_type_positions
        locations = self.factory.definition_processor.csharp_type_locations
        restored = 0
        for row in rows:
            path = row.get(cs.KEY_PATH)
            start_line = _persisted_int(row.get(cs.KEY_START_LINE))
            qn = row.get(cs.KEY_QUALIFIED_NAME)
            if not (
                isinstance(path, str) and start_line is not None and isinstance(qn, str)
            ):
                continue
            column = _persisted_int(row.get(cs.KEY_START_COL))
            if column is not None:
                positions.setdefault((path, start_line, column), qn)
            key = (path, start_line)
            if key not in locations:
                locations[key] = qn
                restored += 1
        if restored:
            logger.info(
                f"Rehydrated {restored} C# type location(s) from the graph for the partial join"
            )

    def _ungroup_rehydrated_non_partials(self) -> None:
        # The registry rehydration joins every unchanged C# type to the partial
        # group of its directory and declared name, as its rows do not say
        # whether the type was declared `partial`; parsing groups only the
        # types that are. `class Box` and `class Box<T>` side by side are two
        # types, and grouped they read as one candidate for a type reference:
        # an edge an incremental sync drew and a clean index does not (#2469).
        # Only rehydrated types are judged by the graph's rows: a re-parsed
        # one's row may still describe the source before the edit.
        dp = self.factory.definition_processor
        rehydrated = dp.rehydrated_definition_paths
        if not isinstance(self.ingestor, QueryProtocol) or not any(
            len(group) > 1 and qn in rehydrated
            for qn, group in dp.csharp_partial_groups.items()
        ):
            return
        rows = self._owned_rows(
            self.ingestor.fetch_all(
                cs.CYPHER_ALL_CSHARP_TYPE_LOCATIONS,
                {cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT},
            ),
            cs.KEY_QUALIFIED_NAME,
        )
        for row in rows:
            qn = row.get(cs.KEY_QUALIFIED_NAME)
            modifiers = row.get(cs.KEY_MODIFIERS)
            if (
                isinstance(qn, str)
                and qn in rehydrated
                and isinstance(modifiers, list)
                and cs.TS_CSHARP_MODIFIER_PARTIAL not in modifiers
                and (group := dp.csharp_partial_groups.pop(qn, None)) is not None
            ):
                # In place: the list is the one `_csharp_partial_index` holds.
                group[:] = [part for part in group if part != qn]

    def _rehydrate_function_locations(self) -> None:
        # Restore function_locations for C#/Go semantic call and LINQ joins
        # (#1240). Fresh Pass-2 entries win.
        locations = self.factory.definition_processor.function_locations
        params = {cs.KEY_PROJECT_PREFIX: self.project_name + "."}
        restored = 0
        for query in (
            cs.CYPHER_ALL_FUNCTION_LOCATIONS,
            cs.CYPHER_ALL_METHOD_LOCATIONS,
        ):
            rows = self._fetch_rehydrate_rows(query, params, cs.KEY_QUALIFIED_NAME)
            if rows is None:
                return
            restored += self._restore_function_rows(rows, locations)
        if restored:
            logger.info(
                f"Rehydrated {restored} function location(s) from the persisted graph"
            )

    def _restore_function_rows(
        self, rows: list[ResultRow], locations: FunctionLocations
    ) -> int:
        restored = 0
        for row in rows:
            module_qn = self._declaring_module_qn(row)
            qn = row.get(cs.KEY_QUALIFIED_NAME)
            label = row.get(cs.KEY_LABEL)
            container = row.get(cs.KEY_CONTAINER_QN)
            start_line = _persisted_int(row.get(cs.KEY_START_LINE))
            start_col = _persisted_int(row.get(cs.KEY_START_COL))
            name_line = _persisted_int(row.get(cs.KEY_NAME_START_LINE))
            name_col = _persisted_int(row.get(cs.KEY_NAME_START_COL))
            if not (
                isinstance(module_qn, str)
                and isinstance(qn, str)
                and isinstance(label, str)
                and start_line is not None
                and start_col is not None
            ):
                continue
            record = FunctionLocation(
                label=label,
                qualified_name=qn,
                container_qn=container if isinstance(container, str) else None,
            )
            keys = {(module_qn, start_line, start_col)}
            if name_col is not None:
                # The NAME token can sit on a LATER line than the declaration
                # start (a multiline Go receiver), so the alias keys at its
                # own persisted line, never the declaration's.
                keys.add((module_qn, name_line or start_line, name_col))
            for key in keys:
                if key not in locations:
                    locations[key] = record
                    restored += 1
        return restored

    def _declaring_module_qn(self, row: ResultRow) -> object:
        # Pass 2 keys a definition by the file declaring it. A Go method in
        # another file than its receiver type hangs off the type's Module, so
        # the row's module named the wrong file: two files' methods at one
        # line and column collided on one key, and the one left out was
        # owned by no file and outlived its file's re-parse (issue #2483).
        path = row.get(cs.KEY_PATH)
        if isinstance(path, str) and path.endswith(cs.EXT_GO):
            return self._recorded_module_qn(path)
        return row.get(cs.KEY_MODULE_QN)

    def _affected_caller_keys(self, reindexed_keys: list[str]) -> list[str]:
        """Relative paths of files whose code depends on a re-indexed file.

        One level deep is complete: an affected caller's own DEFINITIONS are
        unchanged, so bindings in ITS callers cannot move. A failed read
        degrades to today's verbatim restore, never worse.
        """
        if not reindexed_keys or not isinstance(self.ingestor, QueryProtocol):
            return []
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_AFFECTED_CALLER_PATHS,
                {
                    cs.CYPHER_PARAM_PATHS: reindexed_keys,
                    cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT,
                },
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="affected callers")
            return []
        return sorted(
            {
                path
                for row in rows
                if isinstance(path := row.get(cs.KEY_CALLER_PATH), str) and path
            }
            | self._linking_document_keys(reindexed_keys)
        )

    def _dependent_keys(
        self,
        target_keys: list[str],
        stable: Mapping[str, str],
        waiters: Collection[str] = (),
    ) -> list[str]:
        """The dependents of `target_keys` the run must re-parse (issue #2531).

        All of them, except a caller of a file whose interface held (`stable`,
        file to module qn) that depends on nothing else re-indexed and holds
        only edges the inbound capture restores by name: it would bind
        exactly as it does now, so it keeps its edges, as an unchanged file
        that is no dependent at all does. `waiters` are the files this run
        re-parses because a file it adds, or a definition it gains, is what
        they were waiting for. They are targets too: unchanged on disk, but
        what they resolve against is not, so what their callers see through
        them can move (`make()` returning what a new `build()` builds).
        """
        targets = sorted({*target_keys, *waiters})
        if not stable:
            return sorted(self._affected_with_reexports(targets))
        required, settled = self._settle_stable(targets, stable, waiters)
        candidates = set(self._affected_caller_keys(sorted(settled))) - required
        reparsed = self._callers_holding_unrestorable_edges(settled, candidates)
        if kept := len(candidates) - len(reparsed):
            logger.info(
                "Kept the edges of {count} dependent caller file(s): nothing they resolve against changed",
                count=kept,
            )
        return sorted(required | reparsed)

    def _affected_with_reexports(self, target_keys: list[str]) -> set[str]:
        return (
            set(self._affected_caller_keys(target_keys))
            | self._python_reexport_dependents(target_keys)
            | self._cpp_out_of_line_dependents(target_keys)
        )

    def _cpp_out_of_line_dependents(self, seed_keys: Collection[str]) -> set[str]:
        """C++ files whose out-of-line definitions see `seed_keys` through
        other headers.

        `void Alias::run() {}` takes its class from every header its file
        reaches, so an edit to `leaf.h` can move it although the file includes
        only `facade.h` (issue #3648). The other files behind `facade.h` bind
        nothing by such a qualifier and keep their edges.
        """
        frontier = {key for key in seed_keys if key.endswith(cs.CPP_EXTENSIONS)}
        if not frontier or not isinstance(self.ingestor, QueryProtocol):
            return set()
        prefix = self.project_name + cs.SEPARATOR_DOT
        seen = set(frontier)
        try:
            while frontier:
                rows = self.ingestor.fetch_all(
                    cs.CYPHER_PYTHON_MODULE_IMPORTERS,
                    {
                        cs.CYPHER_PARAM_PATHS: sorted(frontier),
                        cs.KEY_PROJECT_NAME: self.project_name,
                        cs.KEY_PROJECT_PREFIX: prefix,
                    },
                )
                frontier = {
                    path
                    for row in rows
                    if isinstance(path := row.get(cs.KEY_CALLER_PATH), str)
                    and path.endswith(cs.CPP_EXTENSIONS)
                } - seen
                seen |= frontier
            includers = seen.difference(seed_keys)
            # A graph without the edges from a class to its methods cannot say
            # which of the includers define one outside it.
            if not includers or self._use_path_subtree_queries():
                return includers
            rows = self.ingestor.fetch_all(
                cs.CYPHER_OUT_OF_LINE_METHOD_PATHS,
                {
                    cs.CYPHER_PARAM_PATHS: sorted(includers),
                    cs.KEY_PROJECT_PREFIX: prefix,
                },
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="C++ header includers")
            return set()
        return {path for row in rows if isinstance(path := row.get(cs.KEY_PATH), str)}

    def _python_reexport_dependents(self, seed_keys: Collection[str]) -> set[str]:
        """Python files depending on `seed_keys` through chained module re-exports.

        When an intermediate Python module changes which symbol it re-exports
        (`net/deep/__init__.py` -> `net/__init__.py` -> `use.py`), `use.py` has
        no direct edge to the edited file. Walk runtime module-level `IMPORTS`
        edges and any persisted shadowed/aliased runtime re-export dependencies,
        tracking which exported names can move so consumers importing unrelated
        names from an intermediate module are not re-parsed.
        """
        py_seeds = {key for key in seed_keys if _is_python_source_key(key)}
        if not py_seeds or not isinstance(self.ingestor, QueryProtocol):
            return set()
        dirty: dict[str, set[str] | None] = dict.fromkeys(py_seeds)
        frontier = set(py_seeds)
        dependents: set[str] = set()
        prefix = self.project_name + cs.SEPARATOR_DOT
        shadowed_by_target = self._python_shadowed_reexport_rows(prefix)
        while frontier:
            try:
                rows = self.ingestor.fetch_all(
                    cs.CYPHER_PYTHON_MODULE_IMPORTERS,
                    {
                        cs.CYPHER_PARAM_PATHS: sorted(frontier),
                        cs.KEY_PROJECT_NAME: self.project_name,
                        cs.KEY_PROJECT_PREFIX: prefix,
                    },
                )
            except Exception:
                logger.warning(ls.PRUNE_QUERY_FAILED, label="python re-export callers")
                break
            next_frontier: set[str] = set()
            frontier_rows = [
                *rows,
                *(
                    row
                    for target_path in sorted(frontier)
                    for row in shadowed_by_target.get(target_path, ())
                ),
            ]
            for row in frontier_rows:
                _step_python_reexport_row(row, dirty, dependents, next_frontier)
            frontier = next_frontier
        return dependents - set(seed_keys)

    def _python_shadowed_reexport_rows(self, prefix: str) -> dict[str, list[ResultRow]]:
        """Map `target_path -> synthetic importer rows` from persisted shadowed runtime re-exports."""
        if not isinstance(self.ingestor, QueryProtocol):
            return {}
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_PYTHON_SHADOWED_REEXPORTERS,
                {
                    cs.KEY_PROJECT_NAME: self.project_name,
                    cs.KEY_PROJECT_PREFIX: prefix,
                },
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="python shadowed re-exporters")
            return {}
        parsed = _parse_shadowed_reexport_rows(rows)
        if not parsed:
            return {}
        qn_to_path = self._module_paths_by_qn({target_qn for *_, target_qn in parsed})
        by_target: dict[str, list[ResultRow]] = {}
        for caller_path, alias, imported, target_qn in parsed:
            target_path = qn_to_path.get(target_qn)
            if not target_path:
                continue
            by_target.setdefault(target_path, []).append(
                {
                    cs.KEY_CALLER_PATH: caller_path,
                    cs.KEY_TARGET_PATH: target_path,
                    cs.KEY_ALIAS: alias,
                    cs.KEY_IMPORTED_NAME: imported,
                    cs.KEY_IMPORT_SCOPE: None,
                }
            )
        return by_target

    def _module_paths_by_qn(self, qns: set[str]) -> dict[str, str]:
        if not qns or not isinstance(self.ingestor, QueryProtocol):
            return {}
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_MODULE_PATHS_BY_QN,
                {cs.CYPHER_PARAM_QNS: sorted(qns)},
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="python re-export module paths")
            return {}
        return {
            qn: path
            for row in rows
            if isinstance(qn := row.get(cs.KEY_QUALIFIED_NAME), str)
            and isinstance(path := row.get(cs.KEY_PATH), str)
            and path
        }

    def _settle_stable(
        self,
        target_keys: list[str],
        stable: Mapping[str, str],
        waiters: Collection[str],
    ) -> tuple[set[str], dict[str, str]]:
        """The dependents the unstable targets force, and what is left of
        `stable` once every stable file among them counts as unstable too.

        A stable file's own source keeps its fingerprint, but what its callers
        see through it can still move: `make()` returns whatever `build()`
        returns, so a `build()` changed in the same run changes
        `make().method()` in every caller of `make`, none of which calls
        `build`. A stable file re-parsed because of another file of the run
        (a dependent of an unstable target, a waiter) is therefore unstable
        for its own callers, and so on down the chain until nothing moves.
        """
        settled = dict(stable)
        required = set(waiters)
        frontier = [key for key in target_keys if key not in settled]
        while frontier or required & settled.keys():
            required.update(self._affected_with_reexports(frontier))
            frontier = sorted(required & settled.keys())
            for key in frontier:
                del settled[key]
        return required, settled

    def _callers_holding_unrestorable_edges(
        self, stable: Mapping[str, str], candidates: set[str]
    ) -> set[str]:
        """The `candidates` that must re-parse anyway; all of them when the
        edges between them and the stable files cannot be read."""
        if not candidates or not isinstance(self.ingestor, QueryProtocol):
            return candidates
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_INTERFACE_BOUNDARY_EDGES,
                {
                    cs.CYPHER_PARAM_PATHS: sorted(stable),
                    cs.CYPHER_PARAM_CALLERS: sorted(candidates),
                },
            )
        except Exception:
            logger.warning(
                "Could not read the edges between re-indexed files and their callers; every dependent caller is re-parsed."
            )
            return candidates
        try:
            sources = self.ingestor.fetch_all(
                cs.CYPHER_INTERFACE_FLOW_SOURCE_PATHS,
                {cs.CYPHER_PARAM_PATHS: sorted(stable)},
            )
        except Exception:
            logger.warning(
                "Could not read which re-indexed files invoke callables other files pass in; every dependent caller is re-parsed."
            )
            return candidates
        return callers_to_reparse(rows, candidates, stable, sources)

    def _interface_stable_modules(
        self, sources: Iterable[tuple[Path, str, bytes]]
    ) -> dict[str, str]:
        """{file key: module qn} of the re-indexed `sources` whose new bytes
        keep the interface fingerprint the graph stored for them.

        Empty on a full build (every file re-parses anyway) and while a
        capture group outside the ones the fingerprint models is enabled.
        """
        if self._is_full_build or (self.capture.enabled_rels - cs.INTERFACE_SKIP_RELS):
            return {}
        fresh = self._interface_fingerprints(sources)
        if not fresh or not isinstance(self.ingestor, QueryProtocol):
            return {}
        prefix = self.project_name + cs.SEPARATOR_DOT
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_INTERFACE_FINGERPRINTS,
                {
                    cs.CYPHER_PARAM_PATHS: sorted(fresh),
                    cs.KEY_PROJECT_PREFIX: prefix,
                    cs.KEY_PROJECT_NAME: self.project_name,
                },
            )
        except Exception:
            logger.warning(
                "Could not read the stored interface fingerprints; every dependent caller is re-parsed."
            )
            return {}
        longer_projects = [
            name for name in self._registered_project_names() if name.startswith(prefix)
        ]
        return stable_interface_modules(rows, fresh, longer_projects)

    def _interface_fingerprints(
        self, sources: Iterable[tuple[Path, str, bytes]]
    ) -> dict[str, str]:
        """The interface fingerprint of each of `sources` that has one, by its
        key: the Python files' together on the engine where it reads the
        run's, every other through py-tree-sitter."""
        fingerprinted = INTERFACE_LANGUAGES - _semantic_frontend_languages(
            self.python_frontend
        )
        python: list[tuple[str, bytes]] = []
        found: dict[str, str | None] = {}
        for path, key, data in sources:
            language = self._tree_sitter_language(path)
            if language is None or language not in fingerprinted:
                continue
            if language == cs.SupportedLanguage.PYTHON and self._python_read_by_engine:
                python.append((key, data))
            else:
                found[key] = self._parsed_interface_fingerprint(path, data, language)
        if python:
            read = python_engine.python_interfaces(self.repo_path, python)
            found |= zip((key for key, _ in python), read, strict=True)
        return {key: value for key, value in found.items() if value}

    def _parsed_interface_fingerprint(
        self, path: Path, data: bytes, language: cs.SupportedLanguage
    ) -> str | None:
        """The interface fingerprint of `data` parsed as the run will parse
        it, or None when its language has no parser."""
        if (language_queries := self.queries.get(language)) is None or (
            parser := language_queries.get(cs.KEY_PARSER)
        ) is None:
            return None
        tree = parse_with_preproc_recovery(
            parser, grammar_bytes(data, language, path), language
        )
        return interface_fingerprint(tree.root_node, language)

    def _linking_document_keys(self, reindexed_keys: list[str]) -> set[str]:
        """Documents whose links end in a re-indexed or deleted file.

        A link that names a heading ends at its Section, which the linked
        document's re-parse recreates without the edge; a link to a deleted
        file has lost its File and is now broken. Re-parsing the linking
        document re-resolves both, as a clean index would (issue #2458). A
        link to a File that still exists needs nothing: the node, and the
        edge with it, outlive its file's re-parse.
        """
        if not isinstance(self.ingestor, QueryProtocol):
            return set()
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_LINKING_DOCUMENT_PATHS,
                {
                    cs.CYPHER_PARAM_PATHS: reindexed_keys,
                    cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT,
                },
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="linking documents")
            return set()
        return {
            path
            for row in rows
            if isinstance(path := row.get(cs.KEY_CALLER_PATH), str)
            and path
            and (
                row.get(cs.KEY_TARGET_LABEL) == cs.NodeLabel.SECTION
                or not (
                    isinstance(target := row.get(cs.KEY_TARGET_PATH), str)
                    and (self.repo_path / target).is_file()
                )
            )
        }

    def _module_names_for(self, keys: list[str]) -> list[str]:
        """Import spellings a file could be named by, from its relative path.

        `pkg/util.py` can be imported as `pkg.util` or, from a sibling, as
        `util`, and the unresolved edge records whichever the source wrote.
        Both are offered so either spelling matches.
        """
        names: set[str] = set()
        for key in keys:
            path = PurePosixPath(key)
            parts = list(path.parent.parts)
            stem = path.stem
            directory_stem = cs.DIRECTORY_MODULE_STEM_BY_EXT.get(path.suffix)
            if not stem or (directory_stem is not None and stem == directory_stem):
                # A directory-module entry point is named by its DIRECTORY:
                # `pkg`, and `a.b.pkg` from the root -- never `pkg.pkg`, which
                # is what keeping the stem in the dotted form produces.
                #
                # Matched WITH the extension: `index.py` and `mod.py` are
                # ordinary Python modules imported by those names, and treating
                # every `index`/`mod` stem as a directory module leaves them
                # with no importable name at all.
                if not parts:
                    # The directory-module rule needs a DIRECTORY. At the
                    # repository root there is none, so the file is an
                    # ordinary module named by its own stem: a sibling writes
                    # `./index`, and that spelling is what an unresolved edge
                    # records. Dropping it left a root-level entry point with
                    # no name at all, so a waiter on it was never re-parsed --
                    # the exact failure this lookup exists to close.
                    #
                    # Offering a name nothing waits on costs one redundant
                    # re-parse; withholding one costs the unresolved edge
                    # forever, so the tie breaks towards offering it.
                    if stem:
                        names.add(stem)
                    continue
                stem = parts.pop()
            names.add(stem)
            dotted = cs.SEPARATOR_DOT.join([*parts, stem])
            if dotted:
                names.add(dotted)
        return sorted(names)

    def _unresolved_importer_keys(self, present_keys: list[str]) -> list[str]:
        """Files whose UNRESOLVED import names one of `present_keys`.

        The inbound-edge lookup cannot see these: a file created by this call
        has no inbound edges, so an importer that referenced its path before it
        existed keeps a dangling IMPORTS edge and is never re-parsed, leaving
        the scoped path diverging from a clean index (issue #1682).

        A failed read degrades to the previous behaviour, never worse.
        """
        if not present_keys or not isinstance(self.ingestor, QueryProtocol):
            return []
        module_names = self._module_names_for(present_keys)
        if not module_names:
            return []
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_UNRESOLVED_IMPORTER_PATHS,
                {
                    cs.CYPHER_PARAM_MODULE_NAMES: module_names,
                    cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT,
                },
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="unresolved importers")
            return []
        return sorted(
            {
                path
                for row in rows
                if isinstance(path := row.get(cs.KEY_CALLER_PATH), str) and path
            }
            | self._specifier_waiter_keys(present_keys)
            | self._broken_link_waiter_keys(present_keys)
        )

    def _systemverilog_waiters(
        self, keys: Iterable[str], eligible: Iterable[str] | None = None
    ) -> set[str]:
        # Design units occupy one namespace regardless of directory or file
        # stem. A new declaration can make an existing instantiation ambiguous
        # even when no edge leads from the caller to the edited file.
        if not any(key.endswith(cs.SYSTEMVERILOG_EXTENSIONS) for key in keys):
            return set()
        if eligible is None:
            self.factory.import_processor.reset_systemverilog()
            eligible = (key for _, key in self._walked_files())
        elif self._is_full_build:
            return set()
        return {key for key in eligible if key.endswith(cs.SYSTEMVERILOG_EXTENSIONS)}

    def _lua_annotation_waiters(
        self, keys: Iterable[str], eligible: Iterable[str] | None = None
    ) -> set[str]:
        # LuaLS classes are workspace globals. A newly annotated table can
        # redirect callers that had no edge to this file before the edit.
        if (
            self._is_full_build
            or settings.LUA_FRONTEND != cs.LuaFrontend.LUALS
            or not any(key.endswith(cs.EXT_LUA) for key in keys)
        ):
            return set()
        if eligible is None:
            eligible = (key for _, key in self._walked_files())
        return {key for key in eligible if key.endswith(cs.EXT_LUA)}

    def _dart_package_waiters(self, keys: Iterable[str]) -> set[str]:
        """Dart importers whose `package:` import a pubspec change moved
        (issue #3278 review).

        A pubspec's `name:` is what `package:<name>/...` resolves by, so
        adding, deleting or renaming one moves an import between a project
        module and an external package while the importer is unchanged on
        disk, and no edge leads from it to the pubspec for the dependents
        lookup to follow. Each stored `package:` edge is resolved again
        against the map on disk now; only an importer whose target moved
        re-parses, so an edit that keeps the name (a dependency bump) sends
        none. A failed read degrades to the previous behaviour, never worse.
        """
        if self._is_full_build or not isinstance(self.ingestor, QueryProtocol):
            return set()
        if all(PurePosixPath(key).name != cs.DEP_FILE_PUBSPEC for key in keys):
            return set()
        import_processor = self.factory.import_processor
        # A scoped re-ingest resets the map only when it deletes the old
        # subtrees, after this lookup; the map judged must be the new one.
        import_processor.reset_dart_path_caches()
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_PACKAGE_URI_IMPORTS,
                {
                    cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT,
                    cs.CYPHER_PARAM_URI_PREFIX: cs.DART_SCHEME_PACKAGE,
                },
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="Dart package importers")
            return set()
        return {
            path
            for row in rows
            if isinstance(path := row.get(cs.KEY_CALLER_PATH), str)
            and path.endswith(cs.DART_EXT)
            and isinstance(uri := row.get(cs.KEY_IMPORTED_NAME), str)
            and isinstance(from_qn := row.get(cs.KEY_FROM_QN), str)
            and import_processor.dart_import_target(uri, from_qn)
            != row.get(cs.KEY_TO_QN)
        }

    def _lean_lakefile_waiters(self, keys: Iterable[str]) -> set[str]:
        """Every Lean file, when a lakefile is added, deleted or edited.

        A lakefile marks a source root an `import` resolves under
        (parsers.lean.names), so one appearing or going moves an import
        between a project module and an external one, or settles one that
        named two files and so had no edge, while the importer is unchanged
        on disk and no edge leads from it to the lakefile. Lakefiles change
        rarely, so every Lean file re-parses. A failed read degrades to the
        previous behaviour, never worse.
        """
        if self._is_full_build or not isinstance(self.ingestor, QueryProtocol):
            return set()
        if all(PurePosixPath(key).name not in cs.LEAN_LAKEFILES for key in keys):
            return set()
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_LEAN_MODULES,
                {cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT},
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="Lean modules")
            return set()
        # `svc.` also selects `svc.v2`'s modules (issue #1970).
        waiters = {
            path
            for row in self._owned_rows(rows, cs.KEY_QUALIFIED_NAME)
            if isinstance(path := row.get(cs.KEY_CALLER_PATH), str)
            and path.endswith(cs.EXT_LEAN)
        }
        # With the registry unread, ownership falls back to the prefix rule,
        # which passes `svc.v2`'s modules as `svc`'s: wait on none, as when
        # the lookup itself fails.
        return set() if self._registry_unread else waiters

    def _python_layout_waiters(
        self, came_or_went: Collection[str], edited: Iterable[str]
    ) -> set[str]:
        """The Python files whose imports may lead elsewhere since the last
        run, because a package, a source root or a top-level name came or
        went (`python_layout.py`).

        Such a file is unchanged, and no edge leads from it to the
        `__init__.py` or the `pyproject.toml` that moved its import. A failed
        read aborts before any delete, as one of the JS/TS rules does: the
        change is not seen again.
        """
        if self._is_full_build or not (
            any(
                PurePosixPath(key).name == cs.DEP_FILE_PYPROJECT
                for key in (*came_or_went, *edited)
            )
            or self._may_move_python_layout(came_or_went)
        ):
            return set()
        import_processor = self.factory.import_processor
        import_processor.reset_python_layout()
        layout = import_processor.python_layout
        self._pending_python_layout = layout
        moved = moved_names(
            self._last_python_layout(),
            layout,
            [key for key in came_or_went if key.endswith(cs.PY_EXTENSIONS)],
            self.project_name,
        )
        if moved is not None and not moved:
            return set()
        try:
            rows = self._project_module_rows()
        except Exception as exc:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="Python modules")
            raise RuntimeError(ls.REINGEST_MODULE_PATHS_UNKNOWN) from exc
        if self._registry_unread:
            raise RuntimeError(ls.REINGEST_MODULE_PATHS_UNKNOWN)
        paths = {
            path
            for row in rows
            if isinstance(path := row.get(cs.KEY_PATH), str)
            and path.endswith((*cs.PY_EXTENSIONS, cs.EXT_IPYNB))
        }
        if moved is None:
            return paths
        return {path for path in paths if self._may_import(path, moved)}

    def _may_import(self, key: str, names: frozenset[str]) -> bool:
        path = self._member_file_on_disk(key)
        if path is None:
            return False
        try:
            data = _read_bytes(path)
        except OSError:
            # Re-parsed, or marked for the next sync when it still cannot be
            # read then.
            return True
        # A notebook's JSON may hold a whole cell on one line.
        text = (
            notebook_source_text(data)
            if is_notebook_path(path)
            else data.decode(cs.ENCODING_UTF8, errors="replace")
        )
        return text is not None and imports_any_of(text, names)

    def _may_move_python_layout(self, came_or_went: Iterable[str]) -> bool:
        """Whether files that came or went can move a Python import: Python
        files, or a file with which a folder that answers for its own name
        came or went, since `import docs` means it whatever it holds."""
        folders: set[str] = set()
        for key in came_or_went:
            if key.endswith(cs.PY_EXTENSIONS):
                return True
            folder = key.rpartition(cs.SEPARATOR_SLASH)[0]
            while folder and folder not in folders:
                folders.add(folder)
                folder = folder.rpartition(cs.SEPARATOR_SLASH)[0]
        if not folders or (last := self._last_python_layout()) is None:
            return False
        return any(
            held != (self.repo_path / folder).is_dir()
            for folder, held in _importable_folders(folders, last)
        )

    def _last_python_layout(self) -> PythonLayout | None:
        """The layout this project's graph was written by, as the last run to
        write it left it, in this process or another."""
        path = _python_layout_file(self.state_dir, self.project_name)
        try:
            kept = layout_from_json(
                loads_json(path.read_text(encoding=cs.ENCODING_UTF8))
            )
        except (OSError, ValueError):
            kept = None
        return kept or self._written_python_layout

    def _note_python_layout(self, parsed: Iterable[str]) -> None:
        """Keep the layout with this run's graph when the run read every file
        again, so that all of it follows the layout."""
        if (self._is_full_build or self._parser_changed) and any(
            key.endswith(cs.PY_EXTENSIONS) for key in parsed
        ):
            self._pending_python_layout = self.factory.import_processor.python_layout

    def _keep_python_layout(self) -> None:
        layout = self._pending_python_layout
        self._pending_python_layout = None
        if layout is None or self._single_file is not None:
            return
        self._written_python_layout = layout
        path = _python_layout_file(self.state_dir, self.project_name)
        try:
            _replace_state_file(path, json.dumps(layout_as_json(layout)))
        except OSError:
            # An older layout left there would be taken for this one.
            with suppress(OSError):
                path.unlink(missing_ok=True)

    def _js_resolution_config_waiters(self, keys: Iterable[str]) -> set[str]:
        """Every JS/TS file, when a file the JS/TS resolution rules are read
        from is added, deleted or edited.

        A tsconfig's `paths` and `baseUrl` (its own or one an `extends`
        chain inherits) and a package.json's `name` and `exports` decide
        which module a bare specifier names, so changing one moves an import
        while the importer is unchanged on disk and no edge leads from it to
        the config. The rules are read again first, as a fresh index reads
        them. A `paths` alias reaches every importer whatever config defines
        it, and a package name every importer in the repository, so every
        JS/TS file re-parses; a sync that changes none of these files reads
        and re-parses nothing more. A failed read degrades to the previous
        behaviour, never worse.
        """
        # A full build reads the rules again in `_process_files` and
        # re-parses every file anyway.
        if self._is_full_build:
            return set()
        import_processor = self.factory.import_processor
        if not any(import_processor.reads_js_resolution_config(key) for key in keys):
            return set()
        if not isinstance(self.ingestor, QueryProtocol):
            import_processor.reset_js_resolution_rules()
            self._js_resolution_rules_refreshed = True
            return set()
        try:
            rows = self._project_module_rows()
        except Exception as exc:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="JS/TS modules")
            raise RuntimeError(ls.REINGEST_MODULE_PATHS_UNKNOWN) from exc
        if self._registry_unread:
            raise RuntimeError(ls.REINGEST_MODULE_PATHS_UNKNOWN)
        import_processor.reset_js_resolution_rules()
        self._js_resolution_rules_refreshed = True
        return {
            path
            for row in rows
            if isinstance(path := row.get(cs.KEY_PATH), str)
            and PurePosixPath(path).suffix in cs.JS_TS_ALL_EXTENSIONS
        }

    def _module_instance_waiters(self, keys: Iterable[str]) -> set[str]:
        """JS/TS and Dart files holding a module-level variable whose class,
        or whose factory, is in one of the edited or deleted `keys` (issue
        #3115).

        `store.save()` in a file that imports `const store = Store.create()`
        runs what `Store` declares, and no edge leads from that file to
        `Store`'s. The file holding `store` is unchanged too, so it joins as a
        waiter, whose own importers re-parse with it."""
        suffixes = {*cs.JS_TS_ALL_EXTENSIONS, cs.DART_EXT}
        targets = sorted(key for key in keys if PurePosixPath(key).suffix in suffixes)
        if (
            self._is_full_build
            or not targets
            or not isinstance(self.ingestor, QueryProtocol)
        ):
            return set()
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_PYTHON_MODULE_IMPORTERS,
                {
                    cs.CYPHER_PARAM_PATHS: targets,
                    cs.KEY_PROJECT_NAME: self.project_name,
                    cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT,
                },
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="module instance holders")
            return set()
        names: dict[str, set[str]] = {}
        for row in rows:
            path = row.get(cs.KEY_CALLER_PATH)
            if isinstance(path, str) and PurePosixPath(path).suffix in suffixes:
                names.setdefault(path, set()).update(
                    name
                    for key in (cs.KEY_ALIAS, cs.KEY_IMPORTED_NAME)
                    if isinstance(name := row.get(key), str)
                )
        importers = [path for path in names if path not in targets]
        dart = {path for path in importers if self._is_dart_instance_holder(path)}
        return dart | self._js_ts_instance_holders(importers, names)

    def _js_ts_instance_holders(
        self, importers: Iterable[str], names: Mapping[str, AbstractSet[str]]
    ) -> set[str]:
        """The JS/TS files of `importers` holding a variable that one of the
        `names` each imports types."""
        asked = [
            (path, language, names[path])
            for path in importers
            if (language := get_language_for_extension(PurePosixPath(path).suffix))
            in cs.JS_TS_LANGUAGES
            and self._member_file_on_disk(path) is not None
        ]
        if not asked:
            return set()
        holds = engine_frame.require_engine().js_ts_instance_holders(
            self.repo_path, asked
        )
        return {path for (path, _, _), held in zip(asked, holds, strict=True) if held}

    def _is_dart_instance_holder(self, key: str) -> bool:
        # A Dart import brings in every name of the file, so none is written
        # to compare with.
        queries = self.queries.get(cs.SupportedLanguage.DART)
        path = self._member_file_on_disk(key) if key.endswith(cs.DART_EXT) else None
        if path is None or not queries:
            return False
        try:
            root = (
                queries[cs.KEY_PARSER]
                .parse(
                    read_checkout_bytes(
                        self.repo_path, path, allow_in_root_symlinks=False
                    )
                )
                .root_node
            )
        except OSError:
            return False
        dart = self.factory.type_inference.dart_type_inference
        return bool(dart.module_variable_types(root))

    def _go_variable_waiters(
        self, changed: Iterable[tuple[str, bytes]], deleted: Iterable[str]
    ) -> set[str]:
        """Files whose calls through a variable of another Go package a change
        may move (issue #3931).

        `p.Hook()` runs the function `var Hook = f` names, until any file of
        the package assigns to it. The call's edge ends at the function, so
        none leads from the caller to the file that names or assigns it."""
        sources = {key: data for key, data in changed if key.endswith(cs.EXT_GO)}
        folders = _go_package_dirs({*sources, *deleted})
        if self._is_full_build or not folders:
            return set()
        queries = self.queries.get(cs.SupportedLanguage.GO)
        parser = queries.get(cs.KEY_PARSER) if queries else None
        if parser is None:
            return set()
        names: set[str] = set()
        moved: list[str] = []
        for folder in folders:
            here = {
                key: data
                for key, data in sources.items()
                if PurePosixPath(key).parent.as_posix() == folder
            }
            beside = self._go_sources_beside(folder, sources)
            held, touched = go_sources.exported_functions(
                here, beside, lambda source: parser.parse(source).root_node
            )
            names |= held
            if touched:
                moved += [*here, *beside]
        return {*self._waiters_of(names), *self._affected_caller_keys(sorted(moved))}

    def _go_sources_beside(
        self, folder: str, known: Collection[str]
    ) -> dict[str, bytes]:
        """The Go files on disk in `folder` but those of `known`; one that
        cannot be read is left out, as the parse leaves it out."""
        sources: dict[str, bytes] = {}
        for path in sorted((self.repo_path / folder).glob(f"*{cs.EXT_GO}")):
            key = cached_relative_path(path, self.repo_path).as_posix()
            if key in known or self._member_file_on_disk(key) is None:
                continue
            with suppress(OSError):
                sources[key] = read_checkout_bytes(
                    self.repo_path, path, allow_in_root_symlinks=False
                )
        return sources

    def _julia_nested_scope_waiters(self, deleted_keys: Collection[str]) -> set[str]:
        """Julia files holding a nested `module` whose scope key a deleted file
        owned (issue #3837).

        A nested `module B` in `src/a.jl` keys its imports under `demo.src.a.B`,
        which the file module `src/a/B.jl` shadows while it exists. Deleting
        `src/a/B.jl` hands that key to `src/a.jl`, whose calls inside `module B`
        need re-resolving against its own bindings even though no graph edge
        links `src/a.jl` to `src/a/B.jl`.
        """
        if self._is_full_build or not deleted_keys:
            return set()
        deleted_set = set(deleted_keys)
        gone_qns = self._deleted_module_qns(deleted_set)
        candidates = self._julia_nested_scope_candidates(gone_qns, deleted_set)
        if not candidates:
            return set()
        return {
            key
            for key, (path, chains) in candidates.items()
            if self._julia_file_has_nested_module(path, chains)
        }

    def _deleted_module_qns(self, deleted_keys: set[str]) -> set[str]:
        qns = {base_module_qn(Path(key), self.project_name) for key in deleted_keys}
        deleted_paths = {self.repo_path / key for key in deleted_keys}
        dp = self.factory.definition_processor
        qns.update(
            qn
            for qn, path in dp.module_qn_to_file_path.items()
            if path in deleted_paths
        )
        return qns

    def _julia_nested_scope_candidates(
        self, gone_qns: set[str], deleted_keys: set[str]
    ) -> dict[str, tuple[Path, set[tuple[str, ...]]]]:
        project_prefix = self.project_name + cs.SEPARATOR_DOT
        module_paths = self.factory.definition_processor.module_qn_to_file_path
        candidates: dict[str, tuple[Path, set[tuple[str, ...]]]] = {}
        for gone_qn in gone_qns:
            for ancestor_qn, chain in _strict_qn_prefixes(gone_qn, project_prefix):
                path = self._julia_ancestor_path(
                    ancestor_qn, project_prefix, module_paths
                )
                if path is None:
                    continue
                key = cached_relative_path(path, self.repo_path).as_posix()
                if key in deleted_keys:
                    continue
                candidates.setdefault(key, (path, set()))[1].add(chain)
        return candidates

    def _julia_ancestor_path(
        self,
        ancestor_qn: str,
        project_prefix: str,
        module_paths: Mapping[str, Path],
    ) -> Path | None:
        if (path := module_paths.get(ancestor_qn)) is not None:
            if path.suffix != cs.EXT_JL:
                return None
            try:
                key = cached_relative_path(path, self.repo_path).as_posix()
            except ValueError:
                return None
            return self._member_file_on_disk(key)
        rel = PurePosixPath(*ancestor_qn[len(project_prefix) :].split(cs.SEPARATOR_DOT))
        # Removing a root dotfile such as .cgrignore leaves an empty
        # first segment. It cannot name a Julia module.
        if not rel.name:
            return None
        return self._member_file_on_disk(rel.with_suffix(cs.EXT_JL).as_posix())

    def _julia_file_has_nested_module(
        self, path: Path, chains: Collection[tuple[str, ...]]
    ) -> bool:
        if (cached := self.ast_cache.peek(path)) is not None:
            return _julia_has_nested_module(cached[0], chains)
        lang_queries = self.queries.get(cs.SupportedLanguage.JULIA)
        parser = lang_queries.get(cs.KEY_PARSER) if lang_queries else None
        if parser is None:
            return False
        try:
            raw = read_checkout_bytes(
                self.repo_path, path, allow_in_root_symlinks=False
            )
        except OSError:
            return False
        return _julia_has_nested_module(parser.parse(raw).root_node, chains)

    def _unresolved_reference_waiters(
        self,
        added: list[tuple[str, bytes]],
        modified: list[tuple[str, bytes]] | None = None,
        deleted: Collection[str] = (),
    ) -> list[str]:
        """Files whose recorded unresolved references an ADDED file, or a
        definition a MODIFIED file gained, satisfies.

        Offered per added file: its module qn (a dropped `from .base import`
        recorded the guessed qn), its import spellings, every suffix of its
        path (a quoted include is recorded as a repository path suffix), and
        the simple names it defines (a base class or a callee is recorded by
        its written name); a Rust `use` records the whole path, matched under
        the module qn as a prefix. A modified file offers only the simple
        names it defines now and did not before (a Go or Java caller of a
        same-package function has no edge into the file that gains it; bot
        review on PR #1979). A PHP name also moves when a declaration of it
        goes: one of two leaves the other to bind (PR #4234 review). A failed
        read degrades to the previous behaviour, never worse (issue #1568).
        """
        if not isinstance(self.ingestor, QueryProtocol):
            return []
        names: set[str] = set(self._module_names_for([key for key, _b in added]))
        prefixes: set[str] = set()
        for key, file_bytes in added:
            module_qn = base_module_qn(Path(key), self.project_name)
            names.add(module_qn)
            prefixes.add(f"{module_qn}{cs.SEPARATOR_DOT}")
            parts = PurePosixPath(key).parts
            names.update(cs.SEPARATOR_SLASH.join(parts[i:]) for i in range(len(parts)))
            defined = self._defined_simple_names(key, file_bytes)
            names |= defined | _php_property_names(defined)
        gone = [key for key in deleted if key.endswith(cs.PHP_EXTENSIONS)]
        if modified or gone:
            self._add_moved_names(names, modified or [], gone)
        return self._waiters_of(names, prefixes)

    def _waiters_of(
        self, names: Collection[str], prefixes: Collection[str] = ()
    ) -> list[str]:
        """The files whose recorded unresolved references are one of `names`,
        or a name under one of `prefixes`. A failed read finds none."""
        if not (names or prefixes) or not isinstance(self.ingestor, QueryProtocol):
            return []
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_UNRESOLVED_REFERENCE_WAITERS,
                {
                    cs.CYPHER_PARAM_NAMES: sorted(names),
                    cs.CYPHER_PARAM_PREFIXES: sorted(prefixes),
                    cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT,
                    # The root module (`__init__.py`, `mod.rs`) IS the
                    # project name, not under its prefix (bot review).
                    cs.KEY_PROJECT_NAME: self.project_name,
                },
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="unresolved references")
            return []
        return sorted(
            {
                path
                for row in rows
                if isinstance(path := row.get(cs.KEY_CALLER_PATH), str) and path
            }
        )

    def _fixture_waiters(
        self, entries: list[tuple[str, bytes]], held: Collection[str]
    ) -> set[str]:
        """The test files whose fixtures a changed `conftest.py`, or a module
        one imports from, may now provide (`fixture_waiters.py`). A failed
        read finds none, as in the lookups beside this one."""
        changed = {
            key: data
            for key, data in entries
            if key.endswith(cs.EXT_PY) and key not in held
        }
        if not changed or not isinstance(self.ingestor, QueryProtocol):
            return set()
        try:
            serving = conftests_serving(
                changed,
                self._python_project_rows(
                    cs.CYPHER_CONFTESTS_IMPORTING,
                    cs.KEY_CALLER_QN,
                    {cs.CYPHER_PARAM_PATHS: sorted(changed)},
                ),
            )
            if not serving:
                return set()
            requests = fixture_requests(
                self._python_project_rows(cs.CYPHER_FIXTURE_REQUESTS, cs.KEY_CALLER_QN)
            )
            tests = self._python_project_rows(
                cs.CYPHER_PYTEST_FUNCTIONS, cs.KEY_QUALIFIED_NAME
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="fixture requests")
            return set()
        parser = self.parsers[cs.SupportedLanguage.PYTHON]
        waiters: set[str] = set()
        for key, conftest in serving:
            offered = offered_fixtures(parser.parse(changed[key]).root_node)
            folder = folder_prefix(conftest)
            waiters |= rebound_requests(key, folder, offered, requests)
            waiters |= tests_under(folder, offered, tests)
            waiters.update(
                path
                for path in self._fixture_name_waiters(offered)
                if path.startswith(folder)
            )
        return waiters

    def _fixture_name_waiters(self, offered: OfferedFixtures) -> list[str]:
        """The files that requested one of `offered` and found no fixture."""
        if offered.everything:
            return self._waiters_of((), (cs.PYTEST_WAITING_PREFIX,))
        return self._waiters_of(
            {cs.PYTEST_WAITING_PREFIX + name for name in offered.names}
        )

    def _python_project_rows(
        self, query: str, owner_key: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        prefix = self.project_name + cs.SEPARATOR_DOT
        return self._owned_rows(
            self._graph_rows(query, {cs.KEY_PROJECT_PREFIX: prefix, **(params or {})}),
            owner_key,
        )

    def _add_moved_names(
        self, names: set[str], modified: list[tuple[str, bytes]], gone: list[str]
    ) -> None:
        """Offer the names each modified file defines and did not before, and
        the PHP declared names it or one of the `gone` files no longer does."""
        known = self._known_simple_names_by_path(
            [*(key for key, _b in modified), *gone]
        )
        lost: set[str] = set().union(*(known.get(key, ()) for key in gone))
        for key, file_bytes in modified:
            had = known.get(key, set())
            if "*" in had:
                continue
            defined = self._defined_simple_names(key, file_bytes)
            names |= (defined - had) | _php_property_names(defined)
            lost |= had - defined
        names.update(name for name in lost if name.startswith(cs.SEPARATOR_BACKSLASH))
        names |= _php_property_names(lost)

    def _known_simple_names_by_path(self, keys: list[str]) -> dict[str, set[str]]:
        """The simple names of the definitions the graph holds per file, so a
        modified file's GAINED definitions can be told from the ones it had.
        A failed read marks every file fully known: nothing extra is offered."""
        known: dict[str, set[str]] = {}
        prefix = self.project_name + cs.SEPARATOR_DOT
        # The query excludes rows a longer project (`proj.sub`) owns, the
        # scoping `structural_delta.snapshot` passes too; without the list
        # Memgraph rejects the read on every incremental sync (issue #2392).
        longer_project_prefixes = [
            name for name in self._registered_project_names() if name.startswith(prefix)
        ]
        try:
            rows = self._graph_rows(
                cq.CYPHER_DELTA_DEFINITIONS,
                {
                    cs.KEY_PROJECT_PREFIX: prefix,
                    cs.KEY_LONGER_PROJECT_PREFIXES: longer_project_prefixes,
                    cs.CYPHER_PARAM_PATHS: keys,
                },
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="known definitions")
            return {key: {"*"} for key in keys}
        for row in rows:
            qn, path = row.get(cs.KEY_QUALIFIED_NAME), row.get(cs.KEY_PATH)
            if not isinstance(qn, str) or not isinstance(path, str):
                continue
            simple = qn.rsplit(cs.SEPARATOR_DOT, 1)[-1].split(cs.CHAR_PAREN_OPEN, 1)[0]
            held = known.setdefault(path, set())
            held.add(qn_markers.strip_dup_marker(simple))
            if (
                path.endswith(cs.PHP_EXTENSIONS)
                and row.get(cs.KEY_LABEL) in _PHP_DECLARED_LABELS
                and isinstance(name := row.get(cs.KEY_NAME), str)
            ):
                namespace = row.get(cs.KEY_NAMESPACE)
                held.add(
                    _php_declared_name(
                        namespace if isinstance(namespace, str) else None, name
                    )
                )
        return known

    def _dispatch_dependent_keys(
        self,
        added: list[tuple[str, bytes]],
        modified: list[tuple[str, bytes]],
        deleted: Collection[str] = (),
    ) -> list[str]:
        """Files whose CALLS edges a dispatch change rebinds (issue #3338).

        A new subclass override or Protocol conformer changes the
        dispatch target set of unchanged callers, with no edge pointing
        at the new file and no unresolved reference for the waiter
        lookups to follow. The callers are found from the OLD graph,
        before the changed files' subtrees are deleted: the hierarchy
        and method sets the new bytes are judged against, and the CALLS
        edges into the targets the dispatch set gained or lost. The
        dependency set is the union of the old and the new state, so a
        removal prunes its callers' edges instead of orphaning them.

        Callers enter through the `waiters` sets of both incremental
        paths, which re-parse unconditionally: the interface-fingerprint
        skip (issue #2531) can never retain a dispatch caller's edges,
        because the skip is consulted only for dependents of a file
        whose interface held, and a dispatch dependent is queued for
        what a DIFFERENT file gained or lost. No fingerprint is read
        or written here, and unchanged files keep theirs. A failed read
        degrades to the previous behaviour, never worse.
        """
        entries = [
            (key, data) for key, data in (*added, *modified) if key.endswith(cs.EXT_PY)
        ]
        deleted_keys = [key for key in deleted if key.endswith(cs.EXT_PY)]
        changed_keys = [key for key, _data in entries] + deleted_keys
        if not changed_keys or not isinstance(self.ingestor, QueryProtocol):
            return []
        scanned_files = [
            ScannedFile(
                key,
                base_module_qn(Path(key), self.project_name),
                PurePosixPath(key).name in cs.PY_PACKAGE_INIT_FILES,
                classes,
                imports,
            )
            for key, data in entries
            for classes, imports in [scan_python_classes(data)]
        ]
        prefix = self.project_name + cs.SEPARATOR_DOT
        longer_project_prefixes = [
            name for name in self._registered_project_names() if name.startswith(prefix)
        ]
        try:
            old_rows = self._graph_rows(
                cq.CYPHER_DELTA_DEFINITIONS,
                {
                    cs.KEY_PROJECT_PREFIX: prefix,
                    cs.KEY_LONGER_PROJECT_PREFIXES: longer_project_prefixes,
                    cs.CYPHER_PARAM_PATHS: changed_keys,
                },
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="dispatch definitions")
            return []
        old_classes: dict[str, str] = {}
        old_methods: dict[str, set[str]] = {}
        for row in old_rows:
            qn = row.get(cs.KEY_QUALIFIED_NAME)
            path = row.get(cs.KEY_PATH)
            label = row.get(cs.KEY_LABEL)
            if not isinstance(qn, str) or not isinstance(path, str):
                continue
            if label in (cs.NodeLabel.CLASS.value, cs.NodeLabel.INTERFACE.value):
                old_classes[qn] = path
            elif label == cs.NodeLabel.METHOD.value:
                natural = qn_markers.natural_qn(qn)
                parent, sep, leaf = natural.rpartition(cs.SEPARATOR_DOT)
                if sep:
                    old_methods.setdefault(parent, set()).add(leaf)
        if not scanned_files and not old_classes:
            return []
        try:
            hierarchy_rows = self._owned_rows(
                self._graph_rows(
                    cs.CYPHER_ALL_INHERITS, {cs.KEY_PROJECT_PREFIX: prefix}
                ),
                cs.KEY_CHILD_QN,
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="dispatch hierarchy")
            return []
        hierarchy: dict[str, list[str]] = {}
        for row in hierarchy_rows:
            child = row.get(cs.KEY_CHILD_QN)
            base = row.get(cs.KEY_BASE_QN)
            if isinstance(child, str) and isinstance(base, str):
                hierarchy.setdefault(child, []).append(base)
        # Every class and interface node the graph holds, so base
        # resolution can tell a real base in an unchanged file from an
        # import-resolved guess for an external base. A failed read
        # falls back to the classes this run and the hierarchy name:
        # the phantom guess is still dropped, and only a base in an
        # unchanged file could then be missed for this run.
        graph_class_qns: set[str] = set()
        try:
            class_qn_rows = self._owned_rows(
                self._graph_rows(
                    cs.CYPHER_DISPATCH_CLASS_QNS,
                    {cs.KEY_PROJECT_PREFIX: prefix},
                ),
                cs.KEY_QUALIFIED_NAME,
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="dispatch class names")
        else:
            for row in class_qn_rows:
                if isinstance(qn := row.get(cs.KEY_QUALIFIED_NAME), str):
                    graph_class_qns.add(qn)
        changes = build_class_changes(
            scanned_files,
            old_classes,
            old_methods,
            hierarchy,
            self.project_name,
            changed_keys,
            graph_class_qns,
        )
        if not changes:
            return []
        try:
            protocol_rows = self._graph_rows(
                cs.CYPHER_DISPATCH_PROTOCOL_METHODS,
                {cs.KEY_PROJECT_PREFIX: prefix},
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="dispatch protocols")
            return []
        protocols: dict[str, set[str]] = {}
        for row in protocol_rows:
            class_qn = row.get(cs.KEY_CLASS_QN)
            method_qn = row.get(cs.KEY_METHOD_QN)
            if isinstance(class_qn, str) and isinstance(method_qn, str):
                protocols.setdefault(class_qn, set()).add(
                    qn_markers.strip_dup_marker(
                        method_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
                    )
                )
        method_names = {
            name
            for change in changes
            for name in (*change.old_methods, *change.new_methods)
        } | {name for names in protocols.values() for name in names}
        try:
            method_rows = self._graph_rows(
                cs.CYPHER_DISPATCH_CLASS_METHODS,
                {
                    cs.KEY_PROJECT_PREFIX: prefix,
                    cs.CYPHER_PARAM_NAMES: sorted(method_names),
                },
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="dispatch methods")
            return []
        class_methods: dict[str, set[str]] = {}
        for row in method_rows:
            class_qn = row.get(cs.KEY_CLASS_QN)
            method_qn = row.get(cs.KEY_METHOD_QN)
            if isinstance(class_qn, str) and isinstance(method_qn, str):
                class_methods.setdefault(class_qn, set()).add(
                    qn_markers.strip_dup_marker(
                        method_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
                    )
                )
        # A class that changed bases can detach a descendant override
        # whose name neither the changed nor the Protocol names can
        # ask the filtered query for. Read the whole method sets of
        # the affected hierarchy components, so the target computation
        # below can name that override.
        component_qns = base_change_component_qns(
            changes, hierarchy, self.project_name, tuple(longer_project_prefixes)
        )
        if component_qns:
            try:
                component_rows = self._graph_rows(
                    cs.CYPHER_DISPATCH_METHODS_FOR_CLASSES,
                    {cs.KEY_QNS: sorted(component_qns)},
                )
            except Exception:
                logger.warning(
                    ls.PRUNE_QUERY_FAILED, label="dispatch component methods"
                )
            else:
                for row in component_rows:
                    class_qn = row.get(cs.KEY_CLASS_QN)
                    method_qn = row.get(cs.KEY_METHOD_QN)
                    if isinstance(class_qn, str) and isinstance(method_qn, str):
                        class_methods.setdefault(class_qn, set()).add(
                            qn_markers.strip_dup_marker(
                                method_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
                            )
                        )
        prefixes, base_qns = dispatch_target_prefixes(
            changes,
            hierarchy,
            class_methods,
            protocols,
            self.project_name,
            tuple(longer_project_prefixes),
        )
        if not prefixes and not base_qns:
            return []
        try:
            caller_rows = dispatch_caller_rows(
                self._graph_rows, prefix, changed_keys, prefixes
            )
            base_rows = (
                self._graph_rows(
                    cs.CYPHER_DISPATCH_BASE_PATHS,
                    {cs.KEY_QNS: sorted(base_qns)},
                )
                if base_qns
                else []
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="dispatch callers")
            return []
        return sorted(
            {
                path
                for row in (*caller_rows, *base_rows)
                if isinstance(path := row.get(cs.KEY_CALLER_PATH), str) and path
            }
        )

    def _defined_simple_names(self, key: str, file_bytes: bytes) -> set[str]:
        """The simple names of the functions and classes a file defines, from
        a parse of its bytes with the language's combined query: what a
        waiting module wrote as a base or a callee (issue #1568). A language
        without a parser or a combined query offers nothing."""
        language = get_language_for_extension(parser_extension(self.repo_path / key))
        parser = self.parsers.get(language) if language is not None else None
        query = COMBINED_FUNC_CLASS_IMPORT_QUERIES.get(language) if language else None
        if parser is None or query is None or language is None:
            return set()
        try:
            # The same recovery the definition pass parses with, or an added
            # SQL file offers only the routines a mis-lexed `$1,$2` left in
            # its plain parse (issue #3180).
            path = self.repo_path / key
            root = self._c_header_root(path, language, file_bytes)
            if root is not None:
                language = cs.SupportedLanguage.C
                query = COMBINED_FUNC_CLASS_IMPORT_QUERIES.get(language)
                if query is None:
                    return set()
            else:
                root = parse_with_preproc_recovery(
                    parser, grammar_bytes(file_bytes, language, path), language
                ).root_node
            captures = sorted_captures(QueryCursor(query), root)
        except Exception:
            return set()
        names: set[str] = set()
        for capture in (cs.CAPTURE_FUNCTION, cs.CAPTURE_CLASS):
            for node in captures.get(capture, ()):
                names |= _offered_names(node, language)
        return names

    def _write_unresolved_references(self) -> None:
        """Write every re-parsed module's unresolved references onto its node,
        the empty list included, so a name that now resolves is gone (issue
        #1568). A property SET rather than a second node write: a node write
        carrying two keys reads as the whole node to every store that does
        not merge. Flushed first so the Module nodes of a first build exist
        to match; the modules with nothing recorded are cleared in one
        statement, and the rest set in another. A store that takes no query
        but can update a node it holds (the protobuf index) has the list set
        in place, or the exported field stays empty (#3206); any other store
        is left as it was, which reads as "nothing waited"."""
        recorded = self.factory.import_processor.unresolved_references
        cleared: list[str] = []
        pending: list[tuple[str, list[str]]] = []
        owed: list[str] = []
        for (
            module_qn,
            path,
        ) in self.factory.definition_processor.module_qn_to_file_path.items():
            try:
                key = path.relative_to(self.repo_path).as_posix()
            except ValueError:
                continue
            if key not in self._reparsed_file_keys:
                continue
            owed.append(key)
            names = sorted(recorded.get(module_qn, ()))
            if names:
                pending.append((module_qn, names))
            else:
                cleared.append(module_qn)
        if not cleared and not pending:
            return
        if not isinstance(self.ingestor, QueryProtocol):
            self._update_unresolved_reference_nodes(cleared, pending)
            return
        self.ingestor.flush_all()
        if not self._set_unresolved_references(self.ingestor, cleared, pending):
            # Every module's list goes in one statement, so a write that
            # fails leaves none of them: a waiter whose list is gone is never
            # offered the name it waits on. The files are read again by the
            # next run, which writes their lists again (#3988 review).
            self._mark_unreadable_for_retry(sorted(owed))

    @staticmethod
    def _set_unresolved_references(
        store: QueryProtocol, cleared: list[str], pending: list[tuple[str, list[str]]]
    ) -> bool:
        """Clear the lists of `cleared` and set those of `pending` in `store`;
        False, with a warning, where the store refused either write."""
        try:
            if cleared:
                store.execute_write(
                    cs.CYPHER_CLEAR_UNRESOLVED_REFERENCES, {cs.KEY_QNS: cleared}
                )
            if pending:
                separator = _absent_character(
                    name for _qn, names in pending for name in names
                )
                store.execute_write(
                    cs.CYPHER_SET_UNRESOLVED_REFERENCES,
                    {
                        cs.KEY_QNS: [qn for qn, _names in pending],
                        cs.CYPHER_PARAM_NAMES: [
                            separator.join(names) for _qn, names in pending
                        ],
                        cs.CYPHER_PARAM_SEPARATOR: separator,
                    },
                )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="unresolved references write")
            return False
        return True

    def _update_unresolved_reference_nodes(
        self, cleared: list[str], pending: list[tuple[str, list[str]]]
    ) -> None:
        # Never a second node write: one carrying only these two keys reads
        # as the whole Module node to every store that does not merge.
        if not isinstance(self.ingestor, NodeUpdateProtocol):
            return
        for module_qn, names in (*((qn, []) for qn in cleared), *pending):
            self.ingestor.update_node_properties(
                cs.NodeLabel.MODULE,
                {
                    cs.KEY_QUALIFIED_NAME: module_qn,
                    cs.KEY_UNRESOLVED_REFERENCES: names,
                },
            )

    def _queue_foreign_members(
        self,
        reindexed_keys: list[str],
        deleted_keys: list[str],
        present: set[str],
        eligible_by_key: dict[str, Path],
        scan: _FileScan,
        prefetched: Mapping[str, bytes] | None = None,
    ) -> list[str]:
        """Queue the files that attach members to a module about to go.

        A Go method keys under its receiver type's module whatever file
        declares it, and a C++ out-of-line definition hangs on its header's
        class. The re-parse delete walks the module's subtree and takes them,
        and only their own file recreates them, so a type's file re-parsed as
        a mere dependent left `Box.Grow` (box_extra.go) deleted until
        box_extra.go itself changed (issue #3271). Read from the graph, so a
        fresh process finds them too; `_foreign_definer_keys` reads this
        run's span records, which a new updater does not have yet. Repeated
        until nothing new joins: a joined file's own module can hold another
        file's members.
        """
        while True:
            joined = len(present)
            member_keys = self._foreign_member_keys(
                sorted({*reindexed_keys, *deleted_keys})
            )
            reindexed_keys = self._queue_affected_callers(
                member_keys,
                present,
                self._member_files(member_keys, eligible_by_key),
                scan,
                reindexed_keys,
                prefetched=prefetched,
            )
            if len(present) == joined:
                return reindexed_keys

    def _go_member_owners(
        self, keys: Collection[str], eligible_by_key: Mapping[str, Path]
    ) -> list[str]:
        """The files declaring the types the re-parsed Go files at `keys`
        hang methods off, which re-parse with them: by the engine's rule,
        given the graph's pairs (go_engine.py)."""
        pairs = [
            (member, owner)
            for row in self._member_owner_rows(keys, (cs.EXT_GO,))
            if isinstance(member := row.get(cs.KEY_MEMBER_PATH), str)
            and isinstance(owner := row.get(cs.KEY_PATH), str)
        ]
        return go_engine.go_package_siblings((), eligible_by_key, keys, pairs)

    def _cpp_member_owner_keys(self, keys: Collection[str]) -> list[str]:
        # A changed alias can move a definition from one class to another.
        # Its old body (and nested lambdas) hangs off the class header, so
        # replacing the source file alone leaves both bindings (#3648).
        return self._member_owner_keys(keys, cs.CPP_EXTENSIONS)

    def _member_owner_keys(
        self, keys: Collection[str], extensions: tuple[str, ...]
    ) -> list[str]:
        return sorted(
            {
                path
                for row in self._member_owner_rows(keys, extensions)
                if isinstance(path := row.get(cs.KEY_PATH), str) and path
            }
        )

    def _member_owner_rows(
        self, keys: Collection[str], extensions: tuple[str, ...]
    ) -> list[ResultRow]:
        """Pair each member file with the file declaring its owner."""
        member_keys = sorted(key for key in keys if key.endswith(extensions))
        if not member_keys or not isinstance(self.ingestor, QueryProtocol):
            return []
        try:
            query = (
                cs.CYPHER_MEMBER_OWNER_PATHS_BY_PATH
                if self._use_path_subtree_queries()
                else cs.CYPHER_MEMBER_OWNER_PATHS
            )
            return self.ingestor.fetch_all(
                query,
                {
                    cs.CYPHER_PARAM_PATHS: member_keys,
                    cs.KEY_PROJECT_NAME: self.project_name,
                    cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT,
                },
            )
        except Exception:
            # The stale methods would outlive the run under a completed hash
            # commit, so an incremental run aborts, as the foreign-member
            # read does.
            if not self._is_full_build:
                raise
            logger.warning(ls.PRUNE_QUERY_FAILED, label="member owners")
            return []

    def _read_definition_rows(self) -> list[ResultRow]:
        """Every definition the graph stores for this project, by qualified
        name and file; none on a full build, which re-parses every file.

        Read before any stale subtree is deleted: a failed read must leave
        the old subtrees and the edges into them. It raises, since unread,
        a re-parsed definition takes a name an unchanged one holds under a
        completed hash commit, and the rehydration it stands in for aborts
        an incremental run too.
        """
        if self._is_full_build or not isinstance(self.ingestor, QueryProtocol):
            return []
        return self._registered_rows(
            self._owned_rows(
                self.ingestor.fetch_all(
                    cs.CYPHER_PROJECT_DEFINITION_QNS,
                    {cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT},
                ),
                cs.KEY_QUALIFIED_NAME,
            )
        )

    def _pointer_files(self) -> dict[str, PointerFile] | None:
        # A function pointer store and its dispatcher need not import
        # one another. Keep their paths, never parsed nodes or targets.
        # Missing or corrupt hints cost a fresh C-family pass.
        try:
            keys = loads_json(
                (self.state_dir / cs.C_POINTER_FILES_FILENAME).read_text(
                    encoding=cs.ENCODING_UTF8
                )
            )
            if isinstance(keys, dict):
                files = {
                    key: PointerFile(module, code, participates, dispatches)
                    for key, value in keys.items()
                    if isinstance(value, list)
                    and len(value) == len(PointerFile._fields)
                    and isinstance(module := value[0], str)
                    and isinstance(code := value[1], str)
                    and isinstance(participates := value[2], bool)
                    and isinstance(dispatches := value[3], bool)
                }
                if len(files) == len(keys):
                    return files
        except (ValueError, OSError):
            pass
        return None

    @staticmethod
    def _moves_pointer_calls(
        pointers: Mapping[str, PointerFile] | None, key: str, source: bytes | None
    ) -> bool:
        """Whether the edit of `key` can move a call through a pointer."""
        held = pointers.get(key) if pointers is not None else None
        if held is None:
            return key.endswith(cs.C_EXTENSIONS + cs.CPP_EXTENSIONS)
        return source is None or not held.code or held.code != code_digest(source)

    def _pointer_partner_keys(self, reparsed: Collection[str]) -> list[str]:
        """The files storing or dispatching function pointers, once one that
        dispatches is re-parsed: its calls need every store again."""
        if not any(
            key.endswith(cs.C_EXTENSIONS + cs.CPP_EXTENSIONS) for key in reparsed
        ):
            return []
        pointers = self._pointer_files() or {}
        if not any(key in pointers and pointers[key].dispatches for key in reparsed):
            return []
        return [
            key
            for key in _participants(pointers)
            if key not in reparsed and key.endswith(cs.C_EXTENSIONS + cs.CPP_EXTENSIONS)
        ]

    def _save_pointer_partners(self) -> None:
        files, fragments = self.factory.call_processor.pointer_files()
        if not files or self._single_file is not None:
            return
        paths = self.factory.definition_processor.module_qn_to_file_path
        keys = {
            cached_relative_path(path, self.repo_path).as_posix(): module
            for module, path in paths.items()
            if path.is_relative_to(self.repo_path)
            and path.name.endswith(cs.C_EXTENSIONS + cs.CPP_EXTENSIONS)
        }
        selected = {
            key: files[module] for key, module in keys.items() if module in files
        }
        if not self._is_full_build:
            previous = self._pointer_files()
            if previous is None:
                previous = {key: PointerFile(module) for key, module in keys.items()}
            selected.update(
                (key, held)
                for key, held in previous.items()
                if held.module not in files and held.module in paths
            )
        selected.update((key, PointerFile(module)) for key, module in fragments.items())
        cache = self.state_dir / cs.C_POINTER_FILES_FILENAME
        if not _publish_hash_cache(cache, dict(sorted(selected.items())), None):
            with suppress(OSError):
                cache.unlink(missing_ok=True)

    def _name_partner_keys(
        self,
        partners: NamePartners,
        entries: Sequence[tuple[Path, str, bool, bytes]],
        eligible_by_key: Mapping[str, Path],
    ) -> set[str]:
        """The unchanged files whose names the files the run edits, adds,
        deletes or renames the module of can move (name_partners.py).

        Found to a fixpoint: a file brought in re-parses with names that can
        move too, a nested class's method once the class takes the plain
        name, so each round looks again from the files it brought in, and
        probes every file of the run so far as one walk-ordered pass. It
        ends once a round brings in nothing, within the number of files.
        """
        if self._is_full_build:
            return set()
        walk_order = {key: index for index, key in enumerate(eligible_by_key)}
        changed = {key: (path, data) for path, key, _new, data in entries}
        reparsed = set(partners.touched)
        sources: set[str] = set(partners.touched)
        pointers = self._pointer_files()
        if any(
            self._moves_pointer_calls(
                pointers, key, changed[key][1] if key in changed else None
            )
            for key in sources
        ):
            sources.update(
                key
                for key in (
                    eligible_by_key if pointers is None else _participants(pointers)
                )
                if key in eligible_by_key
                and key.endswith(cs.C_EXTENSIONS + cs.CPP_EXTENSIONS)
            )
            reparsed.update(sources)
        while sources:
            joined = partners.partners(sources, reparsed)
            reparsed |= joined
            probed = partners.to_probe(
                sorted(reparsed & walk_order.keys(), key=walk_order.__getitem__),
                reparsed,
            )
            taken = (
                self._probe_held_names(
                    self._probe_sources(probed, changed, eligible_by_key),
                    partners.held(reparsed),
                )
                if probed
                else frozenset()
            )
            held_by = partners.holders(taken, probed, reparsed)
            reparsed |= held_by
            sources = joined | held_by
        return reparsed - partners.touched

    def _probe_sources(
        self,
        keys: Sequence[str],
        changed: Mapping[str, tuple[Path, bytes]],
        eligible_by_key: Mapping[str, Path],
    ) -> list[tuple[Path, bytes]]:
        """What each file at `keys` is probed with, in order: a changed file's
        bytes as this run read them, another's as they are on disk."""
        sources: list[tuple[Path, bytes]] = []
        for key in keys:
            if key in changed:
                sources.append(changed[key])
                continue
            path = eligible_by_key[key]
            try:
                raw = read_checkout_bytes(
                    self.repo_path, path, allow_in_root_symlinks=True
                )
            except OSError:
                continue
            sources.append((path, self._delombok_overlay.get(key, raw)))
        return sources

    def _probe_held_names(
        self,
        sources: Sequence[tuple[Path, bytes]],
        held: frozenset[str],
    ) -> frozenset[str]:
        """The `held` names the definitions of `sources` take, registered as
        the run's definition pass will register them but into a registry and
        processors of their own, which nothing reads afterwards.

        A file's new names are known only once its definitions register,
        and one an unchanged file walked after it holds is the file's own in
        a fresh index, the holder's `@line` variant: the holder must re-parse
        in the same run, so it has to be known before the deletes. A second
        pass over the run's own processors would carry the first one's
        registrations and pending writes into the second.
        """
        lookup: SimpleNameLookup = defaultdict(set)
        registry = FunctionRegistryTrie(simple_name_lookup=lookup)
        registry.hold_unparsed(held)
        factory = ProcessorFactory(
            ingestor=DiscardingIngestor(),
            repo_path=self.repo_path,
            project_name=self.project_name,
            queries=self.queries,
            function_registry=registry,
            simple_name_lookup=lookup,
            ast_cache=BoundedASTCache(),
            unignore_paths=self.unignore_paths,
            exclude_paths=self.exclude_paths,
            capture=self.capture,
        )
        # The names every other file's module holds, as the definition pass
        # sees them, so each probed module is named as it will be.
        factory.module_qn_to_file_path.update(self.factory.module_qn_to_file_path)
        structure = self.factory.structure_processor.structural_elements
        js_ts = self._probe_js_ts_slots(sources)
        python = self._probe_python_slots(sources)
        for filepath, data in sources:
            route = self._route(filepath)
            if route.tier != cs.FileTier.TREE_SITTER or route.language is None:
                continue
            if (script := js_ts.get(filepath)) is not None:
                self._place_js_ts_slot(
                    factory, registry, filepath, script, route.language
                )
            elif (module := python.get(filepath)) is not None:
                self._place_python_slot(factory, registry, filepath, module)
            elif not self._is_read_by_engine(route.language):
                factory.definition_processor.process_file(
                    filepath, route.language, self.queries, structure, source_bytes=data
                )
        return registry.held_taken()

    def _is_read_by_engine(self, language: cs.SupportedLanguage) -> bool:
        """Whether pass 2 takes what the files of `language` define from the
        engine, and parses none."""
        if language == cs.SupportedLanguage.PYTHON:
            return self._python_read_by_engine
        return language in cs.JS_TS_LANGUAGES

    def _probe_js_ts_slots(
        self, sources: Sequence[tuple[Path, bytes]]
    ) -> dict[Path, JsTsSlotFile]:
        """What the engine registers of each JS/TS file of `sources`.

        Python's passes name none of what only the engine reads, such as a
        prototype's members, so a probe by them misses the names those take.
        """
        read = {
            cached_relative_path(path, self.repo_path).as_posix(): (path, data)
            for path, data in sources
            if self._route(path).language in cs.JS_TS_LANGUAGES
        }
        if not read:
            return {}
        _held, slots = js_ts_engine.js_ts_read_ahead(
            self.repo_path,
            self.project_name,
            self._engine_claims([(path, key) for key, (path, _data) in read.items()]),
            self.exclude_paths,
            self.unignore_paths,
            {key: data for key, (_path, data) in read.items()},
            self._engine_member_groups(),
        )
        return {read[key][0]: file for key, file in slots.items()}

    def _probe_python_slots(
        self, sources: Sequence[tuple[Path, bytes]]
    ) -> dict[Path, PythonSlotFile]:
        """What the engine registers of each Python file of `sources`; nothing
        where pass 2 parses them."""
        read = {
            cached_relative_path(path, self.repo_path).as_posix(): (path, data)
            for path, data in sources
            if self._route(path).language == cs.SupportedLanguage.PYTHON
        }
        if not read or not self._python_read_by_engine:
            return {}
        _held, slots = self._read_python_on_the_engine(
            [(path, key) for key, (path, _data) in read.items()],
            {key: data for key, (_path, data) in read.items()},
        )
        return {read[key][0]: file for key, file in slots.items()}

    def _member_files(
        self, keys: list[str], eligible_by_key: dict[str, Path]
    ) -> dict[str, Path]:
        """Where each file attaching members is read from.

        A single-file run walked only its target, so the lookup's files are
        resolved on disk as `reingest` resolves them: looked up in the walk,
        each was dropped and the delete took its members for good (#3271).
        """
        if self._single_file is None:
            return eligible_by_key
        on_disk = {
            key: path
            for key in keys
            if (path := self._member_file_on_disk(key)) is not None
        }
        return {**on_disk, **eligible_by_key}

    def _has_symlink_component(self, candidate: Path) -> bool:
        try:
            rel = candidate.relative_to(self.repo_path)
        except ValueError:
            return True
        current = self.repo_path
        for part in rel.parts:
            current = current / part
            if path_utils.is_symlink_entry(current):
                return True
        return False

    def _member_file_on_disk(self, key: str) -> Path | None:
        candidate = self.repo_path / key
        if (
            not path_utils.is_regular_file(candidate)
            or self._has_symlink_component(candidate)
            or self._reingest_ignored(candidate)
        ):
            return None
        return candidate

    def _foreign_member_keys(self, keys: list[str]) -> list[str]:
        if not keys or not isinstance(self.ingestor, QueryProtocol):
            return []
        try:
            query = (
                cs.CYPHER_FOREIGN_MEMBER_PATHS_BY_PATH
                if self._use_path_subtree_queries()
                else cs.CYPHER_FOREIGN_MEMBER_PATHS
            )
            rows = self.ingestor.fetch_all(
                query,
                {
                    cs.CYPHER_PARAM_PATHS: keys,
                    cs.KEY_PROJECT_NAME: self.project_name,
                    cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT,
                },
            )
        except Exception:
            # The delete that follows takes these members with their type's
            # module, so an incremental run that read an outage as "none"
            # lost them for good under a completed hash commit; it aborts, as
            # the inbound capture does. A full build re-parses every file.
            if not self._is_full_build:
                raise
            logger.warning(ls.PRUNE_QUERY_FAILED, label="foreign members")
            return []
        return sorted(
            {
                path
                for row in rows
                if isinstance(path := row.get(cs.KEY_PATH), str) and path
            }
        )

    def _foreign_definer_keys(self, gone_keys: Iterable[str]) -> set[str]:
        """Files that registered definitions keyed under a module going away.

        A definition's qn need not sit under the qn of the file that defines
        it. A Go method keys by its RECEIVER TYPE's module, so
        `func (t T) M()` in pkg/methods.go registers `proj.pkg.types.T.M`
        when `T` is declared in pkg/types.go.

        Renaming types.go deletes that Module subtree, and the method node
        and its outgoing CALLS go with it because they hang off the type.
        methods.go holds no edge INTO types.go, so the caller query cannot
        find it, nothing re-parses it, and the method is never recreated:
        the reused updater ends with no CALLS at all where a clean index has
        them (issue #1660).

        The span records already name the registering module, so the files
        to re-parse are exactly those that recorded a qn under a departing
        module without being that module themselves. A module nested under
        the departing one keeps what it records in its own namespace:
        `proj.pkg.types.sub.s` is pkg/types/sub.py's, and matched by the
        prefix alone a reused updater re-parsed sub.py where a fresh process
        did not (issue #3727). Only the registering module is weighed against
        the departing one, not every module: a module qn can spell a type
        path (pkg/types/box.go is `proj.pkg.types.box`, as is the type `box`
        in pkg/types.go), and methods.go's `proj.pkg.types.box.Grow` still
        hangs off types.go. Read before `remove_file_from_state` runs, while
        the run's records still stand.
        """
        gone = set(gone_keys)
        if not gone:
            return set()
        dp = self.factory.definition_processor
        key_for_module = {
            qn: cached_relative_path(path, self.repo_path).as_posix()
            for qn, path in dp.module_qn_to_file_path.items()
        }
        gone_modules = {qn for qn, key in key_for_module.items() if key in gone}
        if not gone_modules:
            return set()
        definers = set()
        for (span_module, _line, _col), location in dp.function_locations.items():
            if span_module in gone_modules:
                continue
            qn = location.qualified_name
            owner = _owning_module_qn(qn, gone_modules)
            # The nearer of the two: box.cpp is `proj.box`, above box.h's
            # `proj.box.h`, so its `proj.box.h.Box.grow` is still box.h's.
            if (
                owner is not None
                and _owning_module_qn(qn, (owner, span_module)) == owner
            ):
                definers.add(span_module)
        return {
            key
            for module in definers
            if (key := key_for_module.get(module)) is not None and key not in gone
        }

    def _specifier_waiter_keys(self, present_keys: list[str]) -> set[str]:
        """Importers whose recorded specifier names one of these files.

        The row-based lookup above reads persisted IMPORTS edges, and a
        relative JS/TS import of a path that does not exist yet has no such
        row: the edge is dropped at flush as an unverifiable internal target.
        Those importers record the literal specifier on their Module node
        instead, so they stay findable from the created file's path alone
        (issue #1714).

        A relative specifier is relative to the IMPORTER's own directory, so
        it is resolved here rather than in Cypher, where the arithmetic
        against `importer.path` would be far harder to read and to test. A
        bare one a project rule maps to a missing file (a `paths` alias, a
        `baseUrl`, a workspace package's entry or `exports`) is recorded
        too: its ExternalModule edge is spelled with dots, which no created
        file's path matches. It is resolved again by the rules as they are
        now, as a fresh index resolves it.
        """
        if not isinstance(self.ingestor, QueryProtocol):
            return set()
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_UNRESOLVED_SPECIFIER_IMPORTERS,
                {cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT},
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="unresolved specifiers")
            return set()
        wanted = _specifier_wanted_keys(present_keys)
        waiters: set[str] = set()
        awaiting: list[tuple[str, str, list[str]]] = []
        for row in rows:
            caller = row.get(cs.KEY_CALLER_PATH)
            specifiers = row.get(cs.CYPHER_KEY_SPECIFIERS)
            if not isinstance(caller, str) or not caller:
                continue
            if not isinstance(specifiers, list):
                continue
            written = [spec for spec in specifiers if isinstance(spec, str)]
            relative = [
                spec for spec in written if spec.startswith(cs.PATH_CURRENT_DIR)
            ]
            bare = [spec for spec in written if spec not in relative]
            if not wanted.isdisjoint(_specifier_targets(caller, relative)):
                waiters.add(caller)
            elif bare and isinstance(qn := row.get(cs.KEY_QUALIFIED_NAME), str):
                awaiting.append((caller, qn, bare))
        return waiters | self._bare_specifier_waiters(awaiting, present_keys)

    def _bare_specifier_waiters(
        self, awaiting: list[tuple[str, str, list[str]]], present_keys: list[str]
    ) -> set[str]:
        """Importers whose bare specifier, recorded as awaiting a file
        (`JsImportTarget.awaits_file`), names one of `present_keys` now.

        Each entry is an importer's path, its qn and those specifiers. What
        one resolves to is a module key: a JS/TS file's path without its
        extension, `pkg/index` for a folder's entry.
        """
        modules = {
            module
            for key in present_keys
            if (module := _module_key(key)) != key
            or key.endswith(cs.COMPONENT_EXTENSIONS)
        }
        if not awaiting or not modules:
            return set()
        # Another project's module, under this one's prefix, resolves by its
        # own rules, not these.
        own = [(caller, bare) for caller, qn, bare in awaiting if self._owns(qn)]
        named = engine_frame.require_engine().js_ts_awaiting(
            self.repo_path, own, modules
        )
        return {caller for (caller, _), names in zip(own, named, strict=True) if names}

    def _broken_link_waiter_keys(self, present_keys: list[str]) -> set[str]:
        """Documents with a broken link to one of these files.

        A link to a file that did not exist yet left no edge to find the
        document by, only the path on its Module's `broken_links`, so a
        created file is matched against those (issue #2458). Without this
        the document keeps listing the link as broken, and keeps lacking the
        edge, until it is edited itself.
        """
        if not isinstance(self.ingestor, QueryProtocol):
            return set()
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_BROKEN_LINK_DOCUMENTS,
                {cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT},
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="broken links")
            return set()
        wanted = set(present_keys)
        waiters: set[str] = set()
        for row in rows:
            document = row.get(cs.KEY_CALLER_PATH)
            links = row.get(cs.KEY_BROKEN_LINKS)
            if not isinstance(document, str) or not isinstance(links, list):
                continue
            written = [link for link in links if isinstance(link, str)]
            if not wanted.isdisjoint(broken_link_keys(document, written)):
                waiters.add(document)
        return waiters

    def _package_paths(self) -> set[str] | None:
        """Relative paths of this project's Package nodes, None if unreadable."""
        if not isinstance(self.ingestor, QueryProtocol):
            return set()
        try:
            # Scoped: every sync read every project's Packages (issue #2405).
            rows = self.ingestor.fetch_all(
                cs.CYPHER_PROJECT_PACKAGE_PATHS,
                {
                    cs.KEY_PROJECT_NAME: self.project_name,
                    cs.KEY_PROJECT_PREFIX: f"{self.project_name}{cs.SEPARATOR_DOT}",
                },
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="Package")
            return None
        paths: set[str] = set()
        for row in rows:
            path = row.get(cs.KEY_PATH)
            qn = row.get(cs.KEY_QUALIFIED_NAME)
            if not isinstance(path, str) or not isinstance(qn, str):
                continue
            # Ownership, not the prefix: a package only `svc.v2` holds would
            # otherwise count as one of `svc`'s (issue #2126).
            if self._owns(qn):
                paths.add(path)
        return paths

    def _package_flip_dirs(self) -> set[str]:
        """Directories that are a package now and were not, or the reverse."""
        was = self._packages_before_run
        if was is None:
            return set()
        now = {
            rel.as_posix()
            for rel, qn in self.factory.structure_processor.structural_elements.items()
            if qn
        }
        return was ^ now

    def _capture_inbound_edges(self, reindexed_keys: list[str]) -> list[ResultRow]:
        # Record the reference edges unchanged files point at the re-indexed
        # files, BEFORE those files' subtrees (and thus the inbound edges) are
        # deleted. Restoring the exact edges avoids re-resolving the callers,
        # whose resolution would diverge from a clean index (cgr resolution is
        # context-sensitive).
        if not reindexed_keys or not isinstance(self.ingestor, QueryProtocol):
            return []
        try:
            query = (
                cs.CYPHER_INBOUND_EDGES_BY_PATH
                if self._use_path_subtree_queries()
                else cs.CYPHER_INBOUND_EDGES
            )
            return self.ingestor.fetch_all(
                query,
                {
                    cs.CYPHER_PARAM_PATHS: reindexed_keys,
                    cs.KEY_PROJECT_NAME: self.project_name,
                    cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT,
                    cs.KEY_NESTED_PROJECTS: self._nested_project_names(),
                },
            )
        except Exception:
            # A FULL build re-parses every caller, so the source-derived edges
            # are re-resolved and the sync may continue over an unreadable
            # graph (test_fully_unreadable_graph_still_completes_the_rebuild
            # pins this). The captured set also holds the ANNOTATES / MENTIONS
            # edges of glosses (issue #1808), which have no source to come
            # back from; those are rebuilt from the notes' own recorded names
            # by `_reanchor_glosses` at the end of the run. An incremental run
            # cannot re-resolve edges from files it will not parse, so there
            # the outage aborts the run.
            if not self._is_full_build:
                raise
            logger.warning(
                "Could not read inbound edges from the graph; this full rebuild re-parses every caller, so source-derived edges are re-resolved, and Gloss notes are re-attached to their symbols by recorded name at the end of the run."
            )
            return []

    def _gloss_scope(self, fetch_all: QueryFn) -> PropertyParams:
        """The parameters that limit a Gloss query to this project's notes
        (issue #3236)."""
        return {
            cs.KEY_PROJECT_NAME: self.project_name,
            cs.KEY_PROJECT_PREFIX: f"{self.project_name}{cs.SEPARATOR_DOT}",
            cs.KEY_LONGER_PROJECT_PREFIXES: list(
                _longer_project_prefixes(fetch_all, self.project_name)
            ),
        }

    def _read_note_places(self, new_hashes: Mapping[str, str]) -> list[NotePlace]:
        """Where the notes on definitions without a content hash sit, on a run
        whose parser may name those definitions otherwise (`gloss_upgrade`)."""
        if not isinstance(self.ingestor, QueryProtocol):
            return []
        try:
            return notes_on_unhashed(
                self.ingestor.fetch_all,
                self._gloss_scope(self.ingestor.fetch_all),
                self._hashes_of_last_parse,
                new_hashes,
            )
        except Exception:
            # The inbound capture's posture: only a full build goes on over a
            # graph it could not read.
            if not self._is_full_build:
                raise
            logger.warning(
                "Could not read which definitions the Gloss notes are on; a note whose definition this rebuild renames is re-attached by name alone."
            )
            return []

    def _capture_trace_edges(self, keys: Iterable[str]) -> list[CapturedTraceEdge]:
        # Read before the subtrees go, as the inbound edges are: a runtime
        # observation lives only in the graph, so the delete would otherwise
        # take it for good (issue #2429).
        paths = sorted(set(keys))
        if not paths or not isinstance(self.ingestor, QueryProtocol):
            return []
        try:
            return capture_trace_edges(
                self.ingestor, paths, self.project_name + cs.SEPARATOR_DOT
            )
        except Exception:
            # The inbound capture's posture: a full build may go on over an
            # unreadable graph, saying what it lost; an incremental run
            # aborts rather than drop the observations without a word.
            if not self._is_full_build:
                raise
            logger.warning(ls.TRACE_CARRY_CAPTURE_FAILED)
            return []

    def _carry_trace_edges(
        self, captured: list[CapturedTraceEdge], gone_paths: Collection[str]
    ) -> None:
        """Re-apply the captured trace edges to the re-parsed graph.

        Never raises, like `_reanchor_glosses`: the sync itself has landed,
        and the observations come back by re-ingesting the trace, which the
        warning tells the user to do.
        """
        if not isinstance(self.ingestor, QueryingIngestorProtocol):
            return
        if captured:
            try:
                carry_trace_edges(
                    self.ingestor, captured, self.repo_path.resolve(), gone_paths
                )
            except Exception as error:  # noqa: BLE001 -- see docstring
                logger.warning(
                    ls.TRACE_CARRY_FAILED.format(count=len(captured), error=error)
                )
                return
        self._write_trace_carry_file(self._interrupted_trace_edges)

    def _discard_trace_edges_of_a_lost_graph(self) -> None:
        """Drop what a killed sync saved once its graph is gone.

        A wiped database, or one that now holds another repository under this
        name, never had these observations.
        """
        saved = _trace_carry_file(self.state_dir, self.project_name)
        if not saved.exists() or not isinstance(self.ingestor, QueryProtocol):
            return
        try:
            root = self._stored_project_root()
        except Exception:
            # Unreadable is not gone. The run decides what an outage means.
            return
        if root is None or Path(root).resolve() != self.repo_path.resolve():
            self._write_trace_carry_file([])

    def _resumed_trace_edges(self) -> list[CapturedTraceEdge]:
        """The observations a killed sync took off the graph, for this run to
        put back.

        A single-file run leaves them to a whole one: the files they hang on
        may still be waiting for their re-parse, and an edge whose endpoint is
        missing is dropped.
        """
        self._interrupted_trace_edges = load_trace_edges(
            _trace_carry_file(self.state_dir, self.project_name)
        )
        if (
            not self._interrupted_trace_edges
            or self._single_file is not None
            or not isinstance(self.ingestor, QueryProtocol)
        ):
            return []
        try:
            resumed = unwritten_trace_edges(
                self.ingestor,
                self._interrupted_trace_edges,
                self.project_name + cs.SEPARATOR_DOT,
            )
        except Exception:
            if not self._is_full_build:
                raise
            logger.warning(ls.TRACE_CARRY_CAPTURE_FAILED)
            return []
        self._interrupted_trace_edges = []
        if resumed:
            logger.info(ls.TRACE_CARRY_RESUMED.format(count=len(resumed)))
        return resumed

    def _save_captured_trace_edges(
        self, captured: Sequence[CapturedTraceEdge], gone_paths: Collection[str]
    ) -> None:
        """Save `captured` before the delete, for the next sync to put back if
        this one is killed. An edge of a file that is going is over."""
        pending = {
            (edge.caller, edge.callee): edge
            for edge in (
                *self._interrupted_trace_edges,
                *(
                    edge
                    for edge in captured
                    if edge.caller_path not in gone_paths
                    and edge.callee_path not in gone_paths
                ),
            )
        }
        self._write_trace_carry_file(list(pending.values()))

    def _write_trace_carry_file(self, edges: Sequence[CapturedTraceEdge]) -> None:
        try:
            save_trace_edges(
                _trace_carry_file(self.state_dir, self.project_name), edges
            )
        except OSError as error:
            # Best effort, like the other markers in the state directory.
            logger.warning(
                ls.TRACE_CARRY_NOT_SAVED.format(count=len(edges), error=error)
            )

    def _restorable_edge(
        self, row: ResultRow
    ) -> tuple[tuple[str, str, str], str, tuple[str, str, str]] | None:
        """The (caller_spec, rel, target_spec) a captured row restores, or None.

        None for a malformed row, a target the re-index did not recreate (a
        renamed or removed definition is correctly left without its stale
        inbound edge, matching a clean re-index), a label without a key, or
        an edge its language's link writes again for every pair that still
        holds (`cs.RELINKED_EVERY_RUN`), such as a Go type's IMPLEMENTS or
        OVERRIDES.
        """
        if _relinked_edge(row):
            return None
        caller_label = row.get(cs.KEY_CALLER_LABEL)
        caller_qn = row.get(cs.KEY_CALLER_QN)
        rel = row.get(cs.KEY_REL)
        target_label = row.get(cs.KEY_TARGET_LABEL)
        target_qn = row.get(cs.KEY_TARGET_QN)
        if not (
            isinstance(caller_label, str)
            and isinstance(caller_qn, str)
            and isinstance(rel, str)
            and isinstance(target_label, str)
            and isinstance(target_qn, str)
        ):
            return None
        if not self._restore_target_exists(target_label, target_qn):
            return None
        # Another project's node is never this run's to restore: a module
        # passes the existence test above whoever owns it (issue #2918).
        if not self._owns(target_qn):
            return None
        caller_key = cs.NODE_UNIQUE_CONSTRAINTS.get(caller_label)
        target_key = cs.NODE_UNIQUE_CONSTRAINTS.get(target_label)
        if caller_key is None or target_key is None:
            return None
        return (
            (caller_label, caller_key, caller_qn),
            rel,
            (target_label, target_key, target_qn),
        )

    def _restore_pending_inbound_edges(self) -> None:
        captured, self._pending_inbound_edges = self._pending_inbound_edges, []
        try:
            # A run stopped before the engine wrote Go's and JS/TS's rows
            # writes them now, so the edges below find their targets, and
            # keeps what it queued. A no-op once stage 6 wrote them. Whatever
            # it raises, the edges into every other target are restored below.
            self._write_engine_rows_on_the_way_out()
        finally:
            # Whatever a step above raised: the edges into every other target
            # are placeable, and nothing captures them again.
            self._restore_inbound_edges(captured)

    def _restore_target_exists(self, label: str, qualified_name: str) -> bool:
        """Whether a captured edge's target is back after the re-parse.

        A Section is not a definition, so the function registry never holds
        one; the document tier answers for the headings it emitted. A File
        target is never restored: its node outlives the re-parse, and so
        does the edge (issue #2458).
        """
        match label:
            case cs.NodeLabel.MODULE:
                return True
            case cs.NodeLabel.SECTION:
                return self.document_tier.emitted_section(qualified_name)
            case _:
                return qualified_name in self.function_registry

    def _restore_single_inbound_edge(self, row: ResultRow) -> bool:
        edge = self._restorable_edge(row)
        if edge is None:
            return False
        caller_spec, rel, target_spec = edge
        is_type_rel = rel in (
            cs.RelationshipType.ACCEPTS.value,
            cs.RelationshipType.RETURNS.value,
        )
        if is_type_rel:
            # If a type changed kind at the same QN (e.g. Interface -> Class),
            # the old-label MATCH would write nothing; skip restoring and let
            # `_emit_deferred_type_edges` rebuild the edge against the new node.
            current_kind = self.function_registry.type_kind(target_spec[2])
            if current_kind is None or str(current_kind) != target_spec[0]:
                return False
        # The edge's own properties (its site, issue #1522) come back with
        # it: per-site edges are keyed by them, so a bare re-emission
        # would land beside the original instead of restoring it.
        props = row.get(cs.KEY_PROPS)
        # A gloss edge goes to the RAW ingestor. The filtering sink admits
        # what the capture selection lets a parser EMIT, and glosses are
        # never emitted from source: their group is off by default so
        # indexing cannot invent them. Restoring an edge that already
        # existed is not emitting one, and through the sink it would be
        # dropped, orphaning the note (issue #1808).
        writer = self.ingestor if rel in _GLOSS_RELS else self._sink
        writer.ensure_relationship_batch(
            caller_spec,
            rel,
            target_spec,
            properties=cast(PropertyDict, props)
            if isinstance(props, dict) and props
            else None,
        )
        if is_type_rel:
            self._restored_type_targets.setdefault(caller_spec[2], {}).setdefault(
                rel, set()
            ).add(target_spec[2])
        return True

    def _restore_inbound_edges(self, captured: list[ResultRow]) -> None:
        # Re-emit each captured inbound edge whose target still exists after the
        # re-index (see `_restorable_edge` for what is dropped).
        self._restored_type_targets = {}
        if not captured:
            return
        rejected = [
            row for row in captured if not self._restore_single_inbound_edge(row)
        ]
        restored = len(captured) - len(rejected)
        if restored:
            logger.info(
                "Restored {count} inbound edges from unchanged files", count=restored
            )
        if self._go_index_unreadable or self._engine_read_apart:
            self._mark_unreadable_for_retry(sorted(self._callers_left_out(rejected)))
        if self._engine_rows_refused:
            # The run stops and publishes no cache, so the mark goes into the
            # one on disk: the store drops an edge whose target it refused,
            # and no later run would find the unchanged caller again.
            self._checkpoint_unchanged_reparse(
                self.state_dir / cs.HASH_CACHE_FILENAME,
                self._callers_left_out(captured),
            )

    @contextmanager
    def _settling_a_reparse(
        self,
        cache_path: Path,
        captured: Sequence[ResultRow],
        captured_trace: list[CapturedTraceEdge],
        gone: Collection[str],
    ) -> Generator[None]:
        """Leave the next run what it needs, however a re-ingest's re-parse
        ends."""
        try:
            yield
        except BaseException:
            # The edges unchanged files hold into the re-parsed ones went with
            # the old subtrees and come back only as the resolve ends: stopped
            # before that, nothing else would have the next run read those
            # files.
            self._checkpoint_unchanged_reparse(
                cache_path, self._callers_left_out(captured)
            )
            raise
        finally:
            self._reingest_rows_then_trace_edges(captured_trace, gone)

    @staticmethod
    def _callers_left_out(rejected: Sequence[ResultRow]) -> set[str]:
        """The files of the captured edges the restore did not bring back,
        whatever kept each out (its target gone, or back as another kind at
        the same name), on a run whose Go index lacks a file it parsed, or
        read one apart from the run's own read: the target may be one of that
        file's, back as it was once it is read again, and an edge dropped now
        is gone for the next run's caller query, so only re-parsing the
        caller brings it back, as a fresh index would make it (PR #3959
        review). An edge its link writes again on every run is not one."""
        return {
            path
            for row in rejected
            if isinstance(path := row.get(cs.KEY_CALLER_PATH), str)
            and path
            and not _relinked_edge(row)
        }

    def known_module_paths(self) -> dict[str, str]:
        # Module qns this updater has produced, mapped to file paths;
        # declared and rehydrated qns carry no path and never win the
        # Rust sub-scope ownership arbitration.
        known: dict[str, str] = {
            str(qn): path.as_posix()
            for qn, path in (
                self.factory.definition_processor.module_qn_to_file_path.items()
            )
        }
        for qn in self.factory.definition_processor.declared_module_qns:
            known.setdefault(qn, "")
        for qn in self._rehydrated_module_qns:
            known.setdefault(qn, "")
        return known

    def remove_file_from_state(
        self, file_path: Path, frontend_current: bool = False
    ) -> None:
        logger.debug("Removing in-memory state for: {path}", path=file_path)

        if file_path in self.ast_cache:
            del self.ast_cache[file_path]
            logger.debug("  - Removed from ast_cache")

        # The call pass iterates _parsed_files; a removed file must leave it
        # (a re-parse re-registers), or deleted files keep contributing and
        # created files never do (issue #1028).
        #
        # This removal is ALSO what keeps the list free of duplicates. The
        # appender in `_process_single_file` appends unconditionally, so
        # every re-parse route has to strip the old entry first -- the
        # incremental path calls this method, and `reingest` gets there via
        # `_reingest_delete`. A deduplicating appender is deliberately not
        # the mechanism: one existed (`register_parsed_file`, added for
        # #1028) and was left callerless when #1524 moved the watcher onto
        # `reingest`, where it read as the guarantee's source while never
        # running. Removed in #1784; the invariant lives here.
        self._parsed_files = [
            entry for entry in self._parsed_files if entry[0] != file_path
        ]
        # Same for its callable-flow records: a re-parse re-records them on
        # the walk, a deletion never does. Through `_call_processor`, not the
        # property: the property builds the processor on first access, and
        # building it here, before the definition pass, snapshots half-built
        # state (a C# method then ingested under a bare, unnamespaced name).
        # With no processor yet there are no records to drop.
        if self.factory._call_processor is not None:
            self.factory._call_processor.forget_callable_flow(file_path)

        relative_path = cached_relative_path(file_path, self.repo_path)
        path_parts = (
            relative_path.parent.parts
            if file_path.name in cs.PY_PACKAGE_INIT_FILES
            else relative_path.with_suffix("").parts
        )
        path_derived_qn = cs.SEPARATOR_DOT.join([self.project_name, *path_parts])
        # Sweep on the qns the parse RECORDED for this path, not on the
        # path-derived form. The two differ whenever `base_module_qn` applies
        # its mod.rs collapse (src/a/mod.rs records as proj.src.a, while the
        # path yields proj.src.a.mod) or `_disambiguate_module_qn` suffixes a
        # qn an earlier-parsed sibling already owns. Keying on the path-derived
        # form swept a qn nothing ever recorded, so a mod.rs deletion left its
        # registry and simple-name entries behind and Pass 3 kept resolving
        # calls into definitions that no longer exist. The Rust and C# import
        # blocks below already re-derive the recorded qn for this reason.
        # A source file that was never parsed recorded nothing; the
        # path-derived form is the only prefix available for it, and it owns
        # no recorded qn that this could wipe.
        #
        # Unless another file holds that qn now. A same-stem survivor re-parses
        # with its claim dropped, after a sibling parsed earlier in the run took
        # the bare qn (`util.c` beside `util.h`); sweeping it deregistered the
        # sibling's fresh definitions, still unflushed and so not read back, and
        # the sibling's calls resolved to nothing until a fresh index (reported
        # on #2586). The survivor's own old state went before the parse.
        #
        # A file no tree-sitter language parses (`shapes.txt`, trybuild's
        # `user.stderr`, a Markdown or ast-grep tier file) never records a
        # module qn, and its path-derived form is the qn of the source file
        # sharing its stem: clearing `pkg/shapes.txt` swept the definitions
        # and class records `pkg/shapes.py` holds. A dependent re-parse of
        # `shapes.py` earlier in the same run then resolved its calls against
        # a registry that had lost them, and the next sync saw nothing to
        # redo (issue #2463). Such a file owns no module state to sweep.
        module_map = self.factory.definition_processor.module_qn_to_file_path
        recorded_qns = _module_qns_at(module_map, file_path)
        if (
            pending := self._pending_flux_sweep.pop(relative_path.as_posix(), None)
        ) is not None and pending[1] == file_path:
            if module_map.get(pending[0]) in (None, file_path):
                recorded_qns.add(pending[0])
        if recorded_qns:
            # With the bodied inline `mod`s the seed read back for the file and
            # kept out of the map (issue #3810): the function spans read back
            # from the graph key a function in one by the `mod`'s Module, so
            # without them the sweep took the spans for another file's and
            # kept those functions registered, a deleted one still resolvable
            # and a kept one registered again as a `@line` duplicate.
            module_qn_prefixes = recorded_qns | self._graph_inline_mods.get(
                file_path, set()
            )
        elif (
            get_language_for_extension(parser_extension(file_path)) is not None
            and module_map.get(path_derived_qn) is None
        ):
            module_qn_prefixes = {path_derived_qn}
        else:
            module_qn_prefixes = set()
        self._drop_module_import_state(file_path, recorded_qns, module_qn_prefixes)
        owned_qns, foreign_qns = self._span_ownership(
            module_qn_prefixes, relative_path, frontend_current
        )
        qns_to_remove = self._sweep_function_registry(
            file_path, module_qn_prefixes, owned_qns, foreign_qns
        )

        owned_natural = self._prune_method_return_types(
            module_qn_prefixes, qns_to_remove, owned_qns, foreign_qns
        )

        # Four more C# side tables, the same defect for four more maps (issue
        # #1769). Extracted so this already-long sweep does not grow further.
        self._prune_csharp_side_tables(
            qns_to_remove=qns_to_remove,
            owned_natural=owned_natural,
            foreign_qns=foreign_qns,
            module_qn_prefixes=module_qn_prefixes,
        )

        # The two cross-language class-keyed maps, same defect for two more
        # (issue #1772). Separate from the C# sweep above because every
        # language's class ingest writes these.
        self._prune_class_keyed_maps(module_qn_prefixes, file_path)

        self._drop_module_records(file_path, qns_to_remove)
        self._drop_module_parse_records(file_path, module_qn_prefixes, qns_to_remove)

    def _drop_module_parse_records(
        self, file_path: Path, module_qn_prefixes: set[str], qns_to_remove: set[str]
    ) -> None:
        """Drop what the definition pass keyed on the removed file's modules
        and on the definitions the sweep removed."""
        # Last: the ownership read above takes this file's span records as
        # the definitions it owns. A re-parse drops the records it writes
        # again (issue #1019); a deleted module is never parsed again, so its
        # spans, its folded overloads, its Go package clause, its Rust and C#
        # method records and its cached captures stayed on a reused updater,
        # which a fresh index of the same tree never holds (issue #3787). On
        # the prefixes the sweep used, so a span read back from the graph by
        # a fresh updater, keyed by the path-derived qn, goes too.
        dp = self.factory.definition_processor
        for qn in module_qn_prefixes:
            dp.function_locations.drop_module(qn)
            dp.folded_overloads.pop(qn, None)
            dp.go_package_names.pop(qn, None)
        for qn in qns_to_remove:
            dp.rust_function_modules.pop(qn, None)
        dp.csharp_methods.difference_update(qns_to_remove)
        self._forget_evicted_captures(file_path)

    def _drop_module_import_state(
        self, file_path: Path, recorded_qns: set[str], module_qn_prefixes: set[str]
    ) -> None:
        """Drop the import-side state a removed file's module qns recorded."""
        imports = self.factory.import_processor
        for prefix in module_qn_prefixes:
            imports.php_functions.drop(prefix)
            imports.commonjs_direct_exports.pop(prefix, None)
            imports.esm_default_exports.pop(prefix, None)
        # A deleted file is no writer: its mod-scope registry entries must
        # not weigh in the next arbitration (a modified file re-drops this
        # in its own re-parse, harmlessly twice). The drop keys on the qn
        # the parse actually RECORDED, which can differ from any path-derived
        # form twice over: mod.rs collapses to its directory, and
        # _disambiguate_module_qn suffixes a qn whose bare form an
        # earlier-parsed file already owns (src/a/mod.rs beside src/a.rs or
        # src/a.py records as ...a.rs). Recomputing from the path would wipe
        # the bare qn's real owner, which this event does not re-parse, while
        # the deleted file's own writers kept voting forever. A Rust file
        # with no recorded qn was never parsed and owns no import state.
        # Before the drop below: retracting the file's shadows writes back
        # into the import maps of the modules it shadowed.
        if file_path.suffix == cs.EXT_RS:
            for qn in recorded_qns:
                imports.drop_rust_module_import_state(qn)
        # Every language's import map and the tables beside it go, or a reused
        # updater's project index keeps a deleted module's `imports` line that
        # a fresh index of the same tree does not have (issue #3787). On the
        # qns the parse recorded: the path-derived fallback can name another
        # file's inline module, whose imports this event does not re-parse.
        is_c_family = file_path.suffix in (*cs.C_EXTENSIONS, *cs.CPP_EXTENSIONS)
        for qn in recorded_qns:
            if is_c_family:
                imports.drop_cpp_module_import_state(qn)
            else:
                imports.drop_module_import_state(qn)

    def _span_ownership(
        self,
        module_qn_prefixes: set[str],
        relative_path: Path,
        frontend_current: bool,
    ) -> tuple[set[str], Container[str]]:
        """The qns this file's span records own, and those another file owns."""
        # Ownership guard for the prefix sweep: another file's inline-mod
        # chain can share this file's qn prefix (the #1017 shape), and a
        # sweep by prefix alone deregisters functions that file still owns —
        # they are never re-registered because it is not re-parsed. The span
        # records key by the REGISTERING file's module qn, so a qn recorded
        # under a module this event does not touch survives (issue #1025).
        # Uses the same set the prefix sweep uses, INCLUDING its path-derived
        # fallback. `recorded_qns` is filled only when a file is parsed
        # (`DefinitionProcessor.process_file`), so on a FRESH updater doing a
        # scoped re-ingest it is empty -- and an empty `touched_modules` makes
        # every rehydrated span foreign, which protects the whole graph from a
        # sweep that then removes nothing. The re-parse re-registers a qn the
        # rehydrated registry still holds and lands on a `@1` DUP_QN variant
        # instead of the clean name (issue #1719). The prefix sweep already
        # falls back to the path-derived qn for exactly this case; ownership
        # has to fall back with it, or the two disagree about which modules
        # this event touches.
        touched_modules = module_qn_prefixes
        # The mirror of foreign_qns, and the reason the prefix sweep is not
        # sufficient on its own: a definition's qn does not have to sit under
        # the qn of the file that registered it. A Go method is keyed by its
        # RECEIVER TYPE's module, so `func (t T) M()` in pkg/methods.go
        # registers `proj.pkg.types.T.M` when `T` is declared in pkg/types.go.
        # No prefix of methods.go matches that qn, so the entry survived this
        # cleanup and the re-parse registered a second Method beside it as
        # `...T.M@3` (issue #1659). The span records already name the
        # registering module, which is exactly the ownership this needs.
        locations = self.factory.definition_processor.function_locations
        # A before-definitions pass has already registered the current
        # versions of covered files, which the parser skips (#1025). On a
        # watch event no compiler ran: only other files protect a name.
        registry = self.function_registry
        direct = (
            set()
            if frontend_current
            else registry.withdraw_source(relative_path.as_posix())
        )
        if isinstance(locations, FunctionLocations):
            return locations.recorded_by(touched_modules) | direct, _ForeignQns(
                locations, touched_modules, registry.sourced_names()
            )
        owned, foreign = _scanned_span_ownership(locations, touched_modules)
        return owned | direct, foreign | registry.sourced_names()

    def _sweep_function_registry(
        self,
        file_path: Path,
        module_qn_prefixes: set[str],
        owned_qns: set[str],
        foreign_qns: Container[str],
    ) -> set[str]:
        """Deregister the removed file's definitions; the qns removed."""
        qns_to_remove = set()

        # A directory may share a sibling FILE's stem, and then the module qns
        # nest: `proj/a.py` records `proj.a` while `proj/a/b.py` records
        # `proj.a.b`. Deleting `a.py` matches the prefix `proj.a.` and would
        # take `b.py`'s definitions with it, though `b.py` still exists and
        # this event does not re-parse it, so nothing restores them (issue
        # #1773). `foreign_qns` does not save them: it is built from function
        # SPAN records, so it protects `proj.a.b.Nested.deep` while leaving
        # the class `proj.a.b.Nested`, which records no span -- exactly the
        # asymmetry measured on `A.cs` beside `A/B.cs`, and reproduced here on
        # `a.py` beside `a/b.py`. The sweep is language-agnostic, so this is
        # not a C#-only shape.
        #
        # Ownership must come from a RECORD, not from the qn's shape. The
        # obvious rule -- keep a qn that also sits under a longer surviving
        # module -- is wrong for C#, whose class qn embeds its namespace:
        # `proj/Core.cs` with `namespace Util` yields `proj.Core.Util.Helper`,
        # sitting under the SIBLING module `proj.Core.Util` from
        # `proj/Core/Util.cs`. That rule would keep `Helper` after deleting
        # the file that declares it (measured; caught in review of #1844).
        # #1769 hit the same trap and answered it the same way, with an
        # explicit owner record.
        #
        # `class_owner_module` is that record, cross-language and written by
        # every language's ingest (#1772). A qn whose declaring module is
        # still mapped to a file, and is not itself being deleted, belongs to
        # a file that still exists: keep it. A qn with no recorded owner is
        # left to the prefix rule, which is the pre-existing behaviour.
        owner_module = self.factory.definition_processor.class_owner_module
        live_modules = set(self.factory.definition_processor.module_qn_to_file_path)
        # `class_owner_module` is written at INGEST, so a definition carried
        # over by a REHYDRATE has no entry there and would fall back to the
        # prefix rule. `rehydrated_definition_paths` is the record for exactly
        # those, written when the row is read back from the graph, and it
        # already serves as ownership evidence in `_prune_class_keyed_maps`.
        # Consulting both means an unchanged sibling's class is protected on
        # an incremental run too, not only on the run that parsed it (raised
        # in review of #1844; pre-existing on main, which loses it either way).
        rehydrated = self.factory.definition_processor.rehydrated_definition_paths
        deleted_rel = cached_relative_path(file_path, self.repo_path).as_posix()
        # "Not the file being deleted" is not enough: a definition recorded
        # against a file removed EARLIER also has a different path, and would
        # be preserved as a stale entry that goes on steering call resolution
        # (raised by CodeRabbit on #1844). Require the recorded path to belong
        # to a module that is still live.
        # Built on the first rehydrated qn that asks: most sweeps meet none,
        # and the set walks every module (issue #3781).
        live: list[set[str]] = []

        def live_paths() -> set[str]:
            if not live:
                live.append(
                    {
                        cached_relative_path(path, self.repo_path).as_posix()
                        for path in self.factory.definition_processor.module_qn_to_file_path.values()
                    }
                )
            return live[0]

        def _owned_by_a_surviving_file(qn: str) -> bool:
            owner = owner_module.get(qn)
            if owner is not None:
                return owner not in module_qn_prefixes and owner in live_modules
            # The rehydrated half: owned by a file that is not the one being
            # deleted. Compared as a relative posix path, the form the
            # rehydrate stores.
            rehydrated_path = rehydrated.get(qn)
            if rehydrated_path is not None:
                return (
                    str(rehydrated_path) != deleted_rel
                    and str(rehydrated_path) in live_paths()
                )
            return False

        self._deregister_swept_qns(
            module_qn_prefixes,
            owned_qns,
            foreign_qns,
            qns_to_remove,
            _owned_by_a_surviving_file,
        )

        if qns_to_remove:
            logger.debug(
                "  - Removing {count} QNs from function_registry",
                count=len(qns_to_remove),
            )
        return qns_to_remove

    def _deregister_swept_qns(
        self,
        module_qn_prefixes: set[str],
        owned_qns: set[str],
        foreign_qns: Container[str],
        qns_to_remove: set[str],
        owned_by_a_surviving_file: Callable[[str], bool],
    ) -> None:
        """Deregister every registry qn the removed file owns."""
        under = _prefix_test(module_qn_prefixes)
        # Only a qn under one of the prefixes or among `owned_qns` can go: the
        # registry's trie lists the first without reading every qn the
        # project registered, which each of a large sync's re-parsed files
        # did (issue #3781). Removing a qn leaves the same registry in any
        # order.
        registry = self.function_registry
        candidates = {
            qn
            for prefix in module_qn_prefixes
            for qn in registry.names_under(prefix)
            if qn in registry and under(qn)
        }
        candidates.update(qn for qn in owned_qns if qn in registry)
        for qn in sorted(candidates):
            matched_prefix = under(qn)
            if matched_prefix and qn not in owned_qns and owned_by_a_surviving_file(qn):
                # Declared by a file that still exists; the prefix match is an
                # accident of the shared stem. `owned_qns` still wins, since
                # that is this file's own span-record evidence.
                continue
            if (matched_prefix or qn in owned_qns) and qn not in foreign_qns:
                qns_to_remove.add(qn)
                del self.function_registry[qn]

    def _prune_method_return_types(
        self,
        module_qn_prefixes: set[str],
        qns_to_remove: set[str],
        owned_qns: set[str],
        foreign_qns: Container[str],
    ) -> set[str]:
        """Drop the removed file's method return types; its owned natural qns."""
        # `method_return_types` is the same defect for a different map (issue
        # #1738): C++, Rust and Dart free functions, every language's methods
        # and Go receiver methods record their return type under the
        # definition's qn, and this sweep never reached it. A Go method is
        # keyed by its RECEIVER's module, so its qn can sit under a prefix this
        # file does not own. Ownership therefore comes from the SPAN records
        # (`owned_qns`), not from the registry sweep alone: a receiver method
        # whose registry row is already gone never enters `qns_to_remove`,
        # and no prefix of the declaring file matches it, so its return type
        # outlived both (#1752 review). The prefix arm covers an entry filed
        # under this file's own module; `foreign_qns` protects a qn another
        # file still owns, as it does for the registry, EXCEPT where this
        # file owns the qn too: the map holds one value per qn, the deleted
        # definition may be the one that wrote it, and the survivor is not
        # re-parsed by this event, so the entry goes and the next parse of
        # the survivor re-records it. A missing type is a degraded answer; a
        # stale one is a wrong answer (#1752 review).
        # Ownership is compared on the NATURAL qn on both sides: the map is
        # usually keyed by it even when the registry filed the definition as
        # a `@line` duplicate (the second declaration of one receiver method
        # writes `...A.Clone`, its span record says `...A.Clone@3`), and a
        # few writers (deferred Rust functions, duplicate C++ out-of-class
        # methods) key the map by the `@line` name itself (#1752 review).
        # The C# map (`csharp_method_return_types`, keyed the same way with a
        # (type, arity) value) is the same defect for a third map (issue
        # #1753), so both are swept by one filter.
        type_inference = self.factory.type_inference
        method_return_types = (
            type_inference.method_return_types.keys()
            | type_inference.csharp_method_return_types.keys()
        )
        owned_natural = {_natural_qn(qn) for qn in owned_qns}
        under = _prefix_test(module_qn_prefixes)
        stale_method_qns = [
            qn
            for qn in method_return_types
            if qn in qns_to_remove
            or _natural_qn(qn) in owned_natural
            or (qn not in foreign_qns and under(qn))
        ]
        if stale_method_qns:
            self.factory.type_inference.drop_method_return_types(stale_method_qns)
        return owned_natural

    def _drop_module_records(self, file_path: Path, qns_to_remove: set[str]) -> None:
        """Drop the removed file's simple-name, module and rehydrated records."""
        # A sweep that removed nothing shrinks no set, and a set holding none
        # of the removed qns stays as it is: neither is rebuilt (issue #3781).
        for simple_name, qn_set in (
            self.simple_name_lookup.items() if qns_to_remove else ()
        ):
            if qn_set.isdisjoint(qns_to_remove):
                continue
            original_count = len(qn_set)
            new_qn_set = qn_set - qns_to_remove
            if len(new_qn_set) < original_count:
                self.simple_name_lookup[simple_name] = new_qn_set
                # Deleting `ILog.Info(string)` invalidated `Info(string)`, not
                # `Info`: a lookup cached for the name would keep answering
                # with the removed definition on a reused updater.
                self.function_registry.invalidate_name(simple_name)
                logger.debug("  - Cleaned simple_name '{name}'", name=simple_name)

        # The file no longer owns any module qn: a replacement with the same
        # stem (util.js -> util.ts) must take the bare qn a clean index gives
        # it, and a re-parse re-registers its own entry (issue #1575).
        qn_to_path = self.factory.definition_processor.module_qn_to_file_path
        # The qn read back from the graph goes with the map entry, keyed on
        # the qn the graph RECORDED (a disambiguated `util.py` beside
        # `util.js`, a `mod.rs` directory), never on the path-derived prefix,
        # which for a same-stem sibling names the SURVIVOR's qn.
        # `known_module_paths` would otherwise keep offering the deleted
        # module to deferred resolution as a live internal target on a
        # reused updater (issue #1575).
        for qn in _module_qns_at(qn_to_path, file_path):
            del qn_to_path[qn]
            self._rehydrated_module_qns.discard(qn)
        # Its inline `mod`s too, which the seed kept out of the map: a re-parse
        # declares again those it still holds.
        self._rehydrated_module_qns.difference_update(
            self._graph_inline_mods.pop(file_path, ())
        )
        # The ast-grep tier's modules go too: the findings pass reads its map
        # as well, so a file excluded on a reused updater would keep writing
        # findings for the Module the delete just removed (issue #2781).
        tier_map = self.ast_grep_tier.module_qn_to_file_path
        for qn in [qn for qn, path in tier_map.items() if path == file_path]:
            del tier_map[qn]
        # The paths read back from the graph for an earlier incremental run
        # go with the registry entries: `_module_language` falls through to
        # them for a definition qn, and a replacement in another language
        # (util.rs -> util.py) would otherwise still answer RUST for the qn
        # its new file re-registers (issue #1575).
        rehydrated = self.factory.definition_processor.rehydrated_definition_paths
        for qn in qns_to_remove:
            rehydrated.pop(qn, None)

    def _prune_csharp_side_tables(
        self,
        qns_to_remove: set[str],
        owned_natural: set[str],
        foreign_qns: Container[str],
        module_qn_prefixes: set[str],
    ) -> None:
        """Drop a removed file's entries from the four remaining C# maps.

        `remove_file_from_state` reached the registry, both return-type maps
        and `csharp_partial_groups`, but never `csharp_generic_methods`,
        `csharp_class_generic_arity`, `csharp_local_functions` or
        `csharp_extension_methods` (issue #1769): a deleted file's entries
        survived on a reused updater and went on steering resolution at a
        definition that is gone. Same defect class as #1668, #1738 and #1753.

        Three of the four key by the DEFINITION's qn, so they take exactly
        the filter the registry sweep and the return-type maps use: already
        swept, or owned by this file's span records on the natural qn, or
        under one of its module prefixes with `foreign_qns` excluded.
        `csharp_class_generic_arity` keys by a CLASS qn instead. Classes
        record no function span, so `owned_natural` can never name one and
        `foreign_qns` is vacuous for them; ownership comes from the module
        index instead. A class qn does sit under the module qn of its
        declaring file, but it can equally sit under a SHORTER module qn
        belonging to a different file: `proj/A.cs` records `proj.A` and
        `proj/A/B.cs` records `proj.A.B`, so deleting `A.cs` on the prefix
        alone would take `B.cs`'s `proj.A.B.N.Nested` with it. A qn under a
        surviving module is therefore kept, whichever prefix also matches.
        A partial type's other halves are separate qns under their own
        modules and each is pruned by its own deletion.
        """

        def owned(qn: str) -> bool:
            return (
                qn in qns_to_remove
                or _natural_qn(qn) in owned_natural
                or (qn not in foreign_qns and self._under(qn, module_qn_prefixes))
            )

        type_inference = self.factory.type_inference
        extension_owners = {
            owner
            for entries in type_inference.csharp_extension_methods.values()
            for owner, *_rest in entries
        }
        function_qns = {
            qn
            for qn in (
                type_inference.csharp_generic_methods
                | type_inference.csharp_local_functions.keys()
                | type_inference.csharp_call_shapes.keys()
                | extension_owners
            )
            if owned(qn)
        }
        # `foreign_qns` is built from function span records, and a class
        # registers none, so for a class qn it is vacuously false and cannot
        # protect anything. Ownership comes from a record written at INGEST
        # instead of being inferred from the qn, because the qn cannot yield
        # it: a C# class qn embeds its namespace, so `proj/Core.cs` declaring
        # `namespace Util` produces `proj.Core.Util.Helper`, which sits under
        # the SIBLING module `proj.Core.Util` (`proj/Core/Util.cs`). Both a
        # prefix rule and a longest-prefix rule therefore attribute that
        # class to the wrong file and err in both directions -- deleting the
        # sibling drops a live class, and deleting its real declarer keeps a
        # dead one (#1769 review). A class with no recorded owner (ingested
        # before this map existed) is left alone rather than guessed at.
        owner_module = type_inference.csharp_class_owner_module
        class_qns = {
            qn
            for qn in type_inference.csharp_class_generic_arity
            if owner_module.get(qn) in module_qn_prefixes
        }
        if function_qns or class_qns:
            type_inference.drop_csharp_side_tables(function_qns, class_qns)

    def _prune_class_keyed_maps(
        self, module_qn_prefixes: set[str], file_path: Path
    ) -> None:
        """Drop a removed file's entries from `class_inheritance`,
        `class_field_types` (with the Rust guard-inner and element maps), the
        C# partial groups and the parsed implementer pairs.

        All three are keyed by a CLASS qn; the first two were never mentioned
        in `remove_file_from_state`, so a deleted file's rows outlived it on a
        reused updater (issue #1772), and the partial groups were not either
        (issue #2016). That is a wrong answer rather than a
        missing one: `class_field_types` types a receiver reached through a
        field, and `class_inheritance` is walked to reach base-class members
        and drives the OVERRIDES arbitration -- both at a class that is gone.
        Same defect class as #1668, #1738, #1753 and #1769.

        Unlike #1769's four maps these are written by EVERY language, so the
        owner index consulted here is the cross-language `class_owner_module`
        rather than the C#-only one. Ownership is read from that record and
        never inferred from the qn, for the reason #1769's review established:
        a C# class qn embeds its namespace, so `proj/Core.cs` declaring
        `namespace Util` yields `proj.Core.Util.Helper`, which sits under the
        SIBLING module `proj.Core.Util`; a prefix rule errs in both directions
        there.

        Ownership comes from two records, because two different paths write
        `class_inheritance`. Classes this updater PARSED are keyed in
        `class_owner_module` at ingest. Classes it only REHYDRATED from the
        graph never reach that ingest, so an incremental run -- where most
        classes are rehydrated rather than re-parsed -- would otherwise leave
        every one of their entries behind, which is the very defect this
        closes. Their declaring file is already known: the rehydrate records
        `rehydrated_definition_paths[qn] = path`, the same map
        `remove_file_from_state` sweeps further down. That path is relative
        and posix-formed, so it is compared as such.
        """
        processor = self.factory.definition_processor
        owner_module = processor.class_owner_module
        stale = {
            qn
            for qn, module_qn in owner_module.items()
            if module_qn in module_qn_prefixes
        }
        # The rehydrated half. This runs BEFORE the caller's own
        # `rehydrated_definition_paths` sweep further down, so those rows are
        # still present to read; moving this call after that sweep would
        # silently stop pruning rehydrated classes.
        relative_posix = cached_relative_path(file_path, self.repo_path).as_posix()
        stale |= {
            qn
            for qn, path in processor.rehydrated_definition_paths.items()
            if path == relative_posix
        }
        # A Rust impl target with no class node is attributed by its own
        # record; it keys no class map, so it only leaves the pairs.
        impl_targets = _pop_owned(processor.rust_impl_owner_module, module_qn_prefixes)
        _drop_implementers(processor.interface_implementers, stale | impl_targets)
        # Mutated in place: TypeInference and the lazily built per-language
        # engines share these same dict objects by reference, so rebinding
        # any of them would leave those readers on the pre-prune state.
        for qn in stale:
            _drop_class_keyed_entry(processor, owner_module, qn)

    @staticmethod
    def _under(qn: str, module_qn_prefixes: Collection[str]) -> bool:
        """True when `qn` is one of the prefixes or sits beneath one."""
        return _prefix_test(module_qn_prefixes)(qn)

    def _existing_module_paths(self) -> frozenset[str] | None:
        """Paths of this project's Module nodes already in the graph.

        Empty when the sink has no query surface (offline writers, unit
        fakes) or answers with something that is not rows: such a sink holds
        no readable state worth deleting first. None when the sink CLAIMS
        readability but the query itself failed: the graph state is unknown,
        and treating it as empty would skip every delete and recreate the
        stale accumulation this probe exists to prevent.
        """
        fetch_all = getattr(self.ingestor, "fetch_all", None)
        if fetch_all is None:
            return frozenset()
        try:
            rows = fetch_all(
                cs.CYPHER_PROJECT_MODULE_PATHS,
                {
                    cs.KEY_PROJECT_NAME: self.project_name,
                    cs.KEY_PROJECT_PREFIX: self.project_name + ".",
                },
            )
        except Exception:
            return None
        try:
            # A row without a qualified name (an older reader's shape) keeps
            # the prefix rule the query itself applied.
            return frozenset(
                path
                for row in rows
                if isinstance(path := row.get(cs.KEY_PATH), str)
                and not _is_inline_module_path(path)
                and (
                    not isinstance(qn := row.get(cs.KEY_QUALIFIED_NAME), str)
                    or self._owns(qn)
                )
            )
        except (TypeError, AttributeError):
            return frozenset()

    def _capture_lacks_subtree_edges(self) -> bool:
        return not cs.SUBTREE_STRUCTURE_RELS.issubset(self.capture.enabled_rels) or (
            cs.NodeLabel.PARAMETER in self.capture.enabled_node_labels
            and cs.RelationshipType.HAS_PARAMETER not in self.capture.enabled_rels
        )

    def _ensure_project_node(self) -> None:
        (
            self._prior_subtree_incomplete,
            self._prior_subtree_unreadable,
        ) = self._read_prior_subtree_state()
        self._unmigrated_files_remaining = False
        project_props: PropertyDict = {
            cs.KEY_NAME: self.project_name,
            cs.KEY_ROOT_PATH: str(self.repo_path.resolve()),
        }
        if self._capture_lacks_subtree_edges() or not (
            self._prior_subtree_incomplete or self._prior_subtree_unreadable
        ):
            project_props[cs.KEY_CAPTURED_RELATIONSHIPS] = sorted(
                rel.value for rel in self.capture.enabled_rels
            )
        self._sink.ensure_node_batch(cs.NODE_PROJECT, project_props)

    def _stamp_complete_capture_if_migrated(self) -> None:
        """Stamp `Project.captured_relationships` once a full-capture project
        run has migrated every retained file from an incomplete/unknown prior
        capture (issue #3839)."""
        if (
            not (self._prior_subtree_incomplete or self._prior_subtree_unreadable)
            or self._capture_lacks_subtree_edges()
            or self._unmigrated_files_remaining
        ):
            return
        self._sink.ensure_node_batch(
            cs.NODE_PROJECT,
            {
                cs.KEY_NAME: self.project_name,
                cs.KEY_ROOT_PATH: str(self.repo_path.resolve()),
                cs.KEY_CAPTURED_RELATIONSHIPS: sorted(
                    rel.value for rel in self.capture.enabled_rels
                ),
            },
        )

    def _stamp_incomplete_capture(self) -> None:
        """Record an incomplete capture on `Project.captured_relationships` so
        later full-capture syncs use path-based subtree queries until every
        file is migrated (issue #3839, Greptile PR #3886)."""
        self._sink.ensure_node_batch(
            cs.NODE_PROJECT,
            {
                cs.KEY_NAME: self.project_name,
                cs.KEY_ROOT_PATH: str(self.repo_path.resolve()),
                cs.KEY_CAPTURED_RELATIONSHIPS: sorted(
                    rel.value for rel in self.capture.enabled_rels
                ),
            },
        )

    def _read_prior_subtree_state(self) -> tuple[bool, bool]:
        if self._capture_lacks_subtree_edges() or not isinstance(
            self.ingestor, QueryProtocol
        ):
            return False, False
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_PROJECT_CAPTURED_RELATIONSHIPS,
                {cs.KEY_PROJECT_NAME: self.project_name},
            )
        except Exception:
            return False, True
        if (
            not isinstance(rows, list)
            or not rows
            or not isinstance(rows[0], dict)
            or cs.KEY_CAPTURED_RELATIONSHIPS not in rows[0]
        ):
            return False, False
        stored = rows[0][cs.KEY_CAPTURED_RELATIONSHIPS]
        if not isinstance(stored, list):
            return True, False
        stored_names = {str(rel) for rel in stored}
        return (
            not {rel.value for rel in cs.SUBTREE_STRUCTURE_RELS}.issubset(stored_names),
            False,
        )

    def _use_path_subtree_queries(self) -> bool:
        return (
            self._capture_lacks_subtree_edges()
            or self._prior_subtree_incomplete
            or self._prior_subtree_unreadable
        )

    def _delete_module_entities(self, file_key: str) -> None:
        """Remove a changed/deleted file's Module subtree from the graph.

        The incremental path re-parses a changed file and re-adds its
        entities, but the entities the previous parse contributed (the
        Module and everything it DEFINES, plus their IMPORTS/CALLS edges via
        DETACH) must be removed first; otherwise renamed-away Function/Class/
        Method nodes and their edges linger alongside the new ones. When the
        `structure` capture group's subtree edges are absent, definitions are
        matched by `path` and project ownership instead (issue #3839).
        """
        if isinstance(self.ingestor, QueryProtocol):
            params: PropertyDict = {
                cs.KEY_PATH: file_key,
                cs.KEY_PROJECT_NAME: self.project_name,
                cs.KEY_PROJECT_PREFIX: self.project_name + ".",
                cs.KEY_NESTED_PROJECTS: self._nested_project_names(),
            }
            by_path = self._use_path_subtree_queries()
            if self.capture.rel_enabled(cs.RelationshipType.FLOWS_TO):
                self._remember_prior_flows(self.ingestor, params, by_path=by_path)
            delete_query = (
                cs.CYPHER_DELETE_FILE_DEFINITIONS
                if by_path
                else cs.CYPHER_DELETE_MODULE
            )
            self.ingestor.execute_write(delete_query, params)

    def _remember_prior_flows(
        self, ingestor: QueryProtocol, params: PropertyDict, *, by_path: bool = False
    ) -> None:
        """Hand the flow walk the resource flows the delete is about to take.

        One composed through a callee in a file the run does not re-parse
        (`log(os.getenv("K"))` with `log` printing, unchanged) cannot be
        rebuilt from the caller, and the walk puts it back while the caller
        still makes that call (review of PR #2759). A failed read keeps none.
        """
        query = (
            cs.CYPHER_MODULE_RESOURCE_FLOWS_BY_PATH
            if by_path
            else cs.CYPHER_MODULE_RESOURCE_FLOWS
        )
        try:
            rows = ingestor.fetch_all(query, params)
        except Exception as error:
            logger.debug(
                "Could not read the prior resource flows of {path}: {error}",
                path=params[cs.KEY_PATH],
                error=error,
            )
            return
        flows: list[PriorResourceFlow] = []
        for row in rows:
            values = [row.get(key) for key in cs.PRIOR_FLOW_COLUMNS]
            through = row.get(cs.PRIOR_FLOW_THROUGH)
            via = row.get(cs.KEY_VIA)
            if all(isinstance(value, str) for value in values):
                flows.append(
                    PriorResourceFlow(
                        *(str(value) for value in values),
                        through=tuple(
                            str(qn)
                            for qn in (through if isinstance(through, list) else ())
                        ),
                        via=via if isinstance(via, str) else "",
                    )
                )
        self.factory.call_processor.remember_prior_flows(flows)

    def _nested_project_names(self) -> list[str]:
        """Registered projects whose names extend this one, whose modules
        the prefix-scoped module delete must leave alone (issue #1985)."""
        prefix = f"{self.project_name}{cs.SEPARATOR_DOT}"
        return [
            name for name in self._registered_project_names() if name.startswith(prefix)
        ]

    def _stored_project_root(self) -> str | None:
        """The root the graph's project of this name was last indexed from.

        A graph that cannot answer raises instead of reading as "no root":
        the cache would then be trusted for another repository's code, and
        the Project write that follows replaces the root that shows it
        (review of PR 2499). A write-only sink holds no project to own.
        """
        if not isinstance(self.ingestor, QueryProtocol):
            return None
        rows = self._graph_rows(
            cq.CYPHER_PROJECT_ROOT_PATH, {cs.KEY_PROJECT_NAME: self.project_name}
        )
        root = rows[0].get(cs.KEY_ROOT_PATH) if rows else None
        if rows and root == str(self.repo_path.resolve()):
            failures = rows[0].get(cs.KEY_CALL_PASS_FAILURES)
            if isinstance(failures, list):
                self._previous_call_failures.update(
                    key for key in failures if isinstance(key, str)
                )
        return root if isinstance(root, str) and root else None

    def _retire_legacy_dotted_project(self) -> None:
        """Remove the project this checkout was indexed under before #2412.

        A checkout at `acme.web/` used to default to project `acme.web`,
        whose qualified names alias project `acme`'s package `web`. Syncing
        under the new default would leave that project beside it (review of
        PR 2497). It goes only once this run is committed, so a failed sync
        keeps it; its vectors go first, since they are keyed by node id and
        cannot be found once the nodes are gone, and while they cannot be
        deleted the project stays for the next sync to try again.
        """
        ingestor = self.ingestor
        if not isinstance(ingestor, QueryProtocol):
            return
        legacy = self._legacy_dotted_project()
        if legacy is None:
            return
        try:
            if not self._delete_legacy_embeddings(legacy):
                logger.warning(
                    ls.LEGACY_DOTTED_PROJECT_VECTORS_KEPT.format(legacy=legacy)
                )
                return
            ingestor.execute_write(
                cq.CYPHER_RETIRE_PROJECT,
                {
                    cs.KEY_PROJECT_NAME: legacy,
                    cs.KEY_PROJECT_PREFIX: f"{legacy}{cs.SEPARATOR_DOT}",
                },
            )
            # What `delete_project` sweeps after its walk: shared nodes the
            # retired project alone anchored.
            ingestor.execute_write(cs.CYPHER_DELETE_ORPHAN_EXTERNAL_MODULES)
            prune_unanchored_resources(ingestor)
        except Exception as e:
            # The sync itself succeeded; the next one tries again.
            logger.warning(
                f"Could not remove project '{legacy}', this checkout's graph from before project names could not hold '.': {e}. The next sync tries again"
            )
            return
        logger.info(
            f"Removed project '{legacy}', which this checkout was indexed under before project names could not hold '.'; it is now project '{self.project_name}'"
        )

    def _legacy_dotted_project(self) -> str | None:
        """The pre-#2412 project of this checkout, if it can be removed.

        Only an unnamed directory run has one, and only a project whose
        recorded root is this checkout is it. It is kept while another
        project's name is a prefix of it (`acme`) or extends it
        (`acme.web.api`): their qualified names overlap, so some of its nodes
        may be that project's too.
        """
        if self.project_named or self._single_file is not None:
            return None
        legacy = self.repo_path.resolve().name
        if legacy == self.project_name or cs.SEPARATOR_DOT not in legacy:
            return None
        try:
            roots = project_roots_from_rows(
                self._graph_rows(cq.CYPHER_LIST_PROJECTS, None)
            )
        except Exception:
            return None
        root = roots.get(legacy)
        if root is None or Path(root).resolve() != self.repo_path.resolve():
            return None
        sharing = sorted(
            name
            for name in roots
            if name != legacy and legacy.startswith(f"{name}{cs.SEPARATOR_DOT}")
        )
        if sharing:
            logger.warning(
                "Project '{legacy}' is this checkout's graph from before project names could not hold '.', and it is now project '{project}'. '{legacy}' is kept because its nodes may also belong to project(s) {sharing}; remove it with `cgr delete-project -n {legacy}`, then sync {sharing} again".format(
                    legacy=legacy,
                    project=self.project_name,
                    sharing=", ".join(sharing),
                )
            )
            return None
        descendants = sorted(
            name for name in roots if name.startswith(f"{legacy}{cs.SEPARATOR_DOT}")
        )
        if descendants:
            logger.info(
                ls.LEGACY_DOTTED_PROJECT_KEPT_FOR_DESCENDANTS.format(
                    legacy=legacy,
                    project=self.project_name,
                    descendants=", ".join(descendants),
                )
            )
            return None
        return legacy

    def _delete_legacy_embeddings(self, legacy: str) -> bool:
        # A failed read raises: without the ids the vectors could never be
        # found again, so the project must stay until a read succeeds. A
        # failed delete, which the vector store logs and swallows, returns
        # False for the same reason (review of PR 2497).
        rows = self._graph_rows(
            cs.CYPHER_QUERY_PROJECT_NODE_IDS, {cs.KEY_PROJECT_NAME: legacy}
        )
        node_ids = [
            node_id
            for row in rows
            if isinstance(node_id := row.get(cs.KEY_NODE_ID), int)
        ]
        if not node_ids:
            return True
        from .vector_store import delete_project_embeddings

        return delete_project_embeddings(legacy, node_ids)

    def _drop_cache_if_graph_lost(self, previous_root: str | None = None) -> None:
        """Discard the hash cache when the graph no longer holds this project.

        The cache lives inside the repo, but the database is shared: cleaning
        the database while indexing another repo, an MCP wipe_database, or a
        fresh Memgraph instance voids the cache without touching it, and an
        incremental sync that trusts it would skip every file and leave the
        project silently empty.

        The same holds when another repository was synced under this name
        since: the project has modules, but they are that repository's, and
        a cache trusted here would report the other code as in sync (#2411).
        A project with no recorded root proves nothing either way.
        """
        cache_path = self.state_dir / cs.HASH_CACHE_FILENAME
        if not cache_path.is_file():
            return
        if (
            previous_root is not None
            and Path(previous_root).resolve() != self.repo_path.resolve()
        ):
            logger.warning(
                f"Project '{self.project_name}' in the graph was last indexed from {previous_root}, not this repository; discarding the hash cache and rebuilding fully."
            )
            self._discard_hash_cache(cache_path)
            return
        fetch_all = getattr(self.ingestor, "fetch_all", None)
        if fetch_all is None:
            return
        try:
            rows = fetch_all(
                cs.CYPHER_COUNT_PROJECT_MODULES,
                {
                    cs.KEY_PROJECT_NAME: self.project_name,
                    cs.KEY_PROJECT_PREFIX: self.project_name + ".",
                },
            )
        except Exception:
            # A graph that cannot answer (connection refused, a sink that
            # rejects reads) cannot invalidate the cache: fail open.
            return
        try:
            # count() always yields exactly one row; anything else means the
            # sink did not really answer and cannot invalidate the cache.
            count = int(rows[0][cs.KEY_COUNT])
        except (KeyError, IndexError, TypeError, ValueError):
            return
        if count:
            return
        if self._previous_build_unfinished():
            # Nothing was wiped: that build stopped before any of its modules
            # reached the graph.
            logger.info(ls.PREVIOUS_SYNC_UNFINISHED, project=self.project_name)
        else:
            logger.warning(ls.HASH_CACHE_ORPHANED.format(project=self.project_name))
        self._discard_hash_cache(cache_path)

    def _discard_hash_cache(self, cache_path: Path) -> None:
        # Discarding is best-effort by intent: `missing_ok=True` already says a
        # cache that is not there is fine, and a cache that cannot be REMOVED
        # is the same situation one step later. Every other filesystem writer
        # on this path degrades quietly, so a read-only tree reaches here
        # having survived all of them and must not lose the whole indexing run
        # to a file it only wanted to delete (issue #1647).
        for stale in (
            cache_path,
            self.state_dir / cs.DIR_MTIMES_FILENAME,
            self.state_dir / cs.EXPOSES_CLEANUP_PENDING_FILENAME,
        ):
            try:
                stale.unlink(missing_ok=True)
            except OSError as e:
                # Failing to DELETE the file must not resurrect TRUSTING it.
                # The mtime fast path (`changed_at <= cache_mtime`) skips a
                # file before its hash is ever compared, and a real run stamps
                # the cache at or after its sources, so a surviving cache makes
                # every file look unchanged against hashes already known dead:
                # the run indexes nothing, and the next run repeats it forever
                # because the graph is still empty. Ignoring the cache in
                # memory gives this run the full rebuild the discard intended.
                self._cache_discarded_in_memory = True
                logger.warning(
                    "Could not discard the orphaned cache file {path} ({error}); this run ignores it and rebuilds fully, so nothing is lost, but the stale file is still on disk and EVERY later run pays the same full rebuild until it goes. Delete it by hand, or re-run once the path is writable",
                    path=stale,
                    error=e,
                )

    def _previous_build_unfinished(self) -> bool:
        """Whether the hash cache is the placeholder of a build that never committed.

        A full build writes an empty cache before its first graph write
        (`_read_frame_baseline`) and replaces it, stamping the parser fingerprint
        beside it, only at its commit point. An empty cache with no stamp is
        therefore a build that stopped short (Ctrl+C, a crash), and blaming a
        parser change or a wiped database for the rebuild that follows sent
        users looking for a cause that was not there (issue #2442). A graph
        built before the stamp existed has a cache naming its files, and a
        finished build that found no files stamps its parser all the same.
        """
        stamp = self.state_dir / cs.PARSER_FINGERPRINT_FILENAME
        return _load_parser_fingerprint(stamp) is None and _is_placeholder_hash_cache(
            self.state_dir / cs.HASH_CACHE_FILENAME
        )

    def _reparse_all_if_parser_changed(self) -> None:
        """Ignore the hash cache for this run when a parser input changed.

        The cache records which files the PREVIOUS inputs parsed; a file
        unchanged since then would be skipped, and whatever the new inputs
        emit for it (a property added to a node kind, a new edge) would
        never be written until the file happened to change. Treating the
        cache as dead re-parses every file once, and the completed run
        stamps the new fingerprint, so the next run parses nothing again
        (issue #1977). A re-parse only removes what a module DEFINES, so
        this is not a clean rebuild; the warning says what survives.
        """
        # No hash cache means a full build is coming: nothing to compare.
        if not (self.state_dir / cs.HASH_CACHE_FILENAME).is_file():
            return
        if self._previous_build_unfinished():
            # The empty cache names no file to force, so this run is the full
            # build it would be anyway; what changes is the reason given.
            logger.info(ls.PREVIOUS_SYNC_UNFINISHED, project=self.project_name)
            return
        stored = _load_parser_fingerprint(
            self.state_dir / cs.PARSER_FINGERPRINT_FILENAME
        )
        # A missing stamp on an existing graph means it was built by an
        # unknown (pre-fingerprint) parser: treat it as stale too, without
        # paying for a fingerprint computation that cannot match. The state
        # directory lets a toolchain probe that times out reuse an earlier
        # run's answer instead of reading as a missing toolchain.
        if stored is None or stored != compute_parser_fingerprint(
            repo_path=self.repo_path,
            capture=self.capture,
            state_dir=self.state_dir,
            engines=self.engines,
            python_frontend=self.python_frontend,
        ):
            self._parser_changed = True
            logger.warning(ls.PARSER_FINGERPRINT_MISMATCH)

    def _exclusions_match_last_run(self) -> bool:
        # Memoised: `_process_files` asks again to decide whether the graph's
        # own module paths must join reconciliation, and the answer must be
        # the same one the sync check acted on, logged once.
        if self._exclusion_match is not None:
            return self._exclusion_match
        stored = _load_exclusion_state(self.state_dir / cs.EXCLUSION_STATE_FILENAME)
        current = _exclusion_state(self.exclude_paths, self.unignore_paths)
        if stored is not None:
            # The cache and directory mtimes are repository-scoped, but the
            # graph they justify is project-scoped. A stamp from another
            # project cannot authorize this project's in-sync fast path
            # (issue #1987).
            if stored.get("project") != self.project_name:
                self._cache_project_match = False
                logger.info(
                    ls.EXCLUSION_SET_CHANGED.format(previous=stored, current=current)
                )
                self._exclusion_match = False
                return False
            self._cache_project_match = True
            # `named` stays informational for readers such as `cgr check`;
            # the sync decision compares the scope itself. Leaving `named` in
            # the comparison made every run with --project-name miss the
            # in-sync fast path (issue #1981).
            stored = {
                k: v for k, v in stored.items() if k not in _EXCLUSION_READER_KEYS
            }
        if stored == current:
            self._exclusion_match = True
            return True
        # A missing stamp means an index built before it existed, whose
        # exclusion set is unknown rather than known-equal -- the posture
        # `_reparse_all_if_parser_changed` takes for a missing fingerprint. Reported
        # apart from a real change so a user seeing an unexpected full pass
        # can tell which of the two they are looking at.
        if stored is None:
            self._cache_project_match = False
            # Only an index built before the stamp existed is being upgraded;
            # a repository never indexed has nothing to re-run "once", and a
            # first-time user was told otherwise (issue #2404).
            if (self.state_dir / cs.HASH_CACHE_FILENAME).is_file():
                logger.info(
                    "No recorded exclusion set for this graph, so it cannot be shown unchanged; re-running once to establish it. Expect this exactly once per existing index."
                )
            else:
                logger.debug(
                    "First index of this repository; recording its exclusion set"
                )
        else:
            logger.info(
                ls.EXCLUSION_SET_CHANGED.format(previous=stored, current=current)
            )
        self._exclusion_match = False
        return False

    def _is_already_in_sync(self) -> bool:
        if self._sync_state_forces_reparse():
            return False
        # The file half runs in the Rust frame directly (#3766).
        return engine_frame.require_in_sync(
            self._frame_state_inputs(),
            self._cache_discarded_in_memory or self._parser_changed,
        )

    def _frame_state_inputs(self) -> engine_frame.StateInputs:
        """Where the frame reads this run's state, and under which sets."""
        return engine_frame.StateInputs(
            repo_path=self.repo_path,
            cache_path=self.state_dir / cs.HASH_CACHE_FILENAME,
            dir_mtimes_path=self.state_dir / cs.DIR_MTIMES_FILENAME,
            exclude=self.exclude_paths,
            unignore=self.unignore_paths,
            cgr_home=None if self._state_dir_given else settings.CGR_HOME.expanduser(),
        )

    def _sync_state_forces_reparse(self) -> bool:
        if self._delombok_state_changed:
            # The overlay's effect changed while the checked-in bytes did
            # not; the affected files must reparse.
            return True
        if self._single_file is not None:
            return True
        if not (self.state_dir / cs.HASH_CACHE_FILENAME).is_file():
            return True
        # A skipped EXPOSES cleanup is owed: nothing on disk changed, so no
        # hash below would send the run into the endpoint passes that owe it
        # (issue #2193). Only a run that can do the cleanup is sent: with
        # EXPOSES capture off, or a sink that cannot query, it would delete
        # nothing and settle nothing, so every run would rescan for it.
        # Turning capture back on changes the parser fingerprint, and that run
        # re-parses and pays the debt.
        if (
            self._can_clean_exposes()
            and (self.state_dir / cs.EXPOSES_CLEANUP_PENDING_FILENAME).exists()
        ):
            return True
        if (self.state_dir / cs.PRUNE_PENDING_FILENAME).exists():
            return True
        if self._embeddings_owed():
            return True
        if _trace_carry_file(self.state_dir, self.project_name).exists():
            return True
        if self._changed_excluded_js_configs():
            return True
        # A Go module whose type check did not finish is owed one however
        # many runs since could not give it, and nothing on disk need change
        # meanwhile for a hash to send the run to it (go_types_owed.py).
        if self._go_types_owed.owed.retry:
            return True
        # Nothing on disk changes when only the exclusion set does, so no
        # hash or directory mtime below can see it: a file excluded by a CLI
        # flag alone would keep the Module, Class and Method nodes the last
        # run gave it (issue #1606). `.cgrignore` was covered only
        # incidentally, by being an indexed and hashed file itself.
        return not self._exclusions_match_last_run()

    def _log_generated_modules(self) -> None:
        prefixes = tuple(self.factory.definition_processor.generated_source_prefixes)
        if not prefixes:
            return
        count = sum(
            language == cs.SupportedLanguage.JAVA
            and path.relative_to(self.repo_path).as_posix().startswith(prefixes)
            for path, language in self._parsed_files
        )
        logger.info("Indexed {count} generated Java module(s) this run", count=count)

    def _register_generated_sources(self) -> None:
        # Annotation-processor output next to a build file (issue #1140):
        # carve those exact subtrees out of the target/build prune, register
        # them as Java import-probe roots, and stamp their modules generated.
        # Recomputed per run so a build that appears between watch runs is
        # picked up; no roots leaves everything exactly as before.
        roots = discover_generated_source_roots(self.repo_path, self.exclude_paths)
        dp = self.factory.definition_processor
        dp.generated_source_prefixes = generated_prefixes_for(roots)
        self.factory.import_processor.set_java_generated_roots(roots)
        # Rebuilt from the CONFIGURED base every run, never accumulated: a
        # root that vanished (target/ cleaned) must stop rescuing its subtree.
        patterns = unignore_patterns_for(roots)
        base = (
            frozenset(self._configured_unignore_paths)
            if self._configured_unignore_paths
            else frozenset()
        )
        combined = base | patterns
        resolved = combined if combined else None
        self.unignore_paths = resolved
        # The factory-owned processors hold their own copies for structure
        # traversal, import-time walks and the declaration tie-break; they must
        # prune identically or a sweep could read files the indexer skipped
        # (issue #1088 invariant). The factory derives that set from its own
        # slots rather than taking a list from here, because a list here failed
        # open when a third consumer was added (#1720).
        self.factory.propagate_unignore_paths(resolved)
        # Delombok overlay (issue #1140 tier 1): rebuilt per run so a jar or
        # annotation appearing between watch runs is picked up; empty means
        # raw parsing everywhere, exactly as before. The persisted identity
        # detects overlay CHANGES (jar appears/vanishes, version bump): the
        # affected files' cached hashes still match the checked-in source,
        # so without forcing them through a reparse the graph would keep
        # stale (or never gain) generated members.
        self._delombok_overlay = build_delombok_overlay(self.repo_path)
        previous = _load_delombok_state(self.state_dir / cs.DELOMBOK_STATE_FILENAME)
        current = {
            "identity": overlay_identity(self._delombok_overlay),
            "keys": sorted(self._delombok_overlay),
            # Two Lombok versions can expand identically today and diverge on
            # the next annotation edit; the version keeps the state honest.
            "lombok": current_lombok_identity(),
        }
        self._delombok_state_changed = previous != current
        self._delombok_stale_keys = (
            set(previous.get("keys", ())) | set(current["keys"])
            if self._delombok_state_changed
            else set()
        )
        # Held in memory until the run SUCCEEDS: persisting now would let a
        # crashed run convince its successor that the stale files were
        # already reprocessed. Single-file runs never commit it either.
        self._delombok_state_candidate = current

    def _collect_eligible_files(self) -> list[tuple[Path, str]]:
        if self._single_file is not None:
            if not should_skip_path(
                self._single_file,
                self.repo_path,
                exclude_paths=self.exclude_paths,
                unignore_paths=self.unignore_paths,
            ):
                file_key = cached_relative_path(
                    self._single_file, self.repo_path
                ).as_posix()
                return [(self._single_file, file_key)]
            return []

        self._collected_dir_mtimes = {}
        plan = engine_frame.require_file_plan(
            self.repo_path, self.exclude_paths, self.unignore_paths
        )
        _log_skipped_symlinks(self.repo_path, plan.symlinks)
        _log_skipped_entries(
            "Skipped {count} special file(s) (named pipes, sockets or devices), which are never opened: {paths}",
            plan.special,
        )
        _log_skipped_entries(
            "Skipped {count} path(s) whose names are not valid UTF-8, which the graph cannot store: {paths}",
            plan.undecodable,
        )
        return [(engine_frame.file_path(file), file.rel_path) for file in plan.files]

    def _filter_eligible_to_known_dirs(
        self, eligible_files: list[tuple[Path, str]]
    ) -> list[tuple[Path, str]]:
        if self._single_file is not None:
            return eligible_files
        known_dirs = {
            rel.as_posix()
            for rel in self.factory.structure_processor.structural_elements
        }
        if not known_dirs:
            return eligible_files
        return [
            (fp, key)
            for fp, key in eligible_files
            if PurePosixPath(key).parent.as_posix() in known_dirs
        ]

    def _single_file_frame_target(
        self, eligible_files: list[tuple[Path, str]]
    ) -> tuple[Path, str | None] | None:
        if self._single_file is None:
            return None
        target_key = eligible_files[0][1] if eligible_files else None
        return (self._single_file, target_key)

    @staticmethod
    def _reconciled_deleted_keys(
        chosen: engine_frame.FileChanges, scan: _FileScan
    ) -> set[str]:
        deleted_keys = set(chosen.deleted) - scan.unreadable_keys
        if scan.single_gone_key is not None:
            deleted_keys.add(scan.single_gone_key)
        return deleted_keys

    def _reset_full_build_caches(self, *, is_full_build: bool) -> None:
        if not is_full_build:
            return
        self.factory.definition_processor.reset_interface_implementers()
        # A rebuild reads the JS/TS resolution rules as a fresh index
        # does: a held updater's were read on an earlier run, and a
        # tsconfig or package.json may have changed since.
        self.factory.import_processor.reset_js_resolution_rules()

    def _reset_java_path_caches(
        self, scan: _FileScan, old_hashes: Mapping[str, str]
    ) -> None:
        java_paths = scan.current_file_keys
        if self._single_file is not None:
            java_paths = old_hashes.keys() | java_paths
            if scan.single_gone_key:
                java_paths.discard(scan.single_gone_key)
        self.factory.import_processor.reset_java_path_caches(java_paths)

    def _structural_waiters(
        self, eligible: Mapping[str, Path], present: set[str], moved: set[str]
    ) -> set[str]:
        """The unchanged files whose structural imports the `moved` files settle."""
        if self._single_file is None:
            if self._is_full_build:
                return set()
            return self.ast_grep_tier.import_waiters(eligible, moved, self.ingestor)
        # The walk found only the target, and what it imports and calls
        # is unchanged: read from the files the graph holds.
        if self.ast_grep_tier.handles(self._single_file.suffix):
            self.ast_grep_tier.seed_unchanged(
                {*(self._existing_module_paths() or ()), *present}, moved, self.ingestor
            )
        return set()

    def _read_js_ts_and_python_ahead(
        self, walked: list[tuple[Path, str]], sources: Mapping[str, bytes]
    ) -> tuple[list[tuple[Path, str]] | None, list[tuple[Path, str]] | None]:
        """Read the run's JS/TS files and its Python files on the engine before
        pass 2, and answer the walk each family was read by: None for one that
        a single file's run re-parses no file of, and for Python where pass 2
        parses it.
        `sources` holds the files the run re-parses, by their paths."""
        js_ts = self._engine_walk(
            walked, any(js_ts_engine.is_js_ts_path(Path(key)) for key in sources)
        )
        self._read_js_ts_ahead(js_ts, sources)
        python = (
            self._engine_walk(
                walked,
                any(self._reads_as_python(self.repo_path / key) for key in sources),
            )
            if self._python_read_by_engine
            else None
        )
        self._read_python_ahead(python, sources)
        return js_ts, python

    def _remember_note_places(self, hashes: FileHashCache) -> None:
        if self._is_full_build or self._parser_changed:
            self._note_places = self._read_note_places(hashes)

    def _process_files(self, force: bool = False) -> None:
        self._emit_progress(
            IndexingPhase.PARSING_FILES,
            files_processed=0,
            files_total=None,
            detail="scanning files",
        )
        self.factory.import_processor.reset_rust_path_caches()
        self.factory.import_processor.reset_julia_path_caches()
        self.factory.import_processor.reset_systemverilog()
        self.factory.import_processor.reset_lean_caches()
        self.factory.import_processor.reset_dart_path_caches()
        self.factory.import_processor.reset_python_layout()
        cache_path = self.state_dir / cs.HASH_CACHE_FILENAME
        dir_mtimes_path = self.state_dir / cs.DIR_MTIMES_FILENAME
        frame_baseline, old_hashes, reindex_all = self._read_frame_baseline(
            force, cache_path, dir_mtimes_path
        )
        is_full_build = frame_baseline.full_build
        self._is_full_build = is_full_build
        # Before the parse, which re-records every pair a full build holds.
        self._reset_full_build_caches(is_full_build=is_full_build)

        eligible_files = self._filter_eligible_to_known_dirs(
            self._collect_eligible_files()
        )
        frame_single = self._single_file_frame_target(eligible_files)

        flux_stems = self._prepare_flux_stems(eligible_files, old_hashes, is_full_build)
        preexisting_paths = self._preexisting_paths_for_run(
            force, old_hashes, is_full_build, reindex_all
        )
        chosen = engine_frame.require_changes(
            frame_baseline,
            self._frame_state_inputs(),
            frame_single,
            preexisting_paths,
        )
        scan = _FileScan()
        eligible_files = self._apply_file_changes(
            scan, chosen, eligible_files, old_hashes, preexisting_paths
        )
        self._reset_java_path_caches(scan, old_hashes)
        self._restore_unreadable_flux_claims(scan.unreadable_keys)
        # Before the expansions below, which then follow them as they follow
        # a marked file the hash pass found changed.
        self._queue_go_files_owed_a_check(scan, eligible_files)

        # Before deleting any changed file's subtree (which removes the inbound
        # CALLS/IMPORTS/INSTANTIATES edges incident on it), capture those edges
        # so they can be restored verbatim afterwards (issue #532, inbound
        # half). New files have no prior inbound edges, so only re-indexed
        # (changed, non-new) files matter.
        reindexed_keys = _reindexed_keys(scan.changed_entries)
        # A file depending on a re-indexed one can have its bindings moved by
        # the change (a new override shadowing an inherited method); restoring
        # its old edges verbatim would freeze the stale binding, so it joins
        # the re-parse set BEFORE capture: the capture query then excludes
        # edges among the expanded set and Pass 3 recomputes them, while its
        # own inbound edges are captured and restored like any re-indexed
        # file's (issue #1229 phase 4).
        present = {file_key for _fp, file_key, _new, _b in scan.changed_entries}
        eligible_by_key = {file_key: fp for fp, file_key in eligible_files}
        deleted_before_parse = list(chosen.deleted_first)
        siblings = self._flux_siblings(eligible_by_key, flux_stems, is_full_build)
        # The siblings join the dependents query: a flux-stem survivor's
        # module qn changes on this run, so a file that includes or calls it
        # must re-parse too, or its captured inbound edges are restored
        # against the old qn (a wrong IMPORTS edge, a dropped CALLS edge).
        # A file that DEFINES into a departing module joins for a different
        # reason than a caller does: its definitions live in the subtree
        # about to be deleted, and no edge points from it into that file for
        # the caller query to follow (issue #1660).
        foreign_definers = self._foreign_definer_keys(
            {*reindexed_keys, *deleted_before_parse}
        )
        # Before the dependents, which they join as targets: files whose
        # definitions share a name are named against each other, so a name
        # either side holds can move with this run's edits, and callers bound
        # to the old one must re-parse too. The rows are read here, before
        # any delete, and hold the unchanged files' names below as well.
        partners = NamePartners(
            self.project_name,
            tuple(eligible_by_key),
            self._read_definition_rows(),
            frozenset({*present, *deleted_before_parse, *siblings}),
        )
        named = self._name_partner_keys(partners, scan.changed_entries, eligible_by_key)
        added_entries, modified_entries = _added_and_modified_entries(
            scan.changed_entries, is_full_build
        )
        added_keys = [key for key, _b in added_entries]
        edited_count = len(scan.changed_entries)
        edited = {key for _p, key, _n, _b in scan.changed_entries}
        held = self._interface_stable_modules(
            _interface_sources(scan.changed_entries, {*deleted_before_parse, *siblings})
        )
        changed_excluded_js = (
            set() if is_full_build else self._changed_excluded_js_configs()
        )
        structural_waiters = self._structural_waiters(
            eligible_by_key, present, {*present, *deleted_before_parse}
        )
        waiters = {
            # First: it reads the JS/TS resolution rules again when a config
            # changed, before any lookup below resolves a specifier by them.
            *self._js_resolution_config_waiters(
                {*present, *deleted_before_parse, *changed_excluded_js}
            ),
            *self._python_layout_waiters({*added_keys, *deleted_before_parse}, edited),
            *structural_waiters,
            *self._unresolved_importer_keys(added_keys),
            *self._unresolved_reference_waiters(
                added_entries, modified_entries, deleted_before_parse
            ),
            *self._lua_annotation_waiters(
                {*present, *deleted_before_parse}, eligible_by_key
            ),
            *self._dart_package_waiters({*present, *deleted_before_parse}),
            *self._systemverilog_waiters(
                {*present, *deleted_before_parse}, eligible_by_key
            ),
            *self._lean_lakefile_waiters({*present, *deleted_before_parse}),
            *self._julia_nested_scope_waiters(deleted_before_parse),
            *self._go_variable_waiters(
                [*added_entries, *modified_entries], deleted_before_parse
            ),
            *self._fixture_waiters([*added_entries, *modified_entries], held),
            *self._module_instance_waiters(
                {*present, *deleted_before_parse}.difference(held)
            ),
            # Dispatch dependents join the waiters, not the affected
            # callers: a new override or conformer rebinds callers the
            # caller query cannot see, and a waiter re-parses even when
            # the changed file's interface fingerprint held (issue
            # #3338; the fingerprint skip is issue #2531).
            *self._dispatch_dependent_keys(
                added_entries, modified_entries, deleted_before_parse
            ),
        }
        # A foreign definer's definitions are rebuilt with the module it
        # defines into, so their callers are its dependents as a re-indexed
        # file's are.
        reindexed_keys = self._queue_affected_callers(
            sorted(
                {
                    *self._dependent_keys(
                        sorted(
                            {
                                *reindexed_keys,
                                *deleted_before_parse,
                                *siblings,
                                *foreign_definers,
                                *named,
                            }
                        ),
                        held,
                        waiters,
                    ),
                    *siblings,
                    *foreign_definers,
                    *named,
                    *waiters,
                }
            ),
            present,
            eligible_by_key,
            scan,
            reindexed_keys,
        )
        # The whole package of a Go file whose source changed; the files
        # joined above are unchanged, and bring in only the files their
        # members hang in, in the closure below (issue #3781).
        reindexed_keys = self._queue_affected_callers(
            self._go_siblings(
                {
                    *(key for _p, key, _n, _b in scan.changed_entries[:edited_count]),
                    *deleted_before_parse,
                },
                eligible_by_key,
            ),
            present,
            eligible_by_key,
            scan,
            reindexed_keys,
        )
        # A full build re-parses every walked file already, so the closure
        # could only queue files it skips; its scan read every file once more.
        if not is_full_build:
            reindexed_keys = self._queue_callable_flow_closure(
                edited_count,
                deleted_before_parse,
                present,
                eligible_by_key,
                scan,
                reindexed_keys,
                held,
            )
        self._require_flow_state_for_single_file(
            present, deleted_before_parse, dict(chosen.merge_base or ())
        )
        # Pass 2 order decides which same-stem file claims the bare module
        # qn; a clean build processes files in walk order, so the re-parse
        # set follows it too instead of the order the dependents were found.
        eligible_order = {key: i for i, (_fp, key) in enumerate(eligible_files)}
        scan.changed_entries.sort(key=lambda entry: eligible_order.get(entry[1], -1))
        # A caller that lives in a DELETED file must not be restored: its
        # module is gone, and if a surviving same-stem sibling has just taken
        # over its qn the restore would hang the dead file's edge on the
        # survivor (issue #1569).
        deleted_set = set(deleted_before_parse)
        # Before anything is captured or deleted, as the pre-parse is: a read
        # that fails leaves the graph as it was. A Go package it could not
        # read as the hash pass read it is left alone, as the hash pass
        # leaves a file it cannot read, so the inbound edges below are
        # captured around it.
        reparsed = {file_key for _fp, file_key, _new, _b in scan.changed_entries}
        go_walk = self._engine_walk(
            eligible_files, any(key.endswith(cs.EXT_GO) for key in reparsed)
        )
        # A single-file run hashes its target alone: what the graph holds of
        # the files read beside it is what an earlier run committed.
        judged = (
            scan.new_hashes
            if self._single_file is None
            else {**dict(chosen.merge_base or ()), **scan.new_hashes}
        )
        self._read_go_ahead(
            go_walk,
            reparsed,
            judged,
        )
        # Only the packages the graph holds a file of: a first build has
        # nothing of them to keep, and writes what the engine read, which the
        # next sync reads again where it is not what the run hashed. A full
        # scan is no first build when the hash cache alone is gone: the graph
        # still holds the packages, and the runtime observations on them
        # live nowhere else.
        self._go_left_alone = self._go_packages_read_apart(
            {key: data for _fp, key, _new, data in scan.changed_entries},
            (
                {key for _fp, key, new, _b in scan.changed_entries if not new}
                if is_full_build
                else None
            ),
        )
        reindexed_keys = self._leave_go_packages_read_apart_alone(scan, reindexed_keys)
        sources = {key: data for _fp, key, _new, data in scan.changed_entries}
        js_ts_walk, python_walk = self._read_js_ts_and_python_ahead(
            eligible_files, sources
        )
        # Discovery and change detection are done: nothing below changes what
        # `scan` holds. The plan is written here, before the inbound edges are
        # captured and any subtree deleted, so a write that fails leaves the
        # graph as it was, and a failing parse still leaves the plan.
        deleted_keys = self._reconciled_deleted_keys(chosen, scan)
        self._write_file_plan(
            eligible_files, scan, is_full_build, deleted_keys | deleted_set
        )
        captured_inbound = self._captured_inbound_edges(reindexed_keys, deleted_set)
        self._remember_note_places(scan.new_hashes)
        self._captured_trace_edges = [
            *self._capture_trace_edges((*reindexed_keys, *deleted_before_parse)),
            *self._resumed_trace_edges(),
        ]
        self._trace_gone_paths = frozenset(deleted_set)
        self._save_captured_trace_edges(self._captured_trace_edges, deleted_set)
        self._reparsed_file_keys = {
            file_key for _fp, file_key, _new, _b in scan.changed_entries
        }

        pre_parsed = self._pre_parse_changed_files(scan.changed_entries)
        # Build the File rows for every changed file in the Rust frame
        # (engine_frame.py) BEFORE deleting stale subtrees, so a failure here
        # leaves the existing subtrees and inbound edges intact.
        structure = self.factory.structure_processor
        structure.settle_file_rows(
            [filepath for filepath, _key, _new, _bytes in scan.changed_entries]
        )
        self._flush_frontend_emission()
        self._checkpoint_unchanged_reparse(
            cache_path, [key for key in reindexed_keys if key not in edited]
        )
        # Every old subtree goes BEFORE any file of this run is parsed, not
        # one by one as each file is reached: a same-stem sibling parsed
        # earlier claims the survivor's old module qn, the MERGE lands on the
        # old node and rewrites its path, and the per-file delete by path
        # then finds nothing, leaving the old definitions beside the new
        # ones (issue #1569). A dependent re-parsed while a deleted file's
        # module is still in the graph would also resolve into it instead of
        # taking the fallback a clean index takes (issue #1584). This is the
        # only graph delete on the re-parse path: every non-new entry is in
        # reindexed_keys, so the per-file loop below only clears local
        # state. It runs only once every changed file has pre-parsed: a
        # parse failure then leaves the old subtrees in place instead of an
        # emptied graph.
        self._delete_stale_subtrees((*reindexed_keys, *deleted_before_parse))
        self._drop_deleted_file_state(deleted_before_parse)
        # A single-file run walked only its target, so it cannot supply the
        # other manifests; the helper walks for them.
        self._resync_dependencies(
            (*self._reparsed_file_keys, *deleted_before_parse),
            self._reparsed_file_keys,
            eligible_files if self._single_file is None else None,
        )
        # LIBCLANG ran before this method and emitted the covered files'
        # subtrees; the delete above matches by path, so it took any it had
        # just written for a stem-flux survivor, and the loop below skips
        # covered files, so nothing re-emits them (issue #2231). Run it again
        # now that the stale subtrees are gone, as reingest does before its
        # re-parse. HYBRID runs after Pass 2 and never meets this delete.
        #
        # An ADDED covered file goes first too. Its only subtree is what that
        # first pass wrote, and the pass MERGEd onto the Module a survivor
        # held under the same qn last run, rewriting its path to the added
        # file's: the survivor's old definitions then hang off a Module the
        # delete above, matching the survivor's path, cannot find.
        first_failure = self._rerun_flux_frontends(
            scan.changed_entries,
            (*reindexed_keys, *deleted_before_parse, *added_keys),
        )

        # Whether the module map starts empty: one that reloaded Module rows
        # from the graph, or kept an earlier run's, also holds names no file
        # of this run claimed, so it is compared with the frame's module-name
        # plan only through the plan pass 2 names by, if the run has one
        # (docs/reports/PHASE2_FRAME.md, section 10).
        modules_fresh = not self.factory.definition_processor.module_qn_to_file_path
        # What the files the run leaves alone keep: a fresh index registers
        # in walk order and receiver methods after every file, so a
        # re-parsed definition meets each of them as held. A file whose name
        # moves with the run re-parses with it (name_partners.py), and then
        # holds nothing here.
        self.function_registry.hold_unparsed(partners.held(self._reparsed_file_keys))
        plan = self._plan_module_names(
            eligible_files, scan.changed_entries, modules_fresh=modules_fresh
        )
        self._run_symbol_frontends(
            (path for path, *_ in scan.changed_entries),
            # A single-file run lists its target alone, and a compiler reads
            # the files beside it too: what they declare is not external.
            lambda: (
                eligible_files if self._single_file is None else self._walked_files()
            ),
        )
        # Before the first file: a run stopped inside the loop writes the rows
        # of the Go and JS/TS files it registered on its way out, from these.
        self._go_engine_files = go_walk
        self._js_ts_engine_walk = js_ts_walk
        self._python_engine_walk = python_walk
        changed_count = 0
        processed_since_flush = 0
        with (
            self._modules_named_by(plan),
            Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]Indexing files..."),
                TextColumn("[progress.description]{task.description}"),
                transient=True,
                disable=not sys.stderr.isatty(),
            ) as progress,
        ):
            settled_files = _settled_count(eligible_files, scan)
            total_files = settled_files + len(scan.changed_entries)
            task = progress.add_task("", total=total_files, completed=settled_files)
            self._emit_progress(
                IndexingPhase.PARSING_FILES,
                files_processed=settled_files,
                files_total=total_files,
            )

            pre_cleared = self._clear_entangled_state(scan.changed_entries, partners)
            for filepath, _file_key, is_new, file_bytes in scan.changed_entries:
                self._clear_uncached_reparse_state(filepath, is_new, pre_cleared)

                changed_count += 1
                # Every stale subtree went in the loop above, so a failure
                # here must not abort this loop: every module after it would
                # stay deleted and never be rebuilt. The remaining files are
                # processed, the deletion reconciliation and inbound-edge
                # restore below still run, and the first error is re-raised
                # before the cache commit so the next run retries the lot.
                try:
                    self._process_single_file(
                        filepath,
                        file_bytes=file_bytes,
                        # Popped, not read: a consumed tree is the AST
                        # cache's to keep or evict from here on.
                        pre_parsed=pre_parsed.pop(filepath, None),
                    )
                except Exception as exc:
                    first_failure = self._record_incremental_failure(
                        filepath, exc, first_failure
                    )

                processed_since_flush = self._flush_if_due(processed_since_flush + 1)

                progress.update(
                    task,
                    advance=1,
                    description=f"{changed_count} processed",
                )
                self._emit_progress(
                    IndexingPhase.PARSING_FILES,
                    files_processed=settled_files + changed_count,
                    files_total=total_files,
                )
        # A file whose tier raised never wrote its row; no later call may.
        structure.file_rows.clear()
        self._js_ts_walk_hashes = judged
        # A run a file failed in is re-raised below, its map never used.
        self._compare_module_plan(
            eligible_files,
            scan.changed_entries,
            plan,
            modules_fresh=modules_fresh,
            completed=first_failure is None,
        )

        self.ast_grep_tier.finish_imports()
        self._delete_reconciled_files(deleted_keys, deleted_set)

        # Restored by `run()` after the deferred stages, not here: a Go
        # receiver method joins the registry only there, so every edge into
        # one was dropped as a target the re-index had not recreated, and
        # the unchanged caller is never re-parsed to rebuild it (#3270).
        self._pending_inbound_edges = captured_inbound

        self._log_process_counts(scan, changed_count)
        self._finish_manifests()
        if first_failure is not None:
            raise first_failure

        self._js_ts_judged = dict(judged)
        self._stash_js_excluded_config_hashes(
            is_full_build, {*present, *deleted_before_parse, *changed_excluded_js}
        )
        self._note_python_layout(present)
        # Deferred to the post-flush commit point in `run` (issue #1615).
        self._stash_pending_caches(
            cache_path,
            dir_mtimes_path,
            scan,
            dict(chosen.merge_base or ()),
            chosen.cache_mtime,
        )
        self._stash_parser_fingerprint(scan, is_full_build)

    def _stash_js_excluded_config_hashes(
        self, is_full_build: bool, touched_keys: Collection[str]
    ) -> None:
        if self._single_file is not None:
            return
        observed = self.factory.import_processor.js_observed_config_digests()
        if not self._should_refresh_js_excluded_config_hashes(
            touched_keys, is_full_build=is_full_build
        ):
            self._merge_js_ts_walk_excluded_hashes(
                _load_hash_cache(self._js_excluded_config_state_path())
            )
            self._merge_js_ts_walk_excluded_hashes(observed)
            return
        current = self._js_excluded_config_hashes()
        self._pending_js_config_hashes = current
        self._merge_js_ts_walk_excluded_hashes(current)
        self._merge_js_ts_walk_excluded_hashes(observed)

    def _clear_uncached_reparse_state(
        self, filepath: Path, is_new: bool, pre_cleared: set[Path]
    ) -> None:
        if filepath not in pre_cleared:
            self._clear_state_before_reparse(filepath, is_new)

    @staticmethod
    def _record_incremental_failure(
        filepath: Path, exc: Exception, first_failure: Exception | None
    ) -> Exception:
        logger.error(ls.INCREMENTAL_FILE_FAILED, path=filepath, error=exc)
        return exc if first_failure is None else first_failure

    def _read_frame_baseline(
        self, force: bool, cache_path: Path, dir_mtimes_path: Path
    ) -> tuple[engine_frame.ChangeBaseline, FileHashCache, bool]:
        """Read the run's change-detection baseline from the Rust frame before
        writing placeholder caches (#3766)."""
        cache_is_dead = self._cache_discarded_in_memory
        self._exclusions_match_last_run()
        project_mismatch = self._cache_project_match is False
        if force or cache_is_dead or project_mismatch:
            old_hashes: FileHashCache = {}
        else:
            old_hashes, error = engine_frame.frame_read_hash_cache(cache_path)
            if error is not None:
                logger.warning(ls.HASH_CACHE_LOAD_FAILED, path=cache_path, error=error)
            elif old_hashes:
                logger.info(
                    ls.HASH_CACHE_LOADED, count=len(old_hashes), path=cache_path
                )
        for stale_key in self._delombok_stale_keys:
            old_hashes.pop(stale_key, None)
        reindex_all = self._parser_changed and bool(old_hashes)
        if reindex_all:
            self._hashes_of_last_parse = dict(old_hashes)
            old_hashes.clear()
        elif force and not cache_is_dead and not project_mismatch:
            self._hashes_of_last_parse, _error = engine_frame.frame_read_hash_cache(
                cache_path
            )
        self._had_prior_hash_cache = cache_path.is_file()
        if force:
            logger.info("Force mode enabled, bypassing hash cache")
        frame_baseline = engine_frame.require_change_baseline(
            cache_path,
            force=force,
            single=self._single_file is not None,
            cache_dead=cache_is_dead,
            project_mismatch=project_mismatch,
            parser_changed=self._parser_changed,
            stale_keys=self._delombok_stale_keys,
        )
        if self._single_file is None:
            _touch_empty_json(cache_path)
            _touch_empty_json(dir_mtimes_path)
        return frame_baseline, old_hashes, reindex_all

    def _prepare_flux_stems(
        self,
        eligible_files: list[tuple[Path, str]],
        old_hashes: FileHashCache,
        is_full_build: bool,
    ) -> set[str]:
        """The stems in flux this run, with their claims forgotten and the
        rest of the module qns seeded from the graph."""
        # Stems with a same-stem sibling added or deleted this run: their
        # survivors are not seeded and re-parse below, so the bare qn goes to
        # whichever file the clean rule (first in walk order) gives it,
        # rather than to whichever file was indexed first (issue #1569).
        eligible_keys = {key for _fp, key in eligible_files}
        flux_stems = (
            set()
            if is_full_build
            else {
                stem
                for key in (eligible_keys - old_hashes.keys())
                | (old_hashes.keys() - eligible_keys)
                for stem in _flux_stems_of(key)
            }
        )
        # Per run: a full build forgets nothing, and a reused updater must not
        # restore a claim an earlier run recorded.
        self._forgotten_flux_claims = {}
        self._pending_flux_sweep = {}
        if not is_full_build:
            self._forget_flux_stem_qns(flux_stems)
            self._seed_module_qns_from_graph(eligible_keys, flux_stems)
        return flux_stems

    def _preexisting_paths_for_run(
        self,
        force: bool,
        old_hashes: FileHashCache,
        is_full_build: bool,
        reindex_all: bool,
    ) -> frozenset[str] | None:
        """The graph's module paths, on the runs whose cache cannot name them."""
        cacheless_single_file = (force or not old_hashes) and (
            self._single_file is not None
        )
        preexisting_paths = (
            self._existing_module_paths()
            if is_full_build
            or reindex_all
            or cacheless_single_file
            or not self._exclusions_match_last_run()
            else frozenset()
        )
        # None is "the sink claims readability and the query failed", not
        # "nothing there": remember the failure so the stamp is held back.
        if preexisting_paths is None:
            self._graph_state_unknown = True
        return preexisting_paths

    def _single_target_vanished(self, filepath: Path) -> bool:
        # Gone as `_vanished` judges any path: a dangling link, or a path
        # through what is now a regular file, is gone for good, while a
        # folder the target is out of reach in keeps it (#3943 review).
        return (
            self._single_file is not None
            and filepath == self._single_file
            and _vanished(filepath)
        )

    def _record_unreadable_change(self, scan: _FileScan, path: Path, key: str) -> None:
        scan.current_file_keys.discard(key)
        scan.new_hashes.pop(key, None)
        if self._single_target_vanished(path):
            scan.single_gone_key = key
            return
        scan.unreadable_count += 1
        scan.unreadable_keys.add(key)
        if not _vanished(path):
            scan.new_hashes[key] = cs.HASH_CACHE_UNREADABLE

    def _out_of_snapshot_keys(
        self,
        chosen: engine_frame.FileChanges,
        paths: Mapping[str, Path],
        known_dirs: set[str],
    ) -> tuple[set[str], bool]:
        if self._single_file is not None:
            return set(), False
        deferred = {
            key
            for key in (*chosen.current, *chosen.unreadable)
            if key not in paths
            or (known_dirs and PurePosixPath(key).parent.as_posix() not in known_dirs)
        }
        mtimes_drifted = bool(deferred) or (
            bool(known_dirs)
            and chosen.mtimes is not None
            and any(directory not in known_dirs for directory, _ in chosen.mtimes)
        )
        return deferred, mtimes_drifted

    @staticmethod
    def _drop_deferred_changes(
        scan: _FileScan,
        deferred: set[str],
        old_hashes: FileHashCache,
        preexisting_paths: frozenset[str] | None,
    ) -> None:
        for key in deferred:
            if (
                key in old_hashes
                or preexisting_paths is None
                or key in preexisting_paths
            ):
                scan.new_hashes[key] = cs.HASH_CACHE_UNREADABLE
            else:
                scan.new_hashes.pop(key, None)

    def _reconcile_eligible_snapshot(
        self,
        eligible_files: list[tuple[Path, str]],
        scan: _FileScan,
    ) -> tuple[list[tuple[Path, str]], bool]:
        """Keep `eligible_files` aligned with the change walk's snapshot.

        A file present during discovery but absent during `require_changes`
        appears in `chosen.deleted` and `chosen.deleted_first` without a hash;
        leaving it in `eligible_files` lets downstream caller queuing re-parse
        it in the same run whose reconciliation deletes its File row and omits
        its hash (CodeRabbit, PR #3866). Dropping it and withholding folder
        mtimes keeps this run's deletes and cache consistent and lets the next
        sync index it cleanly if it reappeared."""
        if scan.single_gone_key is not None:
            return [], False
        if self._single_file is not None:
            return eligible_files, False
        seen = scan.current_file_keys | scan.unreadable_keys
        reconciled = [(fp, key) for fp, key in eligible_files if key in seen]
        return reconciled, len(reconciled) < len(eligible_files)

    def _apply_file_changes(
        self,
        scan: _FileScan,
        chosen: engine_frame.FileChanges,
        eligible_files: list[tuple[Path, str]],
        old_hashes: FileHashCache,
        preexisting_paths: frozenset[str] | None = None,
    ) -> list[tuple[Path, str]]:
        """Populate `scan`, folder times and watermark from the Rust frame's
        change detection (#3766), returning the snapshot-reconciled eligible
        files."""
        paths = {key: path for path, key in eligible_files}
        known_dirs = {
            rel.as_posix()
            for rel in self.factory.structure_processor.structural_elements
        }
        deferred, mtimes_drifted = self._out_of_snapshot_keys(chosen, paths, known_dirs)
        scan.new_hashes = dict(chosen.hashes)
        scan.unreadable_keys = set(chosen.unreadable) - deferred
        scan.current_file_keys = set(chosen.current) - deferred
        self._drop_deferred_changes(scan, deferred, old_hashes, preexisting_paths)
        scan.unreadable_count = len(scan.unreadable_keys)
        scan.single_gone_key = chosen.gone
        in_snapshot_changed = [
            (key, is_new) for key, is_new in chosen.changed if key not in deferred
        ]
        scan.skipped_count = len(scan.current_file_keys) - len(in_snapshot_changed)
        changed = []
        for key, is_new in in_snapshot_changed:
            path = paths.get(key, self.repo_path / key)
            data = self._delombok_overlay.get(key)
            if data is None:
                hashed = _hash_file_with_bytes(path, root=self.repo_path)
                if hashed is None:
                    self._record_unreadable_change(scan, path, key)
                    continue
                scan.new_hashes[key], data = hashed
            if is_new:
                logger.debug("New file detected: {path}", path=key)
            else:
                logger.debug("File changed (hash mismatch): {path}", path=key)
            changed.append((path, key, is_new, data))
        scan.changed_entries = changed
        reconciled_eligible, reverse_drifted = self._reconcile_eligible_snapshot(
            eligible_files, scan
        )
        if mtimes_drifted or reverse_drifted:
            self._collected_dir_mtimes = {}
        elif chosen.mtimes is not None:
            self._collected_dir_mtimes = dict(chosen.mtimes)
        self._pending_cache_observed_at = chosen.stamp
        return reconciled_eligible

    def _plan_module_names(
        self,
        eligible_files: list[tuple[Path, str]],
        parsed: Sequence[tuple[Path, str, bool, bytes]],
        *,
        modules_fresh: bool,
    ) -> engine_frame.ModulePlan | None:
        """The frame's module-name plan pass 2 names this run's modules by,
        or None for Python's naming alone (docs/reports/PHASE3_GO.md,
        section 4).

        A whole run names every module, of every language, by the plan: Go's
        are named by Rust's merge, and a claim crosses languages (a same-stem
        file of another family makes both keep their extensions, #2586), so
        one plan for every file leaves no two answers to agree.

        A run whose map starts empty plans the files it parses, as a fresh
        index does. One whose map holds names already, a sync that seeded
        it from the graph or a reused updater's run, plans every walked file
        that claims a module, one it cannot read included, as that file
        keeps its subtree and its name (#2232), so each file it parses gets
        a fresh index's name; Python's naming beside it names that file
        against the names the files it leaves alone hold, and a difference
        between the two is an incremental run naming a file otherwise than a
        fresh index would, which `_compare_module_plan` reports. A
        single-file run walks its target alone and keeps Python's naming, as
        `reingest` does.

        The plan is made before any file is parsed, so each notebook the
        run parses is read here to tell whether it claims a module
        (`_notebook_claims_module`); one it leaves alone claims one when the
        map holds one for it, which the graph does only for a notebook its
        last parse read as Python.
        """
        if not parsed or self._single_file is not None:
            return None
        read = {key: data for _path, key, _new, data in parsed}
        files = [(path, key) for path, key, _new, _data in parsed]
        kept: set[str] = set()
        if not modules_fresh:
            walked = {key for _path, key in eligible_files}
            files = [
                *((path, key) for path, key in files if key not in walked),
                *eligible_files,
            ]
            kept = {
                cached_relative_path(path, self.repo_path).as_posix()
                for path in self.factory.definition_processor.module_qn_to_file_path.values()
                if is_notebook_path(path)
            }

        def claims_notebook(path: Path, key: str) -> bool:
            if key in read:
                return self._notebook_claims_module(path, read[key])
            return key in kept

        return engine_frame.module_plan_for_run(
            self.repo_path,
            self.project_name,
            self._module_claims(eligible_files, files, claims_notebook),
            self.exclude_paths,
            self.unignore_paths,
            None if modules_fresh else read.keys(),
        )

    def _notebook_claims_module(self, filepath: Path, data: bytes) -> bool:
        """Whether pass 2 will parse the notebook at `filepath`, read as
        `data`, as Python, and so name a module for it: what the notebook
        reader makes of it, which `_process_notebook` takes from here rather
        than reading the notebook again."""
        if cs.SupportedLanguage.PYTHON not in self.parsers:
            return False
        notebook = read_notebook(data)
        self._notebooks_read[filepath] = (data, notebook)
        return not isinstance(notebook, NotebookSkipped)

    @contextmanager
    def _modules_named_by(
        self, plan: engine_frame.ModulePlan | None
    ) -> Generator[None]:
        """Pass 2 inside the block names its modules by `plan`, or by
        Python's naming alone when it is None, and every later parse by
        Python's naming again, however the block ends."""
        definitions = self.factory.definition_processor
        definitions.module_plan = plan
        try:
            yield
        finally:
            definitions.module_plan = None
            self._notebooks_read.clear()

    def _module_claims(
        self,
        eligible_files: list[tuple[Path, str]],
        files: Sequence[tuple[Path, str]],
        claims_notebook: Callable[[Path, str], bool],
    ) -> list[engine_frame.ModuleClaim]:
        """The files of `files` that claim a module name, as the frame's
        summaries carry them: each one `_route` sends to a tree-sitter
        grammar, and each notebook the notebook reader takes as Python
        (`claims_notebook`, given its path and its path from the root),
        which only reading it tells, each at its place in the order the run
        parses them: the walk's, after any file outside it, as a single-file
        run parses the files it queued beside its target first."""
        planned = {key: index for index, (_path, key) in enumerate(eligible_files)}
        outside = [key for _path, key in files if key not in planned]
        order = {key: index for index, key in enumerate(outside)}
        order.update((key, len(outside) + index) for key, index in planned.items())
        claims: list[engine_frame.ModuleClaim] = []
        for filepath, key in files:
            index = order[key]
            match self._route(filepath):
                case FileRoute(tier=cs.FileTier.TREE_SITTER, language=language) if (
                    language is not None
                ):
                    claims.append(engine_frame.ModuleClaim(index, key, language))
                case FileRoute(tier=cs.FileTier.NOTEBOOK) if claims_notebook(
                    filepath, key
                ):
                    claims.append(
                        engine_frame.ModuleClaim(
                            index, key, cs.SupportedLanguage.PYTHON
                        )
                    )
        return claims

    def _compare_module_plan(
        self,
        eligible_files: list[tuple[Path, str]],
        parsed: Sequence[tuple[Path, str, bool, bytes]],
        plan: engine_frame.ModulePlan | None,
        *,
        modules_fresh: bool,
        completed: bool,
    ) -> None:
        """Compare the frame's module-name plan with the names pass 2 just
        gave `parsed` (engine_frame.py), when they are compared.

        A run that named its modules by the plan (`plan`) compares the
        plan's names for the files it parsed with the names Python's naming
        gave them beside it, a sync's too. A run with no plan compares only
        when its map started empty (`modules_fresh`): the plan for the files
        whose names fill the map (`_module_claims`, with the notebooks pass
        2 took as Python) with the map, which is Python's; a map that held
        names already holds some no file of the run claimed. A run in which
        a file failed (`completed`) is not compared, nor one whose engine
        could not read a file ahead of pass 2, which names no module for it.
        """
        if not completed or self._js_ts_unread or self._python_unread:
            return
        if plan is not None:
            claims, python = plan.claims, plan.python
        elif modules_fresh and engine_frame.modules_compared():
            notebooks = {
                path for path, _language in self._parsed_files if is_notebook_path(path)
            }
            claims = self._module_claims(
                eligible_files,
                [(path, key) for path, key, _new, _data in parsed],
                lambda path, _key: path in notebooks,
            )
            python = self.factory.definition_processor.module_qn_to_file_path
        else:
            return
        engine_frame.modules_for_run(
            self.repo_path,
            self.project_name,
            claims,
            self.exclude_paths,
            self.unignore_paths,
            python,
            plan,
        )

    def _flux_siblings(
        self,
        eligible_by_key: dict[str, Path],
        flux_stems: set[str],
        is_full_build: bool,
    ) -> set[str]:
        """Walked files beside a package flip or on a stem in flux."""
        # A directory whose package-ness flipped since the last run (an
        # __init__.py or Cargo.toml added or deleted) changes the container
        # every module directly under it hangs off; that edge is emitted only
        # when the module is parsed, so the siblings re-parse too. The stale
        # Package or Folder node itself is pruned at the end of the run
        # (issue #1570).
        flipped_dirs = self._package_flip_dirs() if not is_full_build else set()
        siblings = {
            key
            for key in eligible_by_key
            if (flipped_dirs and Path(key).parent.as_posix() in flipped_dirs)
            or (flux_stems and _on_flux_stem(key, flux_stems))
        }
        return siblings

    def _read_caller_bytes(
        self,
        caller_key: str,
        caller_path: Path,
        scan: _FileScan,
        prefetched: Mapping[str, bytes] | None,
    ) -> bytes | None:
        if prefetched is not None and caller_key in prefetched:
            return prefetched[caller_key]
        try:
            return read_checkout_bytes(
                self.repo_path, caller_path, allow_in_root_symlinks=True
            )
        except OSError:
            # An unchanged flux-stem survivor is first read here, after
            # the hash pass restored the unreadable ones' claims. Left
            # unparsed its subtree stays, so it keeps its claim as they do
            # and is marked for retry (CodeRabbit, PR #2248).
            #
            # The retry mark is owed whether or not a claim was forgotten:
            # an unopenable survivor keeps its seeded claim, and without
            # the mark its unchanged hash lets the next run skip it for
            # good (CodeRabbit, PR #2248).
            if caller_key in self._forgotten_flux_claims:
                self._restore_unreadable_flux_claims({caller_key})
            _mark_unread_in_scan(scan, caller_key, caller_path)
            return None

    def _queue_affected_callers(
        self,
        caller_keys: list[str],
        present: set[str],
        eligible_by_key: dict[str, Path],
        scan: _FileScan,
        reindexed_keys: list[str],
        prefetched: Mapping[str, bytes] | None = None,
    ) -> list[str]:
        """Queue each readable dependent for the re-parse; the re-indexed keys
        with the joined dependents counted in."""
        affected = 0
        for caller_key in caller_keys:
            if caller_key in present or caller_key in scan.unreadable_keys:
                continue
            caller_path = eligible_by_key.get(caller_key)
            if caller_path is None or not caller_path.is_file():
                continue
            caller_bytes = self._read_caller_bytes(
                caller_key, caller_path, scan, prefetched
            )
            if caller_bytes is None:
                continue
            caller_bytes = self._delombok_overlay.get(caller_key, caller_bytes)
            scan.changed_entries.append((caller_path, caller_key, False, caller_bytes))
            scan.dependent_keys.add(caller_key)
            present.add(caller_key)
            affected += 1
        if affected:
            logger.info(
                "Re-parsing {count} dependent caller file(s) of re-indexed targets",
                count=affected,
            )
            reindexed_keys = _reindexed_keys(scan.changed_entries)
        return reindexed_keys

    @_holds_flow_reads
    def _queue_callable_flow_closure(
        self,
        edited_count: int,
        deleted_keys: list[str],
        present: set[str],
        eligible_by_key: dict[str, Path],
        scan: _FileScan,
        reindexed_keys: list[str],
        held: Collection[str] | None = None,
    ) -> list[str]:
        """Queue the callable-flow passers, then the files Go methods of the
        re-parsed files hang in and the member files of everything re-parsed,
        until none brings in more. `held` names the edited files whose
        interface fingerprint held, so whose calls hand on what they did.

        A file the last two bring in can hold a receiver itself: registry.cpp
        joins for the out-of-line members of registry.h, a dependent, and
        re-parsing it deletes `run_callback -> on_start` unless the passer,
        plugins.cpp, re-parses too. So the callable flow is walked again over
        every file they add.
        """
        # Each round scans every re-parsed file again; pin each candidate's raw
        # bytes once so candidate analysis and queuing parse the same snapshot
        # (CodeRabbit, PR #3812).
        flow_functions: dict[str, tuple[bytes, FileFlowFunctions | None]] = {}
        planned_bytes: dict[str, bytes] = {}
        edited = {key for _p, key, _n, _b in scan.changed_entries[:edited_count]}

        def read(key: str) -> tuple[Path, bytes] | None:
            path = eligible_by_key.get(key)
            if path is None or not path.is_file():
                return None
            try:
                raw = _read_planned_bytes(planned_bytes, key, path, root=self.repo_path)
            except OSError:
                if not self._changes_only_js_config({*edited, *deleted_keys}):
                    raise
                _mark_unread_in_scan(scan, key, path)
                return None
            if raw is None:
                return None
            return path, self._delombok_overlay.get(key, raw)

        edited_bytes = {
            key: data for _p, key, _n, data in scan.changed_entries[:edited_count]
        }
        held_keys = held or ()
        moves = _FlowMoves(
            edited,
            self._flow_changed_keys(
                {
                    key: path
                    for path, key, _n, _b in scan.changed_entries[:edited_count]
                },
                held_keys,
                {
                    key
                    for _p, key, new, _b in scan.changed_entries[:edited_count]
                    if new
                },
                read_bytes=lambda key, _path: edited_bytes.get(key),
                known=flow_functions,
            ),
            deleted_keys,
            read,
            held_keys,
            tuple(k for k in eligible_by_key if k.endswith(".py"))
            if self._single_file is None
            else None,
        )
        while True:
            reindexed_keys = self._queue_callable_flow_passers(
                edited_count,
                present,
                eligible_by_key,
                scan,
                reindexed_keys,
                flow_functions,
                moves,
                planned_bytes,
            )
            flowed = len(present)
            # A Go file re-parsed unchanged brings in the files whose types
            # its methods hang off, whose re-parse alone deletes those
            # methods' old nodes; their own other members join below, as
            # every type's do (issues #2483, #3781).
            owners = self._go_member_owners(present, eligible_by_key)
            owners.extend(self._cpp_member_owner_keys({*present, *deleted_keys}))
            # Rust can implement a type in another file. Changing or
            # deleting the impl must retire its methods from that type.
            owners.extend(
                self._member_owner_keys({*present, *deleted_keys}, (cs.EXT_RS,))
            )
            reindexed_keys = self._queue_affected_callers(
                owners,
                present,
                self._member_files(owners, eligible_by_key),
                scan,
                reindexed_keys,
                prefetched=planned_bytes,
            )
            # After the callable flow, so a passer it brought in keeps the
            # members other files attach to its types as well (issue #3271).
            reindexed_keys = self._queue_foreign_members(
                reindexed_keys,
                deleted_keys,
                present,
                eligible_by_key,
                scan,
                prefetched=planned_bytes,
            )
            if len(present) == flowed:
                return reindexed_keys

    def _queue_callable_flow_passers(
        self,
        edited_count: int,
        present: set[str],
        eligible_by_key: dict[str, Path],
        scan: _FileScan,
        reindexed_keys: list[str],
        flow_functions: dict[str, tuple[bytes, FileFlowFunctions | None]] | None = None,
        moves: _FlowMoves | None = None,
        planned_bytes: Mapping[str, bytes] | None = None,
    ) -> list[str]:
        """Queue the files that pass callables into a re-parsed function, and
        those the re-parsed call sites need (`moves`)."""
        queued = len(scan.changed_entries)

        def queue_callers(caller_keys: list[str]) -> list[tuple[Path, str, bytes]]:
            start = len(scan.changed_entries)
            self._queue_affected_callers(
                caller_keys,
                present,
                eligible_by_key,
                scan,
                reindexed_keys,
                prefetched=planned_bytes,
            )
            return [
                (path, key, data)
                for path, key, _new, data in scan.changed_entries[start:]
            ]

        self._expand_callable_flow(
            [(path, key, data) for path, key, _new, data in scan.changed_entries],
            {key for _path, key, _new, _data in scan.changed_entries[:edited_count]},
            queue_callers,
            flow_functions,
            moves,
        )
        if len(scan.changed_entries) == queued:
            return reindexed_keys
        return _reindexed_keys(scan.changed_entries)

    @_holds_flow_reads
    def _expand_callable_flow(
        self,
        reparsed: list[tuple[Path, str, bytes]],
        edited: Collection[str],
        queue_callers: Callable[[list[str]], list[tuple[Path, str, bytes]]],
        flow_functions: dict[str, tuple[bytes, FileFlowFunctions | None]] | None = None,
        moves: _FlowMoves | None = None,
    ) -> None:
        """Bring the callers of the re-parsed callable-flow functions into the
        re-parse, and the receivers and factories its call sites need, until
        no re-parsed file holds one they were not asked for.

        `run_callback(fn): return fn()` gets an edge to each callable its
        callers pass in (`run_callback(_on_start)`), derived from bindings
        recorded while walking the CALLERS' files. A dependent re-parsed only
        because an import changed loses that outgoing edge, and its callers,
        a level past the dependents, were never walked to re-emit it
        (issue #2911). So a re-parsed file defining such a function brings in
        its callers, and a caller that forwards its own parameter into one
        (`wrap(cb): return run_callback(cb)`) or returns one (`factory():
        return make()`, make returning a closure that invokes its parameter)
        brings in its callers in turn (issue #3781). An `edited` file holds
        only through what it forwards or returns: when its invokers hold
        edges, its callers already re-parse as its dependents.
        A file is checked only when it is re-parsed, so a dependent whose
        functions take no part in callable flow widens nothing.

        The other way round (issue #3781), a closure call (`make()(cb)`)
        starts in the caller's file but is followed through the factory's
        walk, so each re-parsed file brings in the factories its closure
        calls go through; and a call site of `moves` that gains, changes or
        loses a callback moves an edge starting in the receiver's file, which
        holds no edge into the call site, so the receivers its calls hand a
        name to, now or before, join too (`FlowCallees`).
        """
        flows, reparsed = self._expand_flow_peers(reparsed, moves, queue_callers)
        seen = {key for _path, key, _data in reparsed}
        parsed = set(seen)
        pointers_joined = False
        known = {} if flow_functions is None else flow_functions
        self._scan_flow_files(reparsed, known)
        files = {
            key: flow
            for path, key, data in reparsed
            if (flow := self._scan_flow_file(path, key, data, known)) is not None
        }
        # The names each file's callers were asked for. A file asked once can
        # gain a forwarder later, when the file it forwards into joins
        # (`wrap(cb): return bridge.run_b(cb)`, once bridge.py does), and
        # only the callers of that name bind the edges the re-parse drops, so
        # they are asked for it then. The names only grow, so the loop ends
        # (reviews of PR #3812).
        queried: dict[str, frozenset[str]] = {}
        callees = FlowCallees()
        candidates: dict[str, FileFlowFunctions | None] = {}
        asked_field: set[str] = set()
        prior_flow_state = (
            _load_flow_state(_flow_state_file(self.state_dir, self.project_name))
            if moves is not None
            else None
        )
        if moves is not None:
            seen.update(moves.gone)
            callees.lost(self._flow_callee_names([*moves.changed, *moves.gone]))
        # The re-parsed files' flow names, and those of every file read,
        # each settled on from the round before.
        settled, read = FlowSettler(), FlowSettler()
        while True:
            flow_names = settled.settle(files.values())
            joined = _gained_flow_holders(files, edited, flow_names, queried)
            reached = self._flow_callee_keys(
                callees, files, candidates, known, moves, read
            )
            field_extra = [
                key
                for key in self._flow_field_keys(
                    prior_flow_state, files, candidates, moves
                )
                if key not in asked_field
            ]
            asked_field.update(field_extra)
            pointed = (
                []
                if self._single_file is not None or pointers_joined
                else self._pointer_partner_keys(parsed)
            )
            pointers_joined |= bool(pointed)
            if not joined and not reached and not field_extra and not pointed:
                return
            callers = self._flow_caller_keys(joined) if joined else []
            queued = queue_callers(sorted({*callers, *reached, *field_extra, *pointed}))
            queued = self._require_added_flow_peers(flows, queued, seen, queue_callers)
            parsed.update(key for _path, key, _data in queued)
            self._scan_queued_flow(queued, files, known)

    def _require_flow_peers(
        self,
        peers: set[str],
        queue_callers: Callable[[list[str]], list[tuple[Path, str, bytes]]],
    ) -> list[tuple[Path, str, bytes]]:
        queued = queue_callers(sorted(peers))
        queued_keys = {key for _path, key, _data in queued}
        if missing := sorted(peers - queued_keys):
            raise OSError(f"cannot read required flow peer(s): {', '.join(missing)}")
        return queued

    def _require_added_flow_peers(
        self,
        flows: FlowReads | None,
        added: list[tuple[Path, str, bytes]],
        seen: set[str],
        queue_callers: Callable[[list[str]], list[tuple[Path, str, bytes]]],
    ) -> list[tuple[Path, str, bytes]]:
        if flows is None or not added:
            return added
        added_keys = {key for _path, key, _data in added}
        seen.update(added_keys)
        peers = flows.flow_peers(added_keys) - seen
        if not peers:
            return added
        peer_entries = self._require_flow_peers(peers, queue_callers)
        seen.update(key for _path, key, _data in peer_entries)
        return [*added, *peer_entries]

    def _expand_flow_peers(
        self,
        reparsed: list[tuple[Path, str, bytes]],
        moves: _FlowMoves | None,
        queue_callers: Callable[[list[str]], list[tuple[Path, str, bytes]]],
    ) -> tuple[FlowReads | None, list[tuple[Path, str, bytes]]]:
        # Return flows point from callee to caller, so restoring incoming
        # calls alone cannot rebuild them. Walk both ends before any delete
        # and let the flow pass decide whether each edge still holds (#3828).
        if (
            self._single_file is not None
            or not self.capture.rel_enabled(cs.RelationshipType.FLOWS_TO)
            or not isinstance(self.ingestor, QueryProtocol)
        ):
            return None, reparsed
        flows = self._held_flow_reads(self.ingestor)
        keys = {key for _path, key, _data in reparsed}
        if moves is not None:
            keys.update(moves.gone)
        if peers := flows.flow_peers(keys):
            reparsed = [*reparsed, *self._require_flow_peers(peers, queue_callers)]
        return flows, reparsed

    def _scan_flow_file(
        self,
        path: Path,
        key: str,
        data: bytes,
        known: dict[str, tuple[bytes, FileFlowFunctions | None]],
    ) -> FileFlowFunctions | None:
        cached = known.get(key)
        if cached is not None and cached[0] == data:
            return cached[1]
        flow = self._file_flow_functions(path, data)
        known[key] = (data, flow)
        return flow

    def _scan_flow_files(
        self,
        entries: Iterable[tuple[Path, str, bytes]],
        known: dict[str, tuple[bytes, FileFlowFunctions | None]],
    ) -> None:
        """Scan the Go, JS/TS and, where the engine reads the run's, Python
        files of `entries` that `known` does not hold for their bytes,
        together on the engine's pool; `_scan_flow_file` then finds them
        there. Every other file is scanned through py-tree-sitter as it is
        reached."""
        on_the_engine = cs.RUST_ONLY_LANGUAGES
        if self._python_read_by_engine:
            on_the_engine |= {cs.SupportedLanguage.PYTHON}
        wanted = {
            key: (language, data)
            for path, key, data in entries
            if (language := self._tree_sitter_language(path)) is not None
            and language in on_the_engine
            and self._scans_flow(language)
            and ((cached := known.get(key)) is None or cached[0] != data)
        }
        go = {
            key: data
            for key, (language, data) in wanted.items()
            if language == cs.SupportedLanguage.GO
        }
        js_ts = [
            (key, language, data)
            for key, (language, data) in wanted.items()
            if language in cs.JS_TS_LANGUAGES
        ]
        python = [
            (key, data)
            for key, (language, data) in wanted.items()
            if language == cs.SupportedLanguage.PYTHON
        ]
        scanned: list[tuple[str, EngineFlowScan | None]] = []
        if go:
            scans = go_engine.go_flow_scans(list(go.values()))
            scanned += zip(go, scans, strict=True)
        if js_ts:
            scans = js_ts_engine.js_ts_flow_scans(js_ts)
            scanned += zip((key for key, _, _ in js_ts), scans, strict=True)
        for key, scan in scanned:
            if scan is not None:
                language, data = wanted[key]
                known[key] = (data, engine_file_flow(scan, language))
        if python:
            scans = python_engine.python_flow_scans(self.repo_path, python)
            known |= {
                key: (data, python_file_flow(scan))
                for (key, data), scan in zip(python, scans, strict=True)
                if scan is not None
            }

    def _scan_queued_flow(
        self,
        queued: list[tuple[Path, str, bytes]],
        files: dict[str, FileFlowFunctions],
        known: dict[str, tuple[bytes, FileFlowFunctions | None]],
    ) -> None:
        self._scan_flow_files(queued, known)
        for path, key, data in queued:
            if (flow := self._scan_flow_file(path, key, data, known)) is not None:
                files[key] = flow

    def _flow_changed_keys(
        self,
        edited: Mapping[str, Path],
        held: Collection[str],
        created: Collection[str],
        read_bytes: Callable[[str, Path], bytes | None] | None = None,
        known: dict[str, tuple[bytes, FileFlowFunctions | None]] | None = None,
    ) -> set[str]:
        """The edited files whose calls may hand a receiver a callback it did
        not get before, or no longer get one it did: a new file, one whose
        interface fingerprint moved (issue #3781), or a Go/C++ file whose
        call-site fingerprint moved (issue #3835)."""
        fingerprinted = INTERFACE_LANGUAGES - _semantic_frontend_languages(
            self.python_frontend
        )
        changed = {
            key
            for key, path in edited.items()
            if key in created
            or (key not in held and self._tree_sitter_language(path) in fingerprinted)
        }
        go_cpp_edited = {
            key: path
            for key, path in edited.items()
            if key not in changed
            and self._tree_sitter_language(path) in CALL_SITE_FINGERPRINT_LANGUAGES
        }
        if go_cpp_edited:
            changed |= self._go_cpp_call_site_changed(
                go_cpp_edited, edited, read_bytes, known
            )
        return changed

    def _scan_one_go_cpp_file(
        self,
        key: str,
        path: Path,
        read_bytes: Callable[[str, Path], bytes | None] | None,
        cache: dict[str, tuple[bytes, FileFlowFunctions | None]],
    ) -> tuple[FileFlowFunctions, CallSiteScan | None] | None:
        lang = self._tree_sitter_language(path)
        if lang not in CALL_SITE_FINGERPRINT_LANGUAGES:
            return None
        data = (
            read_bytes(key, path)
            if read_bytes is not None
            else _read_bytes(path, root=self.repo_path)
        )
        if data is None:
            return None
        flow = self._scan_flow_file(path, key, data, cache)
        if flow is None:
            return None
        sites = flow.call_sites()
        if sites is None and (root := self._parse_tree(path, lang, data)) is not None:
            sites = extract_file_calls(root, lang)
        return flow, sites

    def _scan_go_cpp_edited(
        self,
        all_edited: Mapping[str, Path],
        read_bytes: Callable[[str, Path], bytes | None] | None,
        cache: dict[str, tuple[bytes, FileFlowFunctions | None]],
    ) -> tuple[dict[str, FileFlowFunctions], dict[str, CallSiteScan]]:
        scanned: dict[str, FileFlowFunctions] = {}
        call_sites: dict[str, CallSiteScan] = {}
        for key, path in all_edited.items():
            if (
                result := self._scan_one_go_cpp_file(key, path, read_bytes, cache)
            ) is None:
                continue
            flow, sites = result
            scanned[key] = flow
            if sites is not None:
                call_sites[key] = sites
        return scanned, call_sites

    def _go_cpp_call_site_changed(
        self,
        go_cpp_edited: Mapping[str, Path],
        all_edited: Mapping[str, Path],
        read_bytes: Callable[[str, Path], bytes | None] | None,
        known: dict[str, tuple[bytes, FileFlowFunctions | None]] | None,
    ) -> set[str]:
        prior = _load_flow_state(_flow_state_file(self.state_dir, self.project_name))
        prior_fps = prior.call_site_fps if prior is not None else {}
        cache = {} if known is None else known
        all_scanned, all_calls = self._scan_go_cpp_edited(all_edited, read_bytes, cache)
        target_calls = {
            key: calls for key, calls in all_calls.items() if key in go_cpp_edited
        }
        if not target_calls:
            return set()
        handed = sorted(
            {
                h.name
                for calls in target_calls.values()
                for h in calls.handed
                if h.name is not None
            }
        )
        defined_callables = {
            fn.name for flow in all_scanned.values() for fn in flow.functions
        }
        for key, flow in all_scanned.items():
            if flow.language == cs.SupportedLanguage.GO:
                if (calls := all_calls.get(key)) is not None:
                    defined_callables |= calls.callable_classes
            else:
                defined_callables |= flow.classes
        callables = self._flow_callable_names(handed) | defined_callables
        return {
            key
            for key, calls in target_calls.items()
            if prior_fps.get(key) != call_site_fingerprint(calls, callables)
        }

    def _flow_field_keys(
        self,
        prior_flow_state: FlowState | None,
        files: Mapping[str, FileFlowFunctions],
        candidates: Mapping[str, FileFlowFunctions | None],
        moves: _FlowMoves | None,
    ) -> list[str]:
        if prior_flow_state is None or not prior_flow_state.python_complete:
            return self._fallback_python_field_keys(files, moves)
        if not (
            prior_flow_state.field_sites
            or prior_flow_state.field_calls
            or prior_flow_state.field_ctors
        ):
            return []
        held = moves.held if moves is not None else ()
        gone = moves.gone if moves is not None else ()
        active_py = [
            flow
            for key, flow in files.items()
            if key not in held and flow.language == cs.SupportedLanguage.PYTHON
        ]
        py_handed = sorted(handed_names(active_py))
        functions = self._flow_callable_names(py_handed) | defined_names(
            [*files.values(), *(c for c in candidates.values() if c)]
        )
        return prior_flow_state.field_closure_keys(files, held, gone, functions)

    def _fallback_python_field_keys(
        self, files: Mapping[str, FileFlowFunctions], moves: _FlowMoves | None
    ) -> list[str]:
        """When the persisted flow-state file is missing, corrupt, or has an
        incomplete Python baseline on a batch incremental sync, bring in all
        eligible Python files whenever a re-parsed or deleted Python file can
        affect callable-field edges so metadata rebuilds completely without
        forcing a full rebuild on a neutral upgrade edit or brand-new/retried
        plain file (Greptile + CodeRabbit, PR #3900)."""
        if moves is None or moves.fallback_py_keys is None:
            return []
        existing_cache: list[frozenset[str] | None] = []

        def existing_paths() -> frozenset[str] | None:
            if not existing_cache:
                existing_cache.append(
                    self._existing_module_paths()
                    if isinstance(self.ingestor, QueryProtocol)
                    else None
                )
            return existing_cache[0]

        needs_fallback = any(key.endswith(".py") for key in moves.gone) or any(
            _python_file_needs_field_fallback(
                key, flow, moves.edited, moves.held, existing_paths
            )
            for key, flow in files.items()
        )
        if not needs_fallback:
            return []
        self._python_flow_rebuilt_this_run = True
        gone = set(moves.gone)
        return sorted(
            key
            for key in moves.fallback_py_keys
            if key not in files and key not in gone
        )

    def _registry_callable_simple_names(self) -> set[str]:
        prefix = self.project_name + cs.SEPARATOR_DOT
        names: set[str] = set()
        for qn, node_type in self.function_registry.items():
            if node_type not in _CALLABLE_NODE_TYPES or not qn.startswith(prefix):
                continue
            tail = qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
            names.add(tail.rpartition(cs.SEPARATOR_DOUBLE_COLON)[2])
        return names

    def _saved_flow_callable_names(self, handed: list[str]) -> set[str]:
        if not handed:
            return set()
        if isinstance(self.ingestor, QueryProtocol):
            try:
                return self._flow_callable_names(handed)
            except Exception:
                return self._registry_callable_simple_names()
        return self._registry_callable_simple_names()

    def _build_updated_flow_state(
        self, deleted_keys: Collection[str], *, is_full_build: bool
    ) -> FlowState:
        rebuilt_py = self._python_flow_rebuilt_this_run and not self._flow_unreadable_py
        if is_full_build:
            state = FlowState(python_complete=not self._flow_unreadable_py)
        else:
            prior = _load_flow_state(
                _flow_state_file(self.state_dir, self.project_name)
            )
            state = (
                prior if prior is not None else FlowState(python_complete=rebuilt_py)
            )
            if rebuilt_py:
                state.python_complete = True
        reparsed_by_key: dict[str, tuple[Path, cs.SupportedLanguage]] = {
            cached_relative_path(fp, self.repo_path).as_posix(): (fp, lang)
            for fp, lang in self._flow_reparsed_files
        }
        state.drop_files({*deleted_keys, *reparsed_by_key})
        self._update_flow_state_ctors(state, reparsed_by_key)
        self._update_flow_state_fields(state, reparsed_by_key)
        self._update_flow_state_call_sites(state)
        return state

    def _update_flow_state_ctors(
        self,
        state: FlowState,
        reparsed_by_key: Mapping[str, tuple[Path, cs.SupportedLanguage]],
    ) -> None:
        call_processor = self.factory.call_processor
        for key, (fp, lang) in reparsed_by_key.items():
            if lang != cs.SupportedLanguage.PYTHON:
                continue
            for cls_qn in call_processor.ctor_classes_for(fp):
                params, param_attrs, bases = call_processor.ctor_class_details(cls_qn)
                state.field_ctors[cls_qn] = CtorMeta(key, params, param_attrs, bases)

    @staticmethod
    def _resolved_field_pairs(
        state: FlowState, raw_sites: Iterable[tuple[str, int | str]]
    ) -> set[tuple[str, str]]:
        resolved_pairs: set[tuple[str, str]] = set()
        for cls_qn, slot in raw_sites:
            if (resolved := state.resolve_field_site_owner(cls_qn, slot)) is None:
                continue
            owner_qn, fld = resolved
            resolved_pairs.add((owner_qn, fld))
            if cls_qn != owner_qn:
                resolved_pairs.add((cls_qn, fld))
        return resolved_pairs

    def _update_flow_state_fields(
        self,
        state: FlowState,
        reparsed_by_key: Mapping[str, tuple[Path, cs.SupportedLanguage]],
    ) -> None:
        call_processor = self.factory.call_processor
        for key, (fp, lang) in reparsed_by_key.items():
            if lang != cs.SupportedLanguage.PYTHON:
                continue
            if field_calls := call_processor.field_call_names_for(fp):
                state.field_calls[key] = field_calls
            if resolved_pairs := self._resolved_field_pairs(
                state, call_processor.raw_field_sites_for(fp)
            ):
                state.field_sites[key] = resolved_pairs

    def _update_flow_state_call_sites(self, state: FlowState) -> None:
        if not self._flow_call_sites_this_run:
            return
        handed = sorted(
            {
                h.name
                for calls in self._flow_call_sites_this_run.values()
                for h in calls.handed
                if h.name is not None
            }
        )
        callables = self._saved_flow_callable_names(handed)
        for key, calls in self._flow_call_sites_this_run.items():
            state.call_site_fps[key] = call_site_fingerprint(calls, callables)

    def _persist_flow_state(
        self, state: FlowState, *, force_write: bool = False
    ) -> None:
        flow_path = _flow_state_file(self.state_dir, self.project_name)
        if not (force_write or state.is_non_empty() or flow_path.is_file()):
            return
        if not force_write and _flow_state_unchanged(flow_path, state):
            return
        _save_flow_state(flow_path, state)

    def _flow_callee_keys(
        self,
        callees: FlowCallees,
        files: Mapping[str, FileFlowFunctions],
        candidates: dict[str, FileFlowFunctions | None],
        known: dict[str, tuple[bytes, FileFlowFunctions | None]],
        moves: _FlowMoves | None,
        settler: FlowSettler,
    ) -> list[str]:
        """The files not yet re-parsed that the re-parsed call sites need
        walked: the factories their closure calls go through, and for the
        call sites of `moves`, the receivers they hand a callback to.

        A receiver is known by name only, and whether it takes part in
        callable flow can hang on a file further on (`wrap(cb)` forwards to
        `run_callback`, defined elsewhere), so every name a candidate hands
        on is looked up before any candidate is judged."""
        changed = moves.changed if moves is not None else ()
        edited = moves.edited if moves is not None else ()
        # A name a changed file hands on is a callable when the project
        # defines a function, method or class by it, in the graph or in a file
        # this run reads.
        handing = [
            flow
            for key, flow in files.items()
            if key in changed and not callees.noted(key)
        ]
        functions = self._flow_callable_names(
            sorted(handed_names(handing))
        ) | defined_names([*files.values(), *(c for c in candidates.values() if c)])
        for key, flow in files.items():
            callees.reparsed(key, flow, key in edited, key in changed, functions)
        while names := callees.ask():
            definitions = self._resolve_flow_definitions(
                names, files, candidates, known, moves
            )
            callees.answer(definitions, {**candidates, **files})
        everything = [*files.values(), *(flow for flow in candidates.values() if flow)]
        flow_names = settler.settle(everything)
        scanned_all = {**candidates, **files}
        returned = sorted(callees.returned_names(scanned_all))
        factory_callables = (
            self._flow_callable_names(returned) | defined_names(everything)
            if returned
            else None
        )
        return sorted(
            key
            for key in callees.joined(scanned_all, flow_names, factory_callables)
            if key not in files
        )

    def _resolve_flow_definitions(
        self,
        names: list[str],
        files: Mapping[str, FileFlowFunctions],
        candidates: dict[str, FileFlowFunctions | None],
        known: dict[str, tuple[bytes, FileFlowFunctions | None]],
        moves: _FlowMoves | None,
    ) -> list[tuple[str, str]]:
        definitions = _scanned_flow_definitions(files, names)
        rows = [
            (path, name)
            for path, name in self._flow_definition_rows(names)
            if path not in files
        ]
        sources = {
            path: self._flow_candidate_source(path, moves)
            for path, _name in rows
            if path not in candidates
        }
        self._scan_flow_files(
            ((source[0], key, source[1]) for key, source in sources.items() if source),
            known,
        )
        for path, source in sources.items():
            candidates[path] = (
                None
                if source is None
                else self._scan_flow_file(source[0], path, source[1], known)
            )
        definitions.extend(rows)
        return definitions

    @staticmethod
    def _flow_candidate_source(
        key: str, moves: _FlowMoves | None
    ) -> tuple[Path, bytes] | None:
        return moves.read(key) if moves is not None and moves.read else None

    @contextmanager
    def _flow_reads_held(self) -> Generator[None]:
        """Hold one `FlowReads` until the block ends (`_holds_flow_reads`)."""
        if self._flow_reads is not None or not isinstance(self.ingestor, QueryProtocol):
            yield
            return
        self._flow_reads = FlowReads(
            self.ingestor.fetch_all,
            self.project_name + cs.SEPARATOR_DOT,
            self._longer_registered_projects(),
        )
        try:
            yield
        finally:
            self._flow_reads = None

    def _longer_registered_projects(self) -> tuple[str, ...]:
        prefix = f"{self.project_name}{cs.SEPARATOR_DOT}"
        return tuple(
            sorted(
                name
                for name in self._registered_project_names()
                if name.startswith(prefix)
            )
        )

    def _held_flow_reads(self, ingestor: QueryProtocol) -> FlowReads:
        if self._flow_reads is not None:
            return self._flow_reads
        return FlowReads(
            ingestor.fetch_all,
            self.project_name + cs.SEPARATOR_DOT,
            self._longer_registered_projects(),
        )

    def _flow_callee_names(self, keys: list[str]) -> list[str]:
        """The names of what the files at `keys` reach, from their edges."""
        if not keys or not isinstance(self.ingestor, QueryProtocol):
            return []
        try:
            return self._held_flow_reads(self.ingestor).callee_names(keys)
        except Exception:
            if not self._is_full_build:
                raise
            logger.warning(ls.PRUNE_QUERY_FAILED, label="callable-flow callees")
            return []

    def _flow_callable_names(self, names: list[str]) -> set[str]:
        """Each name in `names` defined as a function, method or class in the
        project."""
        if not names or not isinstance(self.ingestor, QueryProtocol):
            return set()
        try:
            return self._held_flow_reads(self.ingestor).callable_names(names)
        except Exception:
            if not self._is_full_build:
                raise
            logger.warning(ls.PRUNE_QUERY_FAILED, label="callable-flow callables")
            return set()

    def _flow_definition_rows(self, names: list[str]) -> list[tuple[str, str]]:
        """(path, name) of each function, method or class named one of `names`."""
        if not names or not isinstance(self.ingestor, QueryProtocol):
            return []
        try:
            return self._held_flow_reads(self.ingestor).definitions(names)
        except Exception:
            if not self._is_full_build:
                raise
            logger.warning(ls.PRUNE_QUERY_FAILED, label="callable-flow definitions")
            return []

    def _flow_caller_keys(self, holders: Mapping[str, Collection[str]]) -> list[str]:
        """The files calling into the flow functions `holders` names for
        each holder file, whose walks write its callable-flow edges."""
        if not isinstance(self.ingestor, QueryProtocol):
            return []
        try:
            rows = self._held_flow_reads(self.ingestor).caller_rows(holders.keys())
        except Exception:
            if not self._is_full_build:
                raise
            logger.warning(ls.PRUNE_QUERY_FAILED, label="callable-flow callers")
            return []
        return flow_caller_paths(rows, holders)

    def _scans_flow(self, language: cs.SupportedLanguage) -> bool:
        """Whether the closure reads a file of `language`: one whose
        functions can invoke a parameter, with its grammar and functions
        query loaded."""
        language_queries = self.queries.get(language)
        return (
            language in cs.CALLABLE_FLOW_LANGUAGES
            and language_queries is not None
            and language_queries.get(cs.KEY_PARSER) is not None
            and language_queries.get(cs.QUERY_FUNCTIONS) is not None
        )

    def _file_flow_functions(
        self, filepath: Path, file_bytes: bytes
    ) -> FileFlowFunctions | None:
        language = self._tree_sitter_language(filepath)
        if language not in cs.CALLABLE_FLOW_LANGUAGES:
            return None
        root = self._c_header_root(filepath, language, file_bytes)
        if root is not None:
            language = cs.SupportedLanguage.C
        language_queries = self.queries.get(language)
        if language_queries is None:
            return None
        parser = language_queries.get(cs.KEY_PARSER)
        functions_query = language_queries.get(cs.QUERY_FUNCTIONS)
        if parser is None or functions_query is None:
            return None
        if root is None:
            root = parse_with_preproc_recovery(
                parser, grammar_bytes(file_bytes, language, filepath), language
            ).root_node
        captures = sorted_captures(QueryCursor(functions_query), root)
        classes_query = language_queries.get(cs.QUERY_CLASSES)
        class_nodes = (
            sorted_captures(QueryCursor(classes_query), root).get(cs.CAPTURE_CLASS, ())
            if classes_query is not None
            else ()
        )
        return FileFlowFunctions(
            captures.get(cs.CAPTURE_FUNCTION, ()),
            language,
            root,
            class_nodes=class_nodes,
        )

    def _captured_inbound_edges(
        self, reindexed_keys: list[str], deleted_set: set[str]
    ) -> list[ResultRow]:
        """The re-indexed files' inbound edges, minus those from deleted files."""
        return [
            row
            for row in self._capture_inbound_edges(reindexed_keys)
            if row.get(cs.KEY_CALLER_PATH) not in deleted_set
        ]

    def _flush_frontend_emission(self) -> None:
        """Flush a frontend's buffered emission before the direct deletes."""
        # A frontend that ran before this method may still hold its emission
        # in the ingestor's buffer, and the deletes below go to the graph
        # directly: flushed, they see what the frontend wrote whenever the
        # buffer happened to fill, rather than sometimes the old subtree and
        # sometimes the new one (CodeRabbit, PR #2247).
        if self._cpp_frontend_covered:
            self.ingestor.flush_all()

    def _drop_deleted_file_state(self, deleted_before_parse: list[str]) -> None:
        """Drop the in-memory state of every file deleted before the parse."""
        # The in-memory side of a deleted file goes now as well: a reused
        # updater (the watcher's `remove_file_from_state` path, or any caller
        # holding one across `run()` calls) otherwise resolves this
        # run's re-parsed importers against the deleted definitions and
        # suffixes a same-stem replacement's qn (issue #1575). The late
        # deletion block repeats this harmlessly.
        for deleted_key in deleted_before_parse:
            self.remove_file_from_state(self.repo_path / deleted_key)

    def _rerun_flux_frontends(
        self,
        changed_entries: list[tuple[Path, str, bool, bytes]],
        flux_keys: tuple[str, ...],
    ) -> Exception | None:
        """Re-run the covering frontends after the stale delete; the first
        failure is returned for the caller to raise before the cache commit."""
        first_failure: Exception | None = None
        # Any covered file in flux re-runs it, an added one included.
        if settings.CPP_FRONTEND != cs.CppFrontend.HYBRID and any(
            key in self._cpp_frontend_covered for key in flux_keys
        ):
            for _fp, file_key, is_new, _b in changed_entries:
                if is_new and file_key in self._cpp_frontend_covered:
                    self._delete_module_entities(file_key)
            self._cpp_frontend_covered = frozenset()
            # Every frontend that adds to the covered set runs again with it,
            # in run()'s order: clearing it dropped the others' files too, so
            # the file pass parsed them and their output was not regenerated
            # (CodeRabbit, PR #2247).
            # The stale subtrees are already gone, so a failing re-run must
            # not end the run here: with nothing covered the file pass below
            # rebuilds those files with tree-sitter, and the error is raised
            # before the cache commit so the next run retries, as a failed
            # file is (CodeRabbit, PR #2247).
            #
            # Each frontend separately: one that completed keeps its coverage,
            # so a later emitter's failure does not send the C++ files it has
            # already re-emitted through tree-sitter as well (CodeRabbit, PR
            # #2247). A failed C++ run leaves nothing it can vouch for.
            try:
                self._run_cpp_frontend()
            except Exception as exc:
                logger.error(ls.INCREMENTAL_FRONTEND_RERUN_FAILED, error=exc)
                self._cpp_frontend_covered = frozenset()
                first_failure = exc
            try:
                self._run_emitting_frontends(FrontendPhase.BEFORE_DEFINITIONS)
            except Exception as exc:
                logger.error(ls.INCREMENTAL_FRONTEND_RERUN_FAILED, error=exc)
                first_failure = first_failure or exc
        return first_failure

    def _checkpoint_unchanged_reparse(
        self, cache_path: Path, keys: Collection[str]
    ) -> None:
        """Mark, in the hash cache on disk, the unchanged files whose subtrees
        are about to go, before the first delete.

        Such a file re-parses because of another: an importer whose awaited
        file came, a caller of an edited file. Each run finds it from graph
        rows the delete removes, so a run stopped between the delete and its
        rebuild left the next run nothing to find it by, and its unchanged
        hash kept it skipped: its definitions and edges were gone for good
        (#3985 review). Marked, it reads as changed until a run publishes its
        own cache. The cache keeps its time, the instant every file it does
        not name was last judged, as a re-ingest keeps it.

        A cache there but unreadable this moment raises OSError, so the
        caller deletes nothing: the next run may read it, and a sync that went
        on and stopped after the delete left those files skipped as before
        (#3985 review). With no cache, or one that does not parse, the next
        run indexes every file afresh and needs no mark. A marked cache that
        cannot be published is logged and the sync goes on, as a run whose
        state folder refuses writes completes.
        """
        if not keys:
            return
        try:
            observed_at = cache_path.stat().st_mtime
        except FileNotFoundError:
            return
        except OSError as exc:
            raise OSError(
                ls.HASH_CACHE_CHECKPOINT_FAILED.format(path=cache_path, error=exc)
            ) from exc
        on_disk, error = engine_frame.frame_read_hash_cache(cache_path)
        if error is not None:
            _require_readable_hash_cache(cache_path)
            return
        marked = dict.fromkeys(
            (key for key in keys if key in on_disk), cs.HASH_CACHE_UNREADABLE
        )
        # Not the run's publish: the previous cache, marked.
        if marked:
            _replace_hash_cache(cache_path, {**on_disk, **marked}, observed_at)

    def _clear_state_before_reparse(self, filepath: Path, is_new: bool) -> None:
        """Drop a known file's in-memory state before its re-parse."""
        if not is_new:
            self.remove_file_from_state(
                filepath,
                frontend_current=bool(self._cpp_frontend_covered)
                and cached_relative_path(filepath, self.repo_path).as_posix()
                in self._cpp_frontend_covered,
            )

    def _clear_entangled_state(
        self,
        entries: Sequence[tuple[Path, str, bool, bytes]],
        partners: NamePartners,
    ) -> set[Path]:
        """Drop the state of every re-parsed file the Go name rules paired,
        and of every re-parsed file sharing a name with another, before any
        of them parses; the paths dropped.

        The loop drops a file's state only on reaching it, so a reused
        updater still held what a file later in walk order registered last
        run while an earlier one registered: `Core.cs` added beside an
        indexed `Core/Util.go` found the Go function's old `Helper` in place
        and took its `@line` variant, where a fresh index names the class
        first. The pairs the rules find start from the files the run edits;
        a tsconfig edit re-parses every JS/TS module as a waiter, and
        `Core.ts`'s `namespace Util { interface Helper }` met
        `Core/Util.ts`'s old `function Helper` the same way (#3983 review).
        """
        entangled = partners.entangled | partners.among(
            [file_key for _path, file_key, _new, _bytes in entries]
        )
        if not entangled:
            return set()
        cleared: set[Path] = set()
        for filepath, file_key, is_new, _bytes in entries:
            if file_key in entangled:
                self._clear_state_before_reparse(filepath, is_new)
                cleared.add(filepath)
        return cleared

    def _flush_if_due(self, processed_since_flush: int) -> int:
        """Flush every `FILE_FLUSH_INTERVAL` files; the count since the last."""
        if processed_since_flush >= settings.FILE_FLUSH_INTERVAL:
            logger.info(f"Periodic flush after {processed_since_flush} files processed")
            self.ingestor.flush_all()
            processed_since_flush = 0
        return processed_since_flush

    def _delete_reconciled_files(
        self, deleted_keys: set[str], deleted_set: set[str]
    ) -> None:
        """Delete each reconciled file's state, subtree and File node."""
        if deleted_keys:
            logger.info(
                "Removed state for {count} deleted files", count=len(deleted_keys)
            )
            for deleted_key in deleted_keys:
                deleted_path = self.repo_path / deleted_key
                # A key cleared before the parse gets neither a second state
                # drop nor a second module delete: the state drop keys on the
                # module qn, which a same-stem replacement parsed since has
                # taken over (its CommonJS export entry would go with it).
                # Only the File node is still to go.
                if deleted_key not in deleted_set:
                    self.remove_file_from_state(deleted_path)
                    self._delete_module_entities(deleted_key)
                self._drop_file_node(deleted_path)

    def _drop_file_node(self, path: Path) -> None:
        if not isinstance(self.ingestor, QueryProtocol):
            return
        # Use the entry's own identity, even when a link replaced it
        # (#2451). A regular file still on disk has only left this project's
        # walk. Another project can still keep it in the same Folder (#3650).
        identity = cached_file_identity_posix(path)
        if not path_utils.is_symlink_entry(path) and path_utils.is_regular_file(path):
            self._release_entry(self.ingestor, identity, cs.NodeLabel.FILE)
        else:
            self.ingestor.execute_write(cs.CYPHER_DELETE_FILE, {cs.KEY_PATH: identity})

    def _write_file_plan(
        self,
        eligible_files: list[tuple[Path, str]],
        scan: _FileScan,
        is_full_build: bool,
        deleted_keys: set[str],
    ) -> None:
        """Write hand-off A, the file plan, when a hand-off directory is set:
        what discovery and change detection decided, before any file parses."""
        if self.handoff_dir is None:
            return
        files = [
            PlannedFile(file_key, self._route(filepath), scan.new_hashes.get(file_key))
            for filepath, file_key in eligible_files
        ]
        # A full build re-parses every file, so only an incremental run says
        # which it re-parses and which it deletes.
        if is_full_build:
            write_file_plan(self.handoff_dir, files)
        else:
            write_file_plan(
                self.handoff_dir, files, scan.reparse_reasons(), deleted_keys
            )

    def _write_project_index(self, known_module_paths: dict[str, str]) -> None:
        """Write hand-off B, the project index, when a hand-off directory is
        set: the registries pass 3 resolves calls against."""
        if self.handoff_dir is None:
            return
        dp = self.factory.definition_processor
        imports = self._project_index_import_state(known_module_paths)
        write_project_index(
            self.handoff_dir,
            self.repo_path,
            ProjectIndex(
                modules=dp.module_qn_to_file_path,
                definitions=self.function_registry.items(),
                simple_names=self.simple_name_lookup,
                imports=imports.import_mapping,
                parents=dp.class_inheritance,
                go=GoProjectIndex(
                    packages=dp.go_package_names,
                    methods=dp.go_methods,
                    interfaces=dp.go_interfaces,
                    proven=dp.go_proven_pairs,
                    guessed=dp.go_guessed_pairs,
                    pair_builds=dp.go_pair_builds,
                    return_types=dp.go_function_return_types,
                    builds=dp.go_builds,
                ),
                js=JsProjectIndex(
                    exports=imports.js_export_bindings,
                    default_exports=imports.esm_default_exports,
                    commonjs_exports=imports.commonjs_direct_exports,
                    packages=imports.js_workspace_packages,
                    tsconfigs=imports.js_tsconfigs,
                    overloads=dp.folded_overloads,
                ),
                py=self._project_index_py_tables(imports),
            ),
        )

    def _project_index_py_tables(self, imports: ImportProcessor) -> PyProjectIndex:
        """Python's own tables, as a fresh index holds them.

        `imports` holds every module's import parse. Pass 2 folds the
        overloads of every Python module it parses, empty or not, so one
        without an entry was not parsed by this run: its stubs are read off
        its tree, as JS/TS's are. The registry has the aliases and members of
        an unchanged class from the graph."""
        dp = self.factory.definition_processor
        modules: dict[str, PyModuleTables] = {}
        for module_qn, path in dp.module_qn_to_file_path.items():
            if module_language(path) != cs.SupportedLanguage.PYTHON:
                continue
            overloads = dp.folded_overloads.get(module_qn)
            if overloads is None:
                entry = self.ast_cache.peek(path)
                overloads = folded_overload_stubs(entry[0]) if entry else frozenset()
            modules[module_qn] = imports.python_module_tables(module_qn, overloads)
        registry = self.function_registry
        return PyProjectIndex(
            modules=modules,
            member_aliases=registry.member_aliases(),
            non_method_members=registry.non_method_members(),
            # A repository without Python has no use for its layout.
            source_roots=imports.python_layout.roots if modules else {},
            stubs=self._skipped_python_stubs(),
        )

    def _skipped_python_stubs(self) -> Iterator[tuple[Path, Path]]:
        """Each walked `.pyi` stub `_route` gives no grammar, with the
        implementation that is indexed in its place."""
        for path, _key in self._walked_files():
            implementation = python_stub_implementation(
                path, self.repo_path, self.exclude_paths, self.unignore_paths
            )
            if implementation is not None:
                yield path, implementation

    def _project_index_import_state(
        self, known_module_paths: dict[str, str]
    ) -> ImportProcessor:
        """The import state holding every module's import map, as a fresh
        index of the tree holds them.

        A fresh index parses every file's imports. An incremental run parses
        those of the files it re-parses and of the unchanged modules they
        reach, and opens no other file, so a new updater holds no map for the
        rest (issue #3796); Go's and JS/TS's come from the engine's hand-back.
        The hand-off parses those the way the run parses a
        reached one, into a copy of the import state: the run's own, which
        every later pass resolves through, stays as it is without a hand-off,
        and so does the graph. `known_module_paths` is what the run finished
        its maps against.
        """
        import_processor = self.factory.import_processor
        mapping = import_processor.import_mapping
        module_paths = self.factory.definition_processor.module_qn_to_file_path
        unheld = [qn for qn in module_paths if qn not in mapping]
        if self._is_full_build or not unheld:
            return import_processor
        detached = import_processor.detached_copy()
        siblings = detached.stem_sibling_modules(module_paths)
        for module_qn in unheld:
            path = module_paths[module_qn]
            asked = self._imports_language(path)
            if (
                asked is None
                or asked in cs.RUST_ONLY_LANGUAGES
                or (entry := self.ast_cache.peek(path)) is None
            ):
                continue
            root_node, language = entry
            detached.restore_unparsed_imports(
                root_node,
                module_qn,
                language,
                self.queries,
                self.factory.definition_processor.function_locations,
            )
            # Re-pointed as the run re-points a restored map (#2586).
            detached.point_module_imports_at_own_language_siblings(
                module_qn, module_paths, siblings
            )
        # The run's last steps over the maps, taken before these were
        # restored: a Rust file's inline `mod` maps commit only at the
        # arbitration, and a Scala import names a package until every module
        # declaring one is known (#2450).
        detached.finalise_rust_mod_scope_uses(known_module_paths)
        detached.resolve_scala_project_imports(known_module_paths)
        return detached

    def _log_process_counts(self, scan: _FileScan, changed_count: int) -> None:
        """Log how many files were skipped, changed and unreadable."""
        if scan.skipped_count > 0:
            logger.info("Skipped {count} unchanged files", count=scan.skipped_count)
        if changed_count > 0:
            logger.info("Re-indexing {count} changed files", count=changed_count)
        if scan.unreadable_count > 0:
            logger.info(
                "Skipped {count} unreadable files (removed or not readable)",
                count=scan.unreadable_count,
            )

    def _finish_manifests(self) -> None:
        """Every manifest of the run is read: report them, drop what was held."""
        self._log_unparsable_manifests()
        self.factory.definition_processor.parsed_build_files.clear()

    def _log_unparsable_manifests(self) -> None:
        """Name the manifests this run could not parse in one WARNING (#2568).

        Each is a DEBUG line already: fixture and mock manifests are broken on
        purpose often enough that a line apiece buried the run's own output,
        so they are counted like the unreadable files above. The shallowest is
        the one named, so a broken root manifest, which is the project's own
        dependency list, is never hidden behind a fixture that sorts first.
        """
        unparsable = self.factory.definition_processor.unparsable_manifests
        if not unparsable:
            return
        first = min(unparsable, key=lambda path: (len(path.parts), path))
        logger.warning(
            "{count} dependency manifest(s) could not be parsed, so their dependencies are not in the graph (first: {path}: {error})",
            count=len(unparsable),
            path=cached_relative_path(first, self.repo_path).as_posix(),
            error=unparsable[first],
        )
        unparsable.clear()

    def _stash_pending_caches(
        self,
        cache_path: Path,
        dir_mtimes_path: Path,
        scan: _FileScan,
        pristine_hashes: FileHashCache,
        cache_mtime: float,
    ) -> None:
        """Stash the hash cache and directory mtimes for `run` to commit."""
        new_hashes = scan.new_hashes
        unreadable_keys = scan.unreadable_keys
        single_gone_key = scan.single_gone_key
        if self._single_file is None:
            self._pending_hash_cache = (cache_path, new_hashes)
            # A file this run could not read carries the unreadable mark in
            # the cache: the next run's in-sync check refuses on it and the
            # pass hashes it whatever its mtime, so it is retried as a KNOWN
            # file with its old subtree deleted first (issue #1983).
            if unreadable_keys:
                logger.warning(
                    ls.INCREMENTAL_UNREADABLE_RETRY, count=len(unreadable_keys)
                )
            self._pending_dir_mtimes = (dir_mtimes_path, self._collected_dir_mtimes)
        else:
            # Two different remedies, because the run has different standing
            # on each (#1619). It DID hash its one file, so that hash is worth
            # recording -- merged over the previous run's entries, never
            # replacing them, or the next full run treats every sibling as
            # new. It collected NO directory mtimes at all
            # (`_collect_eligible_files` returns above the walk that populates
            # them), so there is nothing to merge and writing the empty
            # collection would wipe the previous walk's record wholesale.
            # ...but only when there IS a previous run's cache to merge over.
            # With none (missing, empty or unreadable), publishing the one
            # hash this run took would create a cache naming a single file,
            # which the next PROJECT run reads as authoritative: every
            # sibling is then absent from `old_hashes`, takes the `is_new`
            # path, skips delete-before-reingest, and an edited sibling's
            # previous entities survive beside the fresh parse. Writing
            # nothing keeps the next project run a full build, which
            # reconciles properly (#1619 review, round 5). Measured: with the
            # cache removed, a single-file run then a project run left
            # `module_b.py` undeleted after an edit.
            merged_hashes = {**pristine_hashes, **new_hashes}
            if self._capture_lacks_subtree_edges():
                # A single-file run leaves the project's parser fingerprint at
                # the previous capture, so a later full-capture sync would skip
                # this file on hash match while stamping Project complete.
                # Marking it unreadable forces that sync to re-parse and
                # restore its structure edges before clearing migration state.
                merged_hashes.update(
                    dict.fromkeys(self._reparsed_file_keys, cs.HASH_CACHE_UNREADABLE)
                )
            if single_gone_key is not None:
                # The deleted target must leave the cache too, or the next
                # project run reads it as indexed and never reconciles the
                # graph (#1737).
                merged_hashes.pop(single_gone_key, None)
            self._pending_hash_cache = (
                (cache_path, merged_hashes) if pristine_hashes else None
            )
            # And it must carry the PREVIOUS cache's mtime forward rather
            # than stamping this run's instant. The merged entries are mostly
            # the previous run's hashes, so stamping now would assert every
            # sibling was observed just now: a sibling edited before this run
            # then satisfies `changed_at <= cache_mtime` with a hash that
            # still matches, and the next project run reports "already in
            # sync" and never indexes the edit (#1619 review).
            #
            # Note this must be the previous mtime, NOT None. None skips the
            # `os.utime` in `run` altogether, which leaves the file its own
            # write time -- LATER than this run's instant, so it makes the
            # trap worse rather than closing it. `cache_mtime` was read at the
            # top of this method, before anything wrote to the cache.
            #
            # `or 0.0`, never `or None`: `cache_mtime` is 0.0 when the previous
            # stamp was distrusted for being in the future (issue #1665), and
            # 0.0 is falsy, so `or None` would take exactly the branch the
            # paragraph above warns against. The epoch vouches for nothing,
            # which is the honest claim for a run whose predecessor's stamp
            # could not be trusted; None vouches for now, and loses a sibling
            # edited before this run, permanently.
            self._pending_cache_observed_at = cache_mtime or 0.0

    def _stash_parser_fingerprint(self, scan: _FileScan, is_full_build: bool) -> None:
        """Stash the parser fingerprint when this run covered the project."""
        unreadable_keys = scan.unreadable_keys
        self._unmigrated_files_remaining = (
            bool(unreadable_keys)
            or self._graph_state_unknown
            or self._single_file is not None
        )
        self._flow_unreadable_py = any(key.endswith(".py") for key in unreadable_keys)
        new_hashes = scan.new_hashes
        unmarked_unreadable = {
            key
            for key in unreadable_keys
            if new_hashes.get(key) != cs.HASH_CACHE_UNREADABLE
        }
        covered_the_project = not unmarked_unreadable and not self._graph_state_unknown
        if covered_the_project and (
            is_full_build or (self._parser_changed and self._single_file is None)
        ):
            self._pending_parser_fingerprint = compute_parser_fingerprint(
                repo_path=self.repo_path,
                capture=self.capture,
                state_dir=self.state_dir,
                engines=self.engines,
                python_frontend=self.python_frontend,
            )

    def _forget_evicted_captures(self, file_path: Path) -> None:
        self.factory._func_class_captures_cache.pop(file_path, None)

    def _is_read_ahead(self, language: cs.SupportedLanguage) -> bool:
        """Whether the engine read the run's files of `language` before pass
        2, which parses none of them then: Go's and JS/TS's always, Python's
        where it runs on Rust."""
        if language == cs.SupportedLanguage.PYTHON:
            return self._python_slots is not None
        return language in cs.RUST_ONLY_LANGUAGES

    def _pre_parse_changed_files(
        self,
        changed_entries: list[tuple[Path, str, bool, bytes]],
    ) -> dict[Path, tuple[Node, dict[str, list] | None]]:
        # Every changed file parses here, before any stale subtree is
        # deleted, so a parse failure leaves the old graph in place. Only
        # trees within the AST cache's bounds (entry count AND its memory
        # measure, `tree_bytes`) are KEPT for the loop to consume:
        # holding all of them pinned every tree of a first index for the
        # whole pass (microsoft/vscode: OOM at 11.5 GB, issue #2926). The
        # rest parse again when the loop reaches them.
        result: dict[Path, tuple[Node, dict[str, list] | None]] = {}
        retain = self.ast_cache.max_entries
        retained_bytes = 0
        for filepath, _file_key, _is_new, file_bytes in changed_entries:
            language = self._tree_sitter_language(filepath)
            if language is None or self._is_read_ahead(language):
                continue
            # `parsers` and `queries` arrive separately; a language one lacks
            # is left to the per-file path rather than aborting the run.
            language_queries = self.queries.get(language)
            if language_queries is None:
                continue
            parser = language_queries.get(cs.KEY_PARSER)
            if parser is None:
                continue
            tree = parse_with_preproc_recovery(
                parser, grammar_bytes(file_bytes, language, filepath), language
            )
            root_node = tree.root_node
            size = tree_bytes(root_node)
            if (
                len(result) >= retain
                or retained_bytes + size > self.ast_cache.max_memory_bytes
            ):
                continue
            retained_bytes += size
            combined_query = COMBINED_FUNC_CLASS_IMPORT_QUERIES.get(language)
            combined_captures: dict[str, list] | None = None
            if combined_query:
                cursor = QueryCursor(combined_query)
                combined_captures = sorted_captures(cursor, root_node)
            result[filepath] = (root_node, combined_captures)
        return result

    def _c_header_root(
        self, path: Path, language: cs.SupportedLanguage, data: bytes | None
    ) -> Node | None:
        if language != cs.SupportedLanguage.CPP or path.suffix != cs.EXT_H:
            return None
        queries = self.queries.get(cs.SupportedLanguage.C)
        parser = queries.get(cs.KEY_PARSER) if queries else None
        if parser is None:
            return None
        if data is None:
            data = _read_bytes_or_none(path, root=self.repo_path)
            if data is None:
                return None
        return c_header_root(parser, grammar_bytes(data, cs.SupportedLanguage.C, path))

    def _process_single_file(
        self,
        filepath: Path,
        file_bytes: bytes | None = None,
        pre_parsed: tuple[Node, dict[str, list] | None] | None = None,
    ) -> None:
        """Ingest one file through the tier `_route` sends it to.

        Every file gets a File node regardless, so an unclaimed extension is
        still represented in the graph.
        """
        # A build.gradle.kts is also Kotlin source. Reading its dependency
        # declarations must not take its module away from the structural tier.
        if filepath.name.lower() in cs.JVM_BUILD_SCRIPTS:
            self.factory.definition_processor.process_dependencies(filepath)
        match self._route(filepath):
            case FileRoute(tier=cs.FileTier.CPP_FRONTEND):
                # The libclang frontend already emitted this file's
                # definitions; it keeps only the generic File node.
                pass
            case FileRoute(tier=cs.FileTier.TREE_SITTER, language=language) if (
                language is not None
            ):
                header = self._c_header_root(filepath, language, file_bytes)
                if header is not None:
                    # Discard any captures made with the C++ query in preflight.
                    language = cs.SupportedLanguage.C
                    pre_parsed = (header, None)
                self._process_tree_sitter_file(
                    filepath, language, file_bytes, pre_parsed
                )
            case FileRoute(tier=cs.FileTier.MANIFEST):
                self.factory.definition_processor.process_dependencies(filepath)
            case FileRoute(tier=cs.FileTier.NOTEBOOK):
                self._process_notebook(filepath, file_bytes)
            case _:
                self.process_with_secondary_tier(filepath)

        self.factory.structure_processor.process_generic_file(filepath)

    def _process_tree_sitter_file(
        self,
        filepath: Path,
        language: cs.SupportedLanguage,
        file_bytes: bytes | None,
        pre_parsed: tuple[Node, dict[str, list] | None] | None,
    ) -> None:
        """Pass 2 of a file a loaded grammar reads, or, for a Go or a JS/TS
        file, or a Python file where the language runs on Rust, which the
        engine read ahead, its registration at its place in the walk."""
        go_slot = language == cs.SupportedLanguage.GO
        if not self._is_read_ahead(language):
            if self._parse_definitions(filepath, language, file_bytes, pre_parsed):
                self._parsed_files.append((filepath, language))
            return
        key = cached_relative_path(filepath, self.repo_path).as_posix()
        # The bytes the run read, whose md5 tells whether the engine read the
        # same (`_write_go_definition_rows`).
        file_bytes = _held_or_read(file_bytes, filepath, root=self.repo_path)
        digest = _md5_hex(file_bytes)
        # Its rows are the engine's (go_engine.py, js_ts_engine.py,
        # python_engine.py): what a Go
        # file's place writes here waits until the engine's are written, and
        # the facts gate keeps either's place in each list of what is queued
        # for after stage 6, where the engine's go.
        with (
            self._go_rows.holding(go_slot, key),
            self._go_facts.holding(self._go_pending, key),
        ):
            if go_slot:
                registered = self._register_go_slot(filepath, key, digest)
            elif language == cs.SupportedLanguage.PYTHON:
                registered = self._register_python_slot(filepath, key, file_bytes)
                if not registered:
                    self._python_unread.add(key)
            else:
                registered = self._register_js_ts_slot(filepath, key, language)
        if registered:
            self._parsed_files.append((filepath, language))
            self._note_slot_call_sites(filepath, language, key, file_bytes)
            self._remember_slot_route_source(filepath, key, digest, file_bytes)

    def _note_slot_call_sites(
        self,
        filepath: Path,
        language: cs.SupportedLanguage,
        key: str | None,
        file_bytes: bytes | None,
    ) -> None:
        """The call sites of a file the engine read ahead: pass 2, which notes
        every other file's as it parses it, never parsed this one."""
        if (
            language not in CALL_SITE_FINGERPRINT_LANGUAGES
            or key is None
            or file_bytes is None
        ):
            return
        if (root_node := self._parse_tree(filepath, language, file_bytes)) is not None:
            self._flow_call_sites_this_run[key] = extract_file_calls(
                root_node, language
            )

    def _remember_slot_route_source(
        self,
        filepath: Path,
        key: str | None,
        digest: str | None,
        file_bytes: bytes | None,
    ) -> None:
        """Hold the bytes a slotted file was folded from while EXPOSES
        capture is enabled, so a racing edit before the route scan cannot drop
        the re-parsed handler's routes (`_load_route_module_ast`)."""
        if (
            key is None
            or digest is None
            or file_bytes is None
            or not self.capture.rel_enabled(cs.RelationshipType.EXPOSES)
            or self._is_test_module(filepath)
        ):
            return
        self._slot_route_sources[key] = (digest, file_bytes)

    def _parse_definitions(
        self,
        filepath: Path,
        language: cs.SupportedLanguage,
        file_bytes: bytes | None,
        pre_parsed: tuple[Node, dict[str, list] | None] | None,
    ) -> bool:
        """Pass 2's definitions of a file, its tree kept in the AST cache;
        False where the parse failed."""
        result = self.factory.definition_processor.process_file(
            filepath,
            language,
            self.queries,
            self.factory.structure_processor.structural_elements,
            source_bytes=file_bytes,
            pre_parsed=pre_parsed,
        )
        if result is None:
            return False
        root_node, parsed_language = result
        self.ast_cache[filepath] = result
        if parsed_language in CALL_SITE_FINGERPRINT_LANGUAGES:
            key = cached_relative_path(filepath, self.repo_path).as_posix()
            self._flow_call_sites_this_run[key] = extract_file_calls(
                root_node, parsed_language
            )
        return True

    def _unread_ahead(self) -> set[str]:
        """The Go, JS/TS and Python files the run was to re-parse that the
        engine holds no read of from ahead of pass 2, by their path from the
        root: left alone, or reached by pass 2 with nothing to register, the
        engine wrote no rows for them."""
        return self._go_left_alone | self._js_ts_unread | self._python_unread

    def _register_go_slot(
        self, filepath: Path, key: str | None, digest: str | None
    ) -> bool:
        """Register a Go file at its place in pass 2 from what the engine read
        of it ahead (`_read_go_ahead`): its module under the name pass 2 gives
        it, and its definitions as pass 2 registers another language's
        (`go_engine.register_slot`), so the files after it name theirs
        around them. False for one the engine could not read, which its index
        names, as pass 2 parses nothing of a file it cannot read.

        The file is due for its rows, with `digest`, the md5 of the bytes the
        run read of it, before anything of it is registered: a run stopped in
        between, as by Ctrl+C, writes on its way out the rows of every file
        it registered a definition of (`_write_go_rows_on_the_way_out`), and
        a re-ingest's carry finds the runtime observations' ends there."""
        definitions = None if self._go_slots is None else self._go_slots.get(key or "")
        if definitions is None:
            self._go_left_alone.add(key or "")
            return False
        self._go_rows_files.append((filepath, digest))
        if self._go_read is not None:
            for name in self._go_read.go_cut_names([key or ""])[0]:
                warn_of_truncated_name(name, filepath)
        dp = self.factory.definition_processor
        module_qn = dp.file_module_qn(filepath)
        dp.module_qn_to_file_path[module_qn] = filepath
        if self._go_read is not None and self.capture.rel_enabled(
            cs.RelationshipType.DEFINES_CONSTANT
        ):
            # The rows gate releases these after the engine's Module node.
            constants = [
                DeclaredConstant(name, line, col, ty, value, None, doc)
                for name, line, col, ty, value, doc in self._go_read.go_constants(
                    key or ""
                )
            ]
            if constants:
                emit_constant_rows(
                    self._sink,
                    dp.pending_constant_types,
                    module_qn,
                    constants,
                    dp.module_file_props(filepath, cs.SupportedLanguage.GO),
                )
        with self.function_registry.in_language(cs.SupportedLanguage.GO):
            go_engine.register_slot(
                module_qn,
                key or "",
                definitions,
                go_engine.GoSlotRegistries(
                    registry=self.function_registry,
                    simple_names=self.simple_name_lookup,
                    locations=dp.function_locations,
                    class_owners=dp.class_owner_module,
                ),
            )
        return True

    def _read_go_ahead(
        self,
        walked: Sequence[tuple[Path, str]] | None,
        reparsed: Collection[str],
        committed: Mapping[str, str],
    ) -> None:
        """Read the run's Go files on the engine before pass 2, which reads
        none and registers each one the run re-parses from this read at its
        place in the walk (`_register_go_slot`). The fold at stage 6 takes the
        same read, so the run reads each Go file once. Nothing where `walked`
        is None, a run that re-parses no Go file. `committed` is the hash
        cache the run commits, by path from the root, which the engine's read
        of each file the run leaves alone is held against."""
        self._go_read = None
        self._go_read_rows = []
        self._go_slots = None
        self._go_committed = committed
        self._go_left_alone = set()
        if walked is None:
            return
        go_files = [
            key
            for path, key in walked
            if get_language_for_extension(path.suffix) == cs.SupportedLanguage.GO
            and self._route(path).tier == cs.FileTier.TREE_SITTER
        ]
        rows = [key for key in go_files if key in reparsed]
        self._go_read_rows = rows
        self._go_read = go_engine.go_read(
            self.repo_path,
            go_files,
            definition_props=bool(rows),
            rows_paths=rows,
            parameters=self._go_members(cs.RelationshipType.HAS_PARAMETER),
            fields=self._go_members(cs.RelationshipType.HAS_FIELD),
            constants=self._go_members(cs.RelationshipType.DEFINES_CONSTANT),
        )
        self._go_slots = go_engine.go_slot_definitions(self._go_read, rows)

    def _go_packages_read_apart(
        self, hashed: Mapping[str, bytes], held: Collection[str] | None = None
    ) -> set[str]:
        """The Go files the run re-parses in the folder of one the engine
        could not read ahead of pass 2 (`_read_go_ahead`), or read other bytes
        of than `hashed`, the bytes the run's own read takes of it (a sync's
        change scan, a re-ingest's source read), holds for it: a file's
        declarations place what the other files of its package hang off them
        (a method on a type of another file, the package's fold), so the
        package is left alone as one (`_leave_go_packages_read_apart_alone`),
        and so is every package of the run's that imports one left alone
        (`_with_go_importers`). With `held`, the files the graph holds, only
        the packages one of them is in. None on a run whose engine read no
        Go file ahead."""
        if self._go_slots is None or self._go_read is None:
            return set()
        rows = self._go_read_rows
        slots = self._go_slots
        read = go_engine.go_read_ahead_digests(self._go_read, rows)
        apart = {
            key
            for key in rows
            if slots.get(key) is None or read.get(key) != _md5_hex(hashed.get(key))
        }
        folders = {posixpath.dirname(key) for key in apart}
        if held is not None:
            folders &= {posixpath.dirname(key) for key in held}
        folders = self._with_go_importers(folders, hashed)
        return {key for key in rows if posixpath.dirname(key) in folders}

    def _with_go_importers(
        self, folders: set[str], hashed: Mapping[str, bytes]
    ) -> set[str]:
        """`folders`, the Go packages the run leaves alone, with each folder
        of a Go file it re-parses that imports one of them, until no more
        does. The index folds nothing of a package left alone, while the
        graph keeps what it held of it: a file of another package re-parsed
        now would lose the edges it holds into it, a call or a type it
        embeds or implements, which no edge the run captures puts back
        (#3988 review). Left alone, its package keeps them, and the next run
        re-parses it with the rest. The imports are those of `hashed`, the
        bytes the run re-parses, so a call an edit adds counts too."""
        if not folders:
            return folders
        parser = self.parsers.get(cs.SupportedLanguage.GO)
        if parser is None:
            return folders
        module_paths = self.factory.import_processor.go_module_paths
        imported: defaultdict[str, set[str]] = defaultdict(set)
        for key in self._go_read_rows:
            folder = posixpath.dirname(key)
            if folder in folders or (source := hashed.get(key)) is None:
                continue
            imported[folder].update(
                package
                for path in go_sources.import_paths(parser.parse(source).root_node)
                if (package := go_sources.resolve_go_import_path(module_paths, path))
                is not None
            )
        left = set(folders)
        more = left
        while more:
            # As the import map names a package: its folder from the root,
            # dotted.
            dotted = {
                folder.replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT) for folder in left
            }
            more = {
                folder
                for folder, packages in imported.items()
                if folder not in left and not packages.isdisjoint(dotted)
            }
            left |= more
        return left

    def _leave_go_packages_read_apart_alone(
        self, scan: _FileScan, reindexed_keys: list[str]
    ) -> list[str]:
        """Take the Go packages read apart ahead of pass 2 out of the run's
        re-parse (`_go_packages_read_apart`), before anything is captured or
        deleted, as the hash pass leaves a file it cannot read: each of their
        files keeps its subtree, the edges into it and the runtime
        observations on it, through the run's prune too (`_left_alone_at`),
        and its hash cache entry is the unreadable mark, so the next sync
        re-parses it as a known file. The run's stage 6 folds none of them,
        and marks what the run re-parsed beside them (`_hand_back_go_index`).
        Pass 2 parsed the bytes the hash pass read before the engine read Go;
        the engine's read is the run's only one now, and one apart from those
        bytes may lack what the graph holds. The re-indexed keys without
        them."""
        left = self._go_left_alone
        if not left:
            return reindexed_keys
        scan.changed_entries[:] = [
            entry for entry in scan.changed_entries if entry[1] not in left
        ]
        scan.unreadable_keys |= left
        scan.unreadable_count += len(left)
        for key in left:
            scan.new_hashes[key] = cs.HASH_CACHE_UNREADABLE
        logger.warning(ls.GO_ENGINE_LEFT_UNREAD.format(count=len(left)))
        return [key for key in reindexed_keys if key not in left]

    def _reingest_rows_then_trace_edges(
        self, captured_trace: list[CapturedTraceEdge], gone_paths: Collection[str]
    ) -> None:
        """End a re-ingest's re-parse, however it ended: Go's and JS/TS's
        rows, then the runtime observations it captured.

        A call stopped before the engine wrote those rows writes them now and
        keeps what else its re-parse wrote and queued; a no-op otherwise. The
        observations are carried whatever that raised, once, after a flush,
        so the static edges the carry may confirm are in the store (issue
        #2429): they live only in the graph, and the subtrees they hung on
        are gone already. What was raised is raised after them.
        """
        try:
            self._write_engine_rows_on_the_way_out()
        finally:
            self._carry_trace_edges_after_a_flush(captured_trace, gone_paths)

    def _carry_trace_edges_after_a_flush(
        self, captured: list[CapturedTraceEdge], gone_paths: Collection[str]
    ) -> None:
        """`_carry_trace_edges` once what is queued is in the store. Never
        raises: a store that refuses the flush is named in the warning the
        carry gives, and the observations come back by re-ingesting the
        trace."""
        if not captured:
            return
        try:
            self.ingestor.flush_all()
        except Exception as error:
            logger.warning(
                ls.TRACE_CARRY_FAILED.format(count=len(captured), error=error)
            )
            return
        self._carry_trace_edges(captured, gone_paths)

    def _reingest_go_walk(self, present: Collection[str]) -> list[tuple[Path, str]]:
        """The files a re-ingest on the engine reads Go's index from: the
        repository's walk, or, on a single file's updater, those the graph
        holds and those it re-parses (`_engine_walk`)."""
        walked = self._walked_files()
        if self._single_file is None:
            return walked
        held = {*(self._existing_module_paths() or ()), *present}
        return [entry for entry in walked if entry[1] in held]

    def _reingest_prepare_go_ahead(
        self,
        walked: list[tuple[Path, str]] | None,
        reparse: dict[str, Path],
        hashes: FileHashCache,
    ) -> tuple[list[tuple[Path, str]] | None, dict[str, Path]]:
        """Read Go files on the engine ahead of a re-ingest's write boundary
        and drop any Go package read apart (`_go_packages_read_apart`,
        `_pin_reingest_go_sources`), as a run leaves them alone
        (`_leave_go_packages_read_apart_alone`), so both `reingest_scope` and
        the single inbound/trace edge capture match what this call will
        rewrite. The re-ingest marks left-alone files for the next run
        (`_unread_ahead`)."""
        go_walked: list[tuple[Path, str]] | None = None
        if walked is not None:
            walked = _with_unwalked_engine_files(walked, reparse)
            go_walked = walked
        self._read_go_ahead(go_walked, reparse.keys(), hashes)
        self._go_left_alone = self._go_packages_read_apart(
            self._pin_reingest_go_sources(reparse)
        )
        left = self._go_left_alone
        if not left:
            return walked, reparse
        logger.warning(ls.GO_ENGINE_LEFT_UNREAD.format(count=len(left)))
        return walked, {key: path for key, path in reparse.items() if key not in left}

    def _route(self, filepath: Path) -> FileRoute:
        """The tier `filepath` is indexed by, and the grammar that reads it.

        The one place that decides how a file is indexed; everything that
        asks reads it from here. The first tier that claims the file takes
        it: libclang when its frontend emitted the file, then a loaded
        tree-sitter grammar, a dependency manifest, a notebook, the ast-grep
        tier and the document tier. A file none claims keeps its File node
        alone.

        A `.pyi` stub whose implementation is indexed has no grammar: it
        shares that module's qn, and parsing it would claim or twin the
        Module (issue #2445).
        """
        extension = parser_extension(filepath)
        spec = get_language_spec(extension)
        language = (
            spec.language
            if spec is not None
            and isinstance(spec.language, cs.SupportedLanguage)
            and spec.language in self.parsers
            and not python_stub_has_implementation(
                filepath,
                self.repo_path,
                exclude_paths=self.exclude_paths,
                unignore_paths=self.unignore_paths,
            )
            else None
        )
        if (
            self._cpp_frontend_covered
            and cached_relative_path(filepath, self.repo_path).as_posix()
            in self._cpp_frontend_covered
        ):
            return FileRoute(cs.FileTier.CPP_FRONTEND, language)
        if language is not None:
            return FileRoute(cs.FileTier.TREE_SITTER, language)
        if (
            self._is_dependency_file(filepath.name, filepath)
            and filepath.name.lower() not in cs.JVM_BUILD_SCRIPTS
        ):
            return FileRoute(cs.FileTier.MANIFEST)
        if is_notebook_path(filepath):
            return FileRoute(cs.FileTier.NOTEBOOK)
        if self.ast_grep_tier.handles(extension):
            return FileRoute(cs.FileTier.AST_GREP)
        if self.document_tier.handles(filepath.suffix):
            return FileRoute(cs.FileTier.DOCUMENT)
        return FileRoute(cs.FileTier.NONE)

    def _tree_sitter_language(self, filepath: Path) -> cs.SupportedLanguage | None:
        """The loaded grammar that reads `filepath` from disk, as `_route`
        decides it: the pre-parse, the interface fingerprint and the flow
        functions read a file's tree with it. A file libclang emitted keeps
        its grammar here, as those readers always had it."""
        return self._route(filepath).language

    def process_with_secondary_tier(self, filepath: Path) -> bool:
        """Parse a file with the non-tree-sitter tier `_route` sends it to.

        Shared with the file watcher, which re-parses one changed file and
        would otherwise handle only tree-sitter languages: it deletes a
        file's Module (and everything hanging off it) before re-parsing, so
        a tier it does not know about loses its symbols entirely rather than
        merely going stale (issue #1427).

        Returns True when a tier took the file.
        """
        structural_elements = self.factory.structure_processor.structural_elements
        match self._route(filepath).tier:
            case cs.FileTier.AST_GREP:
                self.ast_grep_tier.process_file(filepath, structural_elements)
                return True
            case cs.FileTier.DOCUMENT:
                self.document_tier.process_file(filepath, structural_elements)
                return True
        # A file no tier took still gets its File node; the ast-grep tier
        # counts the ones it only skipped for lack of its extra, and a
        # tree-sitter language's file counts when its grammar is missing.
        self.ast_grep_tier.note_unparsed(parser_extension(filepath))
        self._note_missing_grammar(filepath)
        return False

    def _note_missing_grammar(self, filepath: Path) -> None:
        # A file no tier took is a bare File node; count it when its
        # language is one a grammar would have parsed (issue #2905).
        lang_config = get_language_spec(parser_extension(filepath))
        if (
            lang_config is not None
            and isinstance(lang_config.language, cs.SupportedLanguage)
            and lang_config.language not in self.parsers
        ):
            self._missing_grammar_files[lang_config.language] += 1

    def _warn_missing_grammars(self) -> None:
        if not self._missing_grammar_files:
            return
        logger.warning(
            '{count} file(s) ({languages}) were indexed as plain File nodes, with no modules, functions, classes or imports: their tree-sitter grammars are not installed. Install them, e.g. pip install "code-graph-rag[treesitter-full]", then sync again.'.format(
                count=self._missing_grammar_files.total(),
                languages=cs.HEALTH_CHECK_GRAMMARS_LIST_SEPARATOR.join(
                    f"{language}: {count}"
                    for language, count in sorted(self._missing_grammar_files.items())
                ),
            )
        )

    def _process_notebook(self, filepath: Path, file_bytes: bytes | None) -> None:
        """Parse a Python notebook's code cells as the module they make.

        Registered with the call pass like any parsed file, so its imports and
        calls become edges; a notebook in another language, or one that does
        not read as nbformat 4, keeps only its `File` node (issue #2480).
        """
        if cs.SupportedLanguage.PYTHON not in self.parsers:
            return
        if self._register_notebook_slot(filepath, file_bytes):
            self._parsed_files.append((filepath, cs.SupportedLanguage.PYTHON))
            return
        data = (
            _read_bytes(filepath, root=self.repo_path)
            if file_bytes is None
            else file_bytes
        )
        # Read already, on a run whose module-name plan had to know whether
        # it claims a module (`_notebook_claims_module`).
        read = self._notebooks_read.pop(filepath, None)
        notebook = (
            read[1] if read is not None and read[0] == data else read_notebook(data)
        )
        rel = cached_relative_path(filepath, self.repo_path).as_posix()
        if isinstance(notebook, NotebookSkipped):
            if notebook.reason == cs.NotebookSkip.NOT_PYTHON:
                logger.debug(
                    "{path}: the notebook's kernel language is {language!r}, not Python; its cells are not indexed",
                    path=rel,
                    language=notebook.language,
                )
            else:
                logger.warning(
                    "{path}: {reason}; its cells are not indexed",
                    path=rel,
                    reason=notebook.reason,
                )
            return
        if self._is_read_ahead(cs.SupportedLanguage.PYTHON):
            self._python_unread.add(rel)
            return
        result = self.factory.definition_processor.process_file(
            filepath,
            cs.SupportedLanguage.PYTHON,
            self.queries,
            self.factory.structure_processor.structural_elements,
            source_bytes=notebook.source,
        )
        if result:
            self.ast_cache[filepath] = result
            self._parsed_files.append((filepath, cs.SupportedLanguage.PYTHON))
            logger.debug(
                "Indexed {cells} code cells of notebook {path}",
                path=rel,
                cells=len(notebook.cells),
            )

    def _register_notebook_slot(self, filepath: Path, file_bytes: bytes | None) -> bool:
        """`_register_python_slot` of a notebook the engine read ahead as
        Python; False for one it found none in, which pass 2's reader says
        why of, and where pass 2 parses them."""
        if not self._is_read_ahead(cs.SupportedLanguage.PYTHON):
            return False
        key = cached_relative_path(filepath, self.repo_path).as_posix()
        with self._go_facts.holding(self._go_pending, key):
            return self._register_python_slot(
                filepath, key, _held_or_read(file_bytes, filepath)
            )

    def _ast_for(self, file_path: Path) -> Node | None:
        """The cached AST root for a file, or None when it is not cached."""
        entry = self.ast_cache.load(file_path)
        return entry[0] if entry else None

    def _load_ast_from_disk(
        self, file_path: Path
    ) -> tuple[Node, cs.SupportedLanguage] | None:
        """Re-parse a file the AST cache evicted, for BoundedASTCache.

        Evicted files carry stale captures (nodes from the discarded tree),
        so those are dropped: downstream recomputes them from the fresh tree.
        """
        if is_notebook_path(file_path):
            return self._load_notebook_ast(file_path)
        language = get_language_for_extension(parser_extension(file_path))
        if language is None or language not in self.parsers:
            return None
        parser = self.queries[language].get(cs.KEY_PARSER)
        if parser is None:
            return None
        try:
            file_bytes = self._python_sources.get(file_path)
            if file_bytes is None:
                file_bytes = _read_regular_bytes(file_path, root=self.repo_path)
            overlay_key = cached_relative_path(file_path, self.repo_path).as_posix()
            file_bytes = self._delombok_overlay.get(overlay_key, file_bytes)
        except OSError as e:
            logger.error(ls.AST_RELOAD_FAILED, path=file_path, error=e)
            return None
        # Transcoded exactly as the first parse was, or a declared-encoding
        # file's call pass would see names its definitions do not carry.
        self.factory._func_class_captures_cache.pop(file_path, None)
        if (header := self._c_header_root(file_path, language, file_bytes)) is not None:
            return header, cs.SupportedLanguage.C
        parsed = grammar_bytes(file_bytes, language, file_path)
        root_node = parse_with_preproc_recovery(parser, parsed, language).root_node
        if language == cs.SupportedLanguage.SQL:
            # The reload is the tree the call pass now walks, so its DDL must
            # come from these bytes, not the first parse's (issue #3181).
            self.factory.definition_processor.keep_sql_source(
                file_path, root_node, parsed
            )
        return (root_node, language)

    def _load_notebook_ast(
        self, file_path: Path
    ) -> tuple[Node, cs.SupportedLanguage] | None:
        """Re-parse an evicted notebook from the Python source it was parsed as."""
        language_queries = self.queries.get(cs.SupportedLanguage.PYTHON)
        parser = language_queries.get(cs.KEY_PARSER) if language_queries else None
        if parser is None:
            return None
        try:
            file_bytes = self._python_sources.get(file_path)
            notebook = read_notebook(
                read_checkout_bytes(
                    self.repo_path, file_path, allow_in_root_symlinks=True
                )
                if file_bytes is None
                else file_bytes
            )
        except OSError as e:
            logger.error(ls.AST_RELOAD_FAILED, path=file_path, error=e)
            return None
        if isinstance(notebook, NotebookSkipped):
            return None
        root_node = parse_with_preproc_recovery(
            parser, notebook.source, cs.SupportedLanguage.PYTHON
        ).root_node
        self.factory._func_class_captures_cache.pop(file_path, None)
        return (root_node, cs.SupportedLanguage.PYTHON)

    def _process_function_calls(self, only: Collection[Path] | None = None) -> None:
        # `only` scopes the pass to a re-ingested subset (issue #1524); every
        # other file keeps the edges it already has.
        self.factory.call_processor.reset_pointer_calls()
        self.factory.call_processor.failed_call_files.clear()
        captures_cache = self.factory._func_class_captures_cache
        # Iterate every file parsed this run, not the bounded AST cache: on a
        # large repo the cache evicts most files, and iterating it drops their
        # calls (a whole module ends up with zero CALLS edges).
        files = (
            self._parsed_files
            if only is None
            else [(fp, lang) for fp, lang in self._parsed_files if fp in only]
        )
        self._flow_reparsed_files = list(files)
        self._prepare_message_plan()
        go_on_the_engine = self._go_calls_on_the_engine()
        self._run_js_ts_calls_on_the_engine(files)
        rust_only = cs.RUST_ONLY_LANGUAGES
        if self._run_python_calls_on_the_engine(files):
            rust_only |= {cs.SupportedLanguage.PYTHON}
        self._run_call_prepasses(files, rust_only)
        # A field use may precede its class.
        self.factory.call_processor.finalize_callable_field_bindings()
        total_call_files = len(files)
        processed_call_files = 0
        self._emit_progress(
            IndexingPhase.RESOLVING_CALLS,
            files_processed=0,
            files_total=total_call_files,
        )
        for file_path, language in files:
            if go_on_the_engine is not None and language == cs.SupportedLanguage.GO:
                go_on_the_engine.append(file_path)
                continue
            if language in rust_only:
                captures_cache.pop(file_path, None)
                self.ast_cache.release_nodes(file_path)
                processed_call_files += 1
                continue
            root_node = self._ast_for(file_path)
            if root_node is None:
                processed_call_files += 1
                self._emit_progress(
                    IndexingPhase.RESOLVING_CALLS,
                    files_processed=processed_call_files,
                    files_total=total_call_files,
                )
                continue
            # Issue #1837: there is deliberately no capture-based skip here.
            # The old one ("no calls and no functions, so nothing to walk")
            # was unsound in both directions. A MODULE-LEVEL reference -- a
            # dispatch table holding an imported handler, a bare
            # `x = handler`, a JSX element -- is a real CALLS edge that lives
            # under no capture kind at all, and process_calls_in_file runs
            # those passes ahead of its own no-calls early return precisely
            # so such a file is covered. A captured class is positive
            # evidence of work too: the Python decorator pass takes class
            # nodes as its targets.
            #
            # An all-absent entry IS possible on this branch: the populator
            # writes {} whenever the query RAN, to keep the cache honest
            # about a file that now parses to nothing (#1794). So the
            # narrowed guard is not unreachable-and-therefore-harmless, as
            # the #1837 reasoning had it on a tree without that change -- it
            # is unsound. An all-absent entry is precisely the module-level
            # reference case: a file whose only CALLS edge lives under no
            # capture kind. Measured by reinstating it: the guard fires on
            # 19 files and reddens test_a_module_level_reference_survives_
            # the_re_parse, test_class_only_file_still_emits_its_module_
            # level_call and test_every_parsed_file_reaches_the_call_walk.
            # Do not re-add it.
            #
            # Uncached files were always walked, so the walk is now uniform.
            self._record_call_site_fingerprint(file_path, root_node, language)
            if self._message_plan:
                self.factory.call_processor.select_messages(
                    self._message_plan, file_path
                )
            self.factory.call_processor.process_calls_in_file(
                file_path,
                root_node,
                language,
                self.queries,
                func_class_captures_cache=captures_cache,
            )
            # This was the last pass over the file, and its nodes take more
            # than its tree. The tree stays: another file's types may read it.
            captures_cache.pop(file_path, None)
            self.ast_cache.release_nodes(file_path)
            processed_call_files += 1
            self._emit_progress(
                IndexingPhase.RESOLVING_CALLS,
                files_processed=processed_call_files,
                files_total=total_call_files,
            )
        if go_on_the_engine is not None:
            self._run_go_calls_on_the_engine(go_on_the_engine)
        # Whichever engine walked them: a file the Rust engine walks sends no
        # event of its own.
        self._emit_progress(
            IndexingPhase.RESOLVING_CALLS,
            files_processed=total_call_files,
            files_total=total_call_files,
        )
        self.factory.call_processor.finalize_callable_param_flow()
        self.factory.call_processor.finalize_flow()
        self.factory.call_processor.finalize_dispatch()
        self._save_pointer_partners()

    def _run_call_prepasses(
        self,
        files: list[tuple[Path, cs.SupportedLanguage]],
        on_the_engine: Collection[cs.SupportedLanguage],
    ) -> None:
        for file_path, language in files:
            # The engine makes what these gather for the files it walks.
            if language in on_the_engine:
                continue
            root_node = self._ast_for(file_path)
            if root_node is None:
                continue
            # These pre-passes resolve calls too, as their file's language
            # (issue #3954).
            with self.function_registry.in_language(language):
                self.factory.call_processor.collect_callable_field_bindings(
                    file_path,
                    root_node,
                    language,
                    table_reader=(
                        TableReader(
                            self.repo_path,
                            file_path,
                            self.parsers[language],
                            self._reingest_ignored,
                        )
                        if language
                        in (cs.SupportedLanguage.C, cs.SupportedLanguage.CPP)
                        else None
                    ),
                )

    def _record_call_site_fingerprint(
        self, file_path: Path, root_node: Node, language: cs.SupportedLanguage
    ) -> None:
        if language not in CALL_SITE_FINGERPRINT_LANGUAGES:
            return
        key = cached_relative_path(file_path, self.repo_path).as_posix()
        if key not in self._flow_call_sites_this_run:
            self._flow_call_sites_this_run[key] = extract_file_calls(
                root_node, language
            )

    # --- Scoped re-ingest (issue #1524) --------------------------------------

    def _go_calls_on_the_engine(self) -> list[Path] | None:
        """An empty list to gather the run's Go files in when the Rust engine
        walks their calls (go_engine.py). None on a single-file run that
        indexed none."""
        return None if self._go_engine_calls is None else []

    def _io_group_on(self) -> bool:
        """Whether the run captures any relationship of the I/O group."""
        return bool(
            self.capture.enabled_rels & cs.CAPTURE_GROUP_RELS[cs.CaptureGroup.IO]
        )

    def _engine_walk(
        self, eligible_files: list[tuple[Path, str]], reparses: bool
    ) -> list[tuple[Path, str]] | None:
        """The files the engine reads a run's index of Go, or of JS/TS, from,
        and names its modules by: the run's walk. `reparses` says whether the
        run re-parses a file of that language.

        A single-file run walks its target alone, while what its calls and
        its types name is in the files the graph holds: those are read beside
        it, and no other of the disk's, whose definitions no node stands for
        yet. A target the graph does not hold claims its module after them,
        as its own naming does (`file_module_qn`). None where the run
        re-parses no such file, as nothing of the index is written then.
        """
        if self._single_file is None:
            return eligible_files
        if not reparses:
            return None
        held = self._existing_module_paths()
        if held is None:
            # Placed without the graph's files, a Go method would hang off its
            # own file's module and a call or an import would name nothing,
            # and the next sync would skip the file.
            raise RuntimeError(ls.REINGEST_MODULE_PATHS_UNKNOWN)
        beside = [(path, key) for path, key in self._walked_files() if key in held]
        walked = {key for _path, key in beside}
        return beside + [entry for entry in eligible_files if entry[1] not in walked]

    def _go_siblings(
        self, keys: Iterable[str], eligible_by_key: Mapping[str, Path]
    ) -> list[str]:
        """The walked Go files beside a Go file at `keys`, which re-parse
        with it as its dependents: those a sync finds changed, added or
        deleted, or those a re-ingest re-parses or deletes, by the engine's
        same-folder rule (go_engine.py)."""
        return go_engine.go_package_siblings(keys, eligible_by_key)

    def _string_calls(self) -> go_engine.StringCallNames | None:
        """The dispatchers the project's `.cgr.toml` declares, with what
        their strings can name, for the engine's call passes."""
        return go_engine.string_call_names(
            load_string_call_specs(self.repo_path),
            self.function_registry,
            self.simple_name_lookup,
        )

    def _run_js_ts_calls_on_the_engine(
        self, files: Iterable[tuple[Path, cs.SupportedLanguage]]
    ) -> None:
        """Stage 7 for the JS/TS files of `files` on the Rust engine, as Go's
        (`_run_go_calls_on_the_engine`); nothing on a run that touches
        none."""
        held, self._js_ts_engine_calls = self._js_ts_engine_calls, None
        if held is None or self.js_ts_engine_files is None:
            return
        walked = {
            cached_relative_path(path, self.repo_path).as_posix(): path
            for path, language in files
            if language in cs.JS_TS_LANGUAGES
        }
        # A run that re-parses every file starts empty, and a pass that raises
        # leaves the next one nothing of what it read.
        before = None if self._is_full_build else self._js_ts_flows
        self._js_ts_flows = None
        imports = self.factory.import_processor
        io = self._io_group_on()
        asked = [read for read in self.js_ts_engine_files if read.path in walked]
        writer = js_ts_engine.CallWriter(imports.unresolved_references, self._sink)
        # With what the I/O group's walks read of each file, which wait for
        # the rows of all of them.
        listed: dict[str, JsTsFileEdges] = {}

        def written(module_qn: str, edges: JsTsFileEdges) -> None:
            writer.write(module_qn, edges)
            if io:
                listed[module_qn] = edges._replace(rows=[])

        followed = js_ts_engine.js_ts_file_edges(
            held,
            [read.module_qn for read in asked],
            written,
            imports.ts_bindings.calls(),
            self._string_calls(),
            before,
            io,
        )
        self._js_ts_flows = followed.flows
        writer.finish(followed)
        if io:
            self._walk_io_on_the_engine(
                EngineIoFile(
                    key=read.path,
                    path=walked[read.path],
                    language=read.language,
                    module_qn=read.module_qn,
                    callers=edges.callers,
                    digest=edges.digest,
                )
                for read in asked
                if (edges := listed.get(read.module_qn)) is not None
            )

    def _run_python_calls_on_the_engine(
        self, files: Iterable[tuple[Path, cs.SupportedLanguage]]
    ) -> bool:
        """Stage 7 for the Python files of `files` on the Rust engine, as
        JS/TS's (`_run_js_ts_calls_on_the_engine`), and whether it ran there:
        where the engine read the run's Python files
        (`_python_read_by_engine`). Nothing on a run that touches no Python
        file."""
        parts = self.python_engine_index if self._python_read_by_engine else None
        if parts is None:
            return False
        # A run that re-parses every file starts empty, and a pass that raises
        # leaves the next one nothing of what it read.
        before = None if self._is_full_build else self._python_flows
        self._python_flows = None
        walked = {
            cached_relative_path(path, self.repo_path).as_posix(): path
            for path, language in files
            if language == cs.SupportedLanguage.PYTHON
        }
        processor = self.factory.call_processor
        facts = processor.python_call_facts()
        asked = {file.module_qn: file for file in parts.files if file.path in walked}
        writer = python_engine.CallWriter(
            self.factory.import_processor.unresolved_references, self._sink
        )
        io = self._io_group_on()
        # The callers the I/O group's walks read, which wait for the rows of
        # every file, as JS/TS's do.
        listed: dict[str, Sequence[SpanCaller]] = {}

        def written(module_qn: str, calls: PythonFileCalls | None) -> None:
            writer.write(module_qn, calls)
            if calls is not None:
                processor.take_engine_calls(walked[asked[module_qn].path], calls)
                listed[module_qn] = calls.callers

        inherited = self.factory.definition_processor.class_inheritance
        language_of = self.function_registry.language_of
        rows, self._python_flows = python_engine.python_file_edges(
            parts.linked,
            {
                class_qn: bases
                for class_qn, bases in inherited.items()
                if language_of(class_qn) != cs.SupportedLanguage.PYTHON
            },
            {module_qn: facts.get(file.path, {}) for module_qn, file in asked.items()},
            written,
            self._string_calls(),
            before,
            io,
        )
        writer.finish(rows)
        self._mark_unreadable_for_retry([asked[name].path for name in writer.unread])
        if io:
            self._walk_io_on_the_engine(
                EngineIoFile(
                    key=asked[module_qn].path,
                    path=walked[asked[module_qn].path],
                    language=cs.SupportedLanguage.PYTHON,
                    module_qn=module_qn,
                    callers=callers,
                    digest=asked[module_qn].digest,
                )
                for module_qn, callers in listed.items()
            )
        return True

    def _run_go_calls_on_the_engine(self, paths: list[Path]) -> None:
        """Stage 7 for Go on the Rust engine, its rows written and its
        unresolved names recorded in place of Python's call pass."""
        held, self._go_engine_calls = self._go_engine_calls, None
        if held is None:
            return
        dp = self.factory.definition_processor
        by_key = {
            cached_relative_path(path, self.repo_path).as_posix(): path
            for path in paths
        }
        io = self._io_group_on()
        found = go_engine.go_calls(
            held,
            list(by_key),
            go_engine.GoCallFacts(
                call_sites=dp.go_call_sites,
                external_sites=dp.go_external_sites,
                checked_files=dp.go_checked_files,
            ),
            io=io,
            strings=self._string_calls(),
        )
        go_engine.hand_back_calls(
            found, self.factory.import_processor.unresolved_references, self._sink
        )
        self._mark_unreadable_for_retry(found.unreadable)
        # Read again as other bytes than its index was read from, a file's
        # calls are no edges of the graph's: the engine kept neither its rows
        # nor what it passes the callable flow, and the next run reads it
        # again.
        self._note_go_reads_apart(found.apart)
        if io:
            self._walk_io_on_the_engine(
                EngineIoFile(
                    key=file.path,
                    path=by_key.get(file.path),
                    language=cs.SupportedLanguage.GO,
                    module_qn=file.module_qn,
                    callers=file.callers,
                    digest=file.digest,
                )
                for file in found.files
            )

    def _walk_io_on_the_engine(self, files: Iterable[EngineIoFile]) -> None:
        """The I/O group's walks over the files whose calls the Rust engine
        walked: each caller it listed, in the file's tree, with what it says
        of the caller (engine_io_view.py). Pass 2 parsed none of them, so the
        tree is read from disk here, and taken only from the bytes the
        engine's call pass read: a file read apart from those, one that
        cannot be read, and one whose tree holds no node for a caller the
        engine listed are left without their I/O edges, and the next run
        reads them again."""
        call_processor = self.factory.call_processor
        retry: list[str] = []
        for file in files:
            if not file.callers:
                continue
            path = file.path
            root_node = (
                None
                if path is None
                else self._engine_tree(path, file.language, file.digest)
            )
            if path is None or root_node is None:
                retry.append(file.key)
                continue
            if self._message_plan:
                call_processor.select_messages(self._message_plan, path)
            if call_processor.walk_engine_callers(
                path, root_node, file.module_qn, file.language, file.callers
            ):
                retry.append(file.key)
        self._mark_unreadable_for_retry(retry)

    def _engine_tree(
        self, path: Path, language: cs.SupportedLanguage, digest: str | None
    ) -> Node | None:
        """The tree of the file at `path`, read as `language` from disk, when
        its bytes are those the engine read, whose md5 is `digest`; None when
        they are not, or cannot be read or parsed."""
        file_bytes = _read_bytes_or_none(path, root=self.repo_path)
        if file_bytes is None or digest is None or _md5_hex(file_bytes) != digest:
            return None
        return self._parse_tree(path, language, file_bytes)

    def _parse_tree(
        self, path: Path, language: cs.SupportedLanguage, file_bytes: bytes
    ) -> Node | None:
        """`file_bytes` parsed as `language`, transcoded as a file's first
        parse is, or a notebook's code laid out as it is; None without its
        grammar, and for a notebook without Python code."""
        language_queries = self.queries.get(language)
        parser = language_queries.get(cs.KEY_PARSER) if language_queries else None
        if parser is None:
            return None
        if is_notebook_path(path):
            notebook = read_notebook(file_bytes)
            if isinstance(notebook, NotebookSkipped):
                return None
            parsed = notebook.source
        else:
            parsed = grammar_bytes(file_bytes, language, path)
        return parse_with_preproc_recovery(parser, parsed, language).root_node

    def _mark_unreadable_for_retry(self, keys: Sequence[str]) -> None:
        """Mark files a stage after the hash pass could not read in the hash
        cache the run publishes: their rows are missing, and their unchanged
        hash would let the next sync skip them for good (CodeRabbit, PR
        #3950). A file gone at that stage is marked too: back with the same
        bytes, its hash would say it is unchanged, while gone for good it is
        still deleted, as the next sync reconciles the cache's names whatever
        their hashes hold. A re-ingest publishes its cache apart, and marks
        the files kept here there (`_reingest_update_hashes`, PR #3959
        review)."""
        if self._mark_for_retry(keys):
            logger.warning(ls.INCREMENTAL_UNREADABLE_RETRY, count=len(keys))

    def _mark_for_retry(self, keys: Sequence[str]) -> bool:
        """Mark `keys` in the hash cache the run publishes, and for the one a
        re-ingest publishes (`_reingest_update_hashes`): whether the run's
        cache now holds them."""
        if not keys:
            return False
        self._unreadable_for_retry.update(keys)
        if self._pending_hash_cache is None:
            return False
        _cache_path, new_hashes = self._pending_hash_cache
        for key in keys:
            new_hashes[key] = cs.HASH_CACHE_UNREADABLE
        return True

    def _mark_run_go_types_degraded_for_retry(self) -> None:
        """Once pass 2 has stashed the cache the run publishes, which holds
        every walked file: a module the type check did not finish has its
        files read again by the next run, and the record keeps each module
        the check did not cover until a run does. A run that stashed no
        cache (one that found the graph in sync) ran no type check to mark
        for."""
        self._record_go_types_owed()
        if self._pending_hash_cache is not None:
            self._mark_go_types_degraded_for_retry(self._pending_hash_cache[1])

    def _mark_go_types_degraded_for_retry(self, keys: Iterable[str]) -> None:
        """Mark, of `keys`, the Go files of each module whose type check did
        not finish this run or re-ingest (a timeout, a crash, a helper the
        kernel killed for memory) for the next run to read again, and warn.

        The heuristics answered for those modules: their IMPLEMENTS and
        OVERRIDES carry the name-and-arity guess, and the calls of the files
        the run re-parsed the name trie's. A later run whose type check
        finishes cannot undo that where it leaves a file alone: a pair it
        proves only adds to the edge the guess wrote, which keeps its
        heuristic label, a guess it rejects stays, and so do the calls. The
        graph stayed so until an edit happened to touch each file.

        When the owed-debt record failed to save (`_go_types_owed.stale`),
        any remaining unsaved owed modules (including unchecked ones) are
        also marked for retry in the hash cache before it is published, so
        the next run rereads them even if the process exits without saving
        the debt file."""
        files = self._go_files_of_modules(self._go_types_degraded, keys)
        if files:
            logger.warning(
                ls.GO_FRONTEND_DEGRADED_RETRY.format(
                    modules=", ".join(self._go_types_degraded), count=len(files)
                )
            )
            self._mark_for_retry(files)
        if self._go_types_owed.stale and (
            unsaved := self._go_types_owed.owed.modules
            - frozenset(self._go_types_degraded)
            - self._go_types_checked
        ):
            self._mark_for_retry(self._go_files_of_modules(unsaved, keys))

    def _go_files_of_modules(
        self, modules: Collection[str], keys: Iterable[str]
    ) -> list[str]:
        """Of `keys`, the Go files whose module is one of `modules`."""
        if not modules:
            return []
        wanted = frozenset(modules)
        return sorted(
            key
            for key, module in self._go_modules_by_file(keys).items()
            if module in wanted
        )

    def _go_modules_by_file(self, keys: Iterable[str]) -> dict[str, str]:
        """Each Go file of `keys` and its module, the nearest `go.mod` as the
        interface link finds it, spelled as the type checker's facts spell
        the module; a file in no module is left out."""
        roots: dict[str, str | None] = {}
        modules: dict[str, str] = {}
        for key in keys:
            if not key.endswith(cs.EXT_GO):
                continue
            parent = PurePosixPath(key).parent.as_posix()
            if (
                module := go_sources.module_root(self.repo_path, parent, roots)
            ) is not None:
                modules[key] = module
        return modules

    def _read_go_types_owed(self) -> None:
        """Read the record of the Go modules still owed a type check
        (go_types_owed.py), for this run or re-ingest to add the modules its
        own check does not cover, and for a run to clear those it checks."""
        self._go_types_owed = GoTypesOwedState.read(self._go_types_owed_path)
        self._go_types_ran = False
        self._go_types_checked = frozenset()
        self._go_types_unread = frozenset()
        self._go_types_module_roots = None

    @property
    def _go_types_owed_path(self) -> Path:
        return self.state_dir / cs.GO_TYPES_OWED_STATE

    def _go_types_roots(self) -> frozenset[str]:
        """The module roots the type checker covers, from its own module
        discovery: a nearest `go.mod` it leaves out (one under a folder the
        walk ignores) is a module no run checks, and a debt recorded for it
        would never be paid."""
        if self._go_types_module_roots is None:
            self._go_types_module_roots = go_module_roots(self.repo_path)
        return self._go_types_module_roots

    def _record_go_types_owed(self) -> None:
        """Add to the record each module this run's or re-ingest's type
        check did not cover, as soon as the run knows them: written before
        the hash cache that marks them is published, they stay owed when the
        publish fails or the run stops short of its commit.

        A module whose check did not finish is owed a retry. A run with no
        type check at all, for a cause the runs after it meet too (a build
        that failed, a lock that cannot be made), leaves each module unchecked:
        its links are the heuristics', and the build working again changes
        nothing the parser fingerprint holds, so they would stay until an
        edit touched each file. It only adds, so a module its discovery
        cannot read keeps the debt the record holds for it."""
        unchecked: frozenset[str] = frozenset()
        if self._go_types_ran and not (
            self._go_types_degraded
            or self.factory.definition_processor.go_analysed_roots
        ):
            unchecked = self._go_types_roots()
        owed = self._go_types_owed
        owed.write(
            self._go_types_owed_path,
            owed.owed.owing(self._go_types_degraded, unchecked),
        )

    def _go_types_owed_reconciled(self, keys: Iterable[str]) -> GoTypesOwed:
        """The record with each module whose `go.mod` is removed (the module
        deleted, moved away, or folded into the one around it) passed to
        the modules that now hold Go files of `keys` under its folder, as
        the debt it was, or settled when none do; written at once, as it
        loses no debt. A holder whose own `go.mod` cannot be read yet takes
        the debt too.

        No run checks such a module again, so its debt was never paid, and
        a retry refused every later sync the in-sync check. Its files, where
        some are left, are another module's now, which owes their check. A
        module the type checker's discovery leaves out only for a `go.mod`
        it cannot read is still there (`_go_manifest_removed`), and stays
        owed until that reads again and a run checks it."""
        state = self._go_types_owed
        roots = self._go_types_roots()
        gone = frozenset(
            root
            for root in state.owed.modules - roots
            if _go_manifest_removed(self.repo_path, root)
        )
        if not gone:
            return state.owed
        # By the discovery's folder rule, not by `roots`: a holder it leaves
        # out only for a go.mod it cannot read is still a module a run will
        # check once that reads (as `_go_manifest_removed` keeps its own
        # debt), while one in a folder it passes over for its name never is,
        # and would owe for good.
        held = [
            (key, module)
            for key, module in self._go_modules_by_file(keys).items()
            if go_sources.module_folder_kept(PurePosixPath(module))
        ]
        state.write(
            self._go_types_owed_path,
            state.owed.paid(gone).owing(
                _go_heirs(held, state.owed.retry & gone),
                _go_heirs(held, state.owed.unchecked & gone),
            ),
        )
        return state.owed

    def _settle_go_types_owed(self) -> None:
        """Clear from the record the modules this run checked and read again
        (`_queue_go_files_owed_a_check`), once the graph holds what it read,
        whether or not the hash cache published.

        A module with a Go file the run could not read, at the hash pass or
        a later stage, is owed a retry instead: the unreadable mark the run
        gives that file reaches the next run only if the cache publishes,
        and its unchanged hash would otherwise read as in sync."""
        checked, self._go_types_checked = self._go_types_checked, frozenset()
        unread = checked & (
            self._go_types_unread
            | frozenset(self._go_modules_by_file(self._unreadable_for_retry).values())
        )
        self._go_types_unread = frozenset()
        owed = self._go_types_owed
        owed.write(self._go_types_owed_path, owed.owed.paid(checked).owing(unread, ()))

    def _go_types_checker_enabled(self) -> bool:
        """Whether the Go type checker is enabled by setting and its toolchain
        is available, independent of whether module discovery could read any
        `go.mod`."""
        if settings.GO_FRONTEND == cs.GoFrontend.TREESITTER:
            return False
        frontend = FRONTENDS.get(cs.SupportedLanguage.GO)
        return frontend is not None and frontend.available()

    def _queue_go_files_owed_a_check(
        self, scan: _FileScan, eligible_files: list[tuple[Path, str]]
    ) -> None:
        """Queue, as changed, the Go files of each module the record owes a
        check that this run's type check covers, and hold the modules for
        the commit to clear. Nothing else need read them: the marks an
        earlier run left for them may be gone from the hash cache.

        A run with no Go facts because the type checker is off by its setting
        or unavailable for want of a toolchain settles every debt without
        reading: no run pays one while that lasts, so keeping it would cost
        every sync its in-sync check, and turning the checker back on changes
        the parser fingerprint, which reads every file again. When the checker
        is on and available but discovery found no readable `go.mod`, only
        modules whose `go.mod` is confirmed removed are reconciled; a module
        whose manifest is still on disk stays owed."""
        owed = self._go_types_owed.owed.modules
        if self._single_file is not None or not owed:
            return
        if not self._go_types_ran:
            if not self._go_types_checker_enabled():
                self._go_types_checked = owed
                return
            paths = {key: path for path, key in eligible_files}
            self._go_types_owed_reconciled(paths)
            return
        paths = {key: path for path, key in eligible_files}
        owed = self._go_types_owed_reconciled(paths).modules
        due = owed & self.factory.definition_processor.go_analysed_roots
        self._go_types_checked = due
        if not due:
            return
        modules = {
            key: module
            for key, module in self._go_modules_by_file(paths).items()
            if module in due
        }
        present = {key for _fp, key, _new, _b in scan.changed_entries}
        files = sorted(
            key
            for key in modules
            if key not in present and key not in scan.unreadable_keys
        )
        if files:
            logger.info(
                ls.GO_TYPES_OWED_CHECKED.format(
                    modules=", ".join(sorted(due)), count=len(files)
                )
            )
        for key in files:
            self._queue_go_file_owed_a_check(scan, paths[key], key)
        self._go_types_unread = frozenset(
            module for key, module in modules.items() if key in scan.unreadable_keys
        )

    def _queue_go_file_owed_a_check(
        self, scan: _FileScan, path: Path, key: str
    ) -> None:
        """Queue the Go file at `path` as changed, or, out of reach, mark it
        as the hash pass marks a file it cannot read."""
        hashed = _hash_file_with_bytes(path, root=self.repo_path)
        if hashed is None:
            self._record_unreadable_change(scan, path, key)
            return
        scan.new_hashes[key], data = hashed
        scan.changed_entries.append((path, key, False, data))

    def _reingest_target(self, raw: Path | str) -> tuple[str, Path]:
        """(relative posix key, absolute path) for a file inside the repo.

        Relative inputs resolve against the repo root; anything escaping it
        (``..`` segments, symlinks out) is refused rather than silently
        clamped, since the caller is an agent naming files it just wrote.
        """
        path = Path(raw)
        if not path.is_absolute():
            path = self.repo_path / path
        resolved = path.resolve()
        root = self.repo_path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(cs.REINGEST_OUTSIDE_REPO.format(path=raw))
        key = resolved.relative_to(root).as_posix()
        return key, self.repo_path / key

    def _hydrate_for_reingest(self) -> None:
        # A fresh updater (the MCP tool builds one per project) holds no
        # registry, so every cross-file call from the re-parsed files would
        # go unresolved; read the definitions back once, the way an
        # incremental run() does. A reused updater already has live state.
        if self._reingest_hydrated or self._parsed_files:
            self._reingest_hydrated = True
            return
        # Pass 1 of run(): without the package map a re-parsed module hangs
        # off a Folder instead of its Package. Generated-source roots and the
        # delombok overlay are per-run inputs run() computes before Pass 2;
        # a fresh updater must compute them too or a Lombok class re-parses
        # without its generated members.
        #
        # `emit=False`: the MAP is what hydration needs, and it needs all of
        # it -- a parent lookup can reach any directory, so `only` is not an
        # option here. Emitting is a different matter. The unrestricted walk
        # writes a node for every directory as it is on disk NOW, so a
        # directory whose package-ness changed since the last index gained a
        # node of the new kind beside its surviving old one -- two
        # contradictory container identities, for a directory this scoped
        # call never named (issue #1872). The scoped re-derivation inside
        # `reingest` is what legitimately emits, and it restricts itself to
        # the flipped directories and their children.
        self.factory.structure_processor.identify_structure(emit=False)
        self._rehydrate_registry_from_graph()
        self._rehydrate_function_locations()
        self._reingest_hydrated = True

    def _rerun_frontends_for(self, languages: set[cs.SupportedLanguage]) -> None:
        # Semantic facts are location-keyed against the compiler's view of
        # the whole module, so a change in one file can rebind calls in
        # unchanged files (issue #1229 phase 3): the applicable frontend
        # re-runs and its joins re-emit before the scoped call pass. The
        # engine runs Go's type checker, and joins its facts at stages 6 and
        # 7 (go_engine.py).
        if cs.SupportedLanguage.GO in languages:
            self._run_go_frontend()
        if cs.SupportedLanguage.CSHARP in languages:
            self._run_csharp_frontend()
            self._rehydrate_csharp_type_locations()
            self._rehydrate_function_locations()
            self._join_csharp_partials()
        if cs.SupportedLanguage.JAVA in languages:
            self._run_java_frontend()
            self._rehydrate_function_locations()
        if cs.SupportedLanguage.PYTHON in languages:
            self._run_python_frontend()
            self._rehydrate_function_locations()

    def _reingest_split(
        self, paths: Iterable[Path | str], deleted: Iterable[Path | str]
    ) -> tuple[dict[str, Path], dict[str, Path], set[str]]:
        # (present, gone, skipped): a listed path missing on disk counts as
        # gone, and a path the ignore rules exclude is reported back rather
        # than indexed. A directory in `paths` is refused: present or gone is
        # inferred from disk there, and the delete queries match nothing for a
        # directory, so it would be reported as removed while the graph stayed
        # untouched. `deleted` is an instruction, not an inference, and a
        # directory may now sit where the deleted file was (the watcher sees
        # exactly that race), so its delete goes ahead.
        #
        # A deleted path that is still a FILE is the atomic-save race: an
        # editor writing via delete-then-rename makes the watcher forward a
        # DELETE for a path that exists again by now. Retracting it erases the
        # definitions of a file that is present and parseable, and no later
        # incremental run repairs that -- the file is unchanged, so its hash
        # still matches and the walk never revisits it (issue #1799). It goes
        # to `present`, which re-parses it; the stale graph state is dropped
        # either way, because `_reingest_delete` clears every reparse key
        # before the re-parse writes the current one.
        present: dict[str, Path] = {}
        gone: dict[str, Path] = {}
        skipped: set[str] = set()
        for raw in paths:
            key, path = self._reingest_file_target(raw)
            if self._reingest_ignored(path):
                skipped.add(key)
                continue
            (present if path.is_file() else gone)[key] = path
        for raw in deleted:
            if path_utils.is_symlink_entry(self._reingest_absolute(raw)):
                # A file replaced by a link (issue #2451): the file's own
                # entry goes. Resolving the link would name its target, and
                # the link itself is never indexed.
                key, path = self._reingest_link_target(raw)
                present.pop(key, None)
                gone[key] = path
                continue
            key, path = self._reingest_target(raw)
            present.pop(key, None)
            if self._reingest_ignored(path):
                skipped.add(key)
                continue
            # `is_file` and not `exists`: a directory sitting where the deleted
            # file was is still a deletion, and the existing behaviour for it
            # must not change.
            (present if path.is_file() else gone)[key] = path
        return present, gone, skipped

    def _reingest_absolute(self, raw: Path | str) -> Path:
        path = Path(raw)
        return path if path.is_absolute() else self.repo_path / path

    def _reingest_link_target(self, raw: Path | str) -> tuple[str, Path]:
        """(relative posix key, absolute path) of a link's own entry.

        Only its directories are resolved, as `cached_file_identity_posix`
        keys a File: the entry is what was indexed at this path, wherever the
        link now points.
        """
        path = self._reingest_absolute(raw)
        entry = path.parent.resolve() / path.name
        root = self.repo_path.resolve()
        if not entry.is_relative_to(root):
            raise ValueError(cs.REINGEST_OUTSIDE_REPO.format(path=raw))
        key = entry.relative_to(root).as_posix()
        return key, self.repo_path / key

    def _reingest_file_target(self, raw: Path | str) -> tuple[str, Path]:
        key, path = self._reingest_target(raw)
        if path.is_dir():
            raise ValueError(f"Path is a directory, not a file: {raw}")
        return key, path

    def _reingest_name_partners(
        self,
        present: Mapping[str, Path],
        gone: Mapping[str, Path],
        survivors: Mapping[str, Path],
        known_paths: Collection[str],
    ) -> dict[str, Path]:
        """The unchanged files whose names move with this call's files, as
        a sync finds them (`_name_partner_keys`, name_partners.py).

        A sync walks the project; this call reads the files it knows, the
        hash cache's and the graph's, that are still on disk and not
        ignored, in walk order. The registry holds every other file's names
        already, live or read back, so a re-parsed definition meets them as
        a fresh index does only when the file walked first is re-parsed
        too: the partner joins the call (#3947).
        """
        eligible = {
            key: path
            for key in sorted(
                {*known_paths, *present} - gone.keys(), key=path_utils.walk_position
            )
            if (path := present.get(key) or self._member_file_on_disk(key)) is not None
        }
        entries: list[tuple[Path, str, bool, bytes]] = []
        for key, path in present.items():
            try:
                entries.append(
                    (
                        path,
                        key,
                        False,
                        read_checkout_bytes(
                            self.repo_path, path, allow_in_root_symlinks=True
                        ),
                    )
                )
            except OSError:
                continue
        partners = NamePartners(
            self.project_name,
            tuple(eligible),
            self._read_definition_rows(),
            frozenset({*present, *gone, *survivors}),
        )
        return {
            key: eligible[key]
            for key in sorted(
                self._name_partner_keys(partners, entries, eligible),
                key=path_utils.walk_position,
            )
            if key in eligible
        }

    def _reingest_ignored(self, path: Path) -> bool:
        # The caller is an agent naming files it wrote, so the project's
        # ignore rules apply here exactly as they do to the walk: a path
        # under `node_modules`, a generated `.min.js`, or a CLI-excluded
        # directory must not become a Module the next update then keeps,
        # because its hash matches and the walk never revisits it. Its name
        # rule too: the scans that re-parse the other files of a Go package,
        # or of a folder that became or stopped being a package, list the
        # folder themselves and ask only this, and a file the walk leaves out
        # for a name that is not UTF-8 broke the graph write (#3722).
        return should_skip_path(
            path,
            self.repo_path,
            exclude_paths=self.exclude_paths,
            unignore_paths=self.unignore_paths,
            is_file=True,
        ) or not is_utf8_name(cached_relative_path(path, self.repo_path).as_posix())

    def _reingest_flux_survivors(
        self,
        present: dict[str, Path],
        gone: dict[str, Path],
        known: Collection[str],
    ) -> tuple[set[str], dict[str, Path]]:
        # Stems with a same-stem sibling added (a present key neither the cache
        # nor the graph has seen) or deleted by this call, and the on-disk files
        # that share them and are not named in the call. Those survivors re-parse
        # in walk order so the bare module qn goes to the file a clean index
        # gives it rather than to the file indexed first (issue #1569).
        added = [key for key in present if key not in known]
        flux_stems = {stem for key in (*added, *gone) for stem in _flux_stems_of(key)}
        survivors: dict[str, Path] = {}
        for stem in flux_stems:
            self._collect_stem_survivors(stem, present, gone, survivors)
        return flux_stems, survivors

    def _collect_stem_survivors(
        self,
        stem: str,
        present: dict[str, Path],
        gone: dict[str, Path],
        survivors: dict[str, Path],
    ) -> None:
        """Add the on-disk files on `stem` that this call does not name: those
        beside it, and those of its own folder that are named after it."""
        folder = self.repo_path / stem
        beside = sorted(folder.parent.iterdir()) if folder.parent.is_dir() else []
        for candidate in (*beside, *(folder / name for name in _FOLDER_NAMED_FILES)):
            key = cached_relative_path(candidate, self.repo_path).as_posix()
            if stem not in _flux_stems_of(key) or key in present or key in gone:
                continue
            # A link, or a file below one, is no survivor: the walk leaves
            # links out (#2451).
            if (survivor := self._member_file_on_disk(key)) is not None:
                survivors[key] = survivor

    def _reingest_package_flip(
        self, present: dict[str, Path], gone: dict[str, Path]
    ) -> tuple[set[str], dict[str, Path]]:
        """Directories whose package-ness this call changes, and their files.

        A directory with a package indicator (`__init__.py`, `Cargo.toml`) is
        a Package keyed on a dotted qn; without one it is a Folder keyed on an
        absolute path. Every CONTAINS_FILE and CONTAINS_MODULE edge under it
        hangs off whichever node it is, and that edge is emitted only when the
        module is parsed -- so a directory that changes kind needs its files
        re-parsed to re-point them, exactly as `run()` does for the same
        reason (issue #1570, `_package_flip_dirs`).

        `reingest` computed none of this: it never re-derived the structure,
        so a deleted `__init__.py` left the Package node and all its edges in
        place, and an ADDED one left the Folder (issue #1798 -- the issue
        reports the deletion, but both directions were broken).

        Returns the flipped directories and the on-disk files under them that
        this call has not already named, for the re-parse.
        """
        structure = self.factory.structure_processor
        indicators = structure.package_indicator_names()
        touched = {
            Path(key).parent.as_posix()
            for key in (*present, *gone)
            if Path(key).name in indicators
        }
        # Narrowed to directories this call actually named an indicator for.
        # Without it a scoped re-ingest reconciles directories the caller
        # never mentioned -- measured: an unrelated `other/` whose
        # `__init__.py` had been deleted on disk by something else was demoted
        # too. That is the whole-project claim `_prune_orphan_nodes` is
        # careful not to make from a partial walk, and a full index is what
        # reconciles the rest.
        if not touched:
            return set(), {}

        # Read-only: `is_package_dir` stats the filesystem and emits nothing.
        # Deriving the structure here instead would WRITE the new container
        # node inside the prologue, and an abort in `before_write` then left
        # the graph holding both container nodes for one directory while
        # reporting that nothing changed (greptile-local, issue #1798). The
        # real derivation happens after the caller's last word.
        flipped = {rel for rel in touched if self._package_ness_changed(structure, rel)}
        if not flipped:
            return set(), {}

        return flipped, self._flip_sibling_files(flipped, present, gone)

    def _walked_files(self) -> list[tuple[Path, str]]:
        """Every file the repository's walk yields now, in its order, each by
        the path it is opened by and its path from the root, as a run's
        `_collect_eligible_files` lists them."""
        return [
            (engine_frame.file_path(engine_frame.WalkedFile(*walked)), walked[2])
            for walked in walk_eligible_files(
                self.repo_path, self.exclude_paths, self.unignore_paths
            )
        ]

    def _reingest_go_package_files(
        self, keys: set[str], walked: Sequence[tuple[Path, str]]
    ) -> dict[str, Path]:
        """The `walked` Go files beside one this call re-parses, for the
        re-parse, by the rule a run's siblings go by (`_go_siblings`)."""
        if not any(key.endswith(cs.EXT_GO) for key in keys):
            return {}
        by_key = {key: path for path, key in walked}
        return {key: by_key[key] for key in self._go_siblings(keys, by_key)}

    def _reingest_foreign_members(self, keys: set[str]) -> dict[str, Path]:
        """On-disk files attaching members to a module this call replaces.

        `run()` queues the same files (`_queue_foreign_members`), for the same
        reason: the delete takes a C++ out-of-line definition with its
        header's class, and only its own file re-creates it (issue #3271).
        Repeated until nothing new joins, as there.
        """
        files: dict[str, Path] = {}
        scope = set(keys)
        frontier = sorted(scope)
        while frontier:
            joined: list[str] = []
            for key in (
                *self._foreign_member_keys(frontier),
                *self._cpp_member_owner_keys(frontier),
                *self._member_owner_keys(frontier, (cs.EXT_RS,)),
            ):
                if key in scope:
                    continue
                scope.add(key)
                candidate = self._member_file_on_disk(key)
                if candidate is None:
                    continue
                files[key] = candidate
                joined.append(key)
            frontier = joined
        return files

    def _flip_sibling_files(
        self, flipped: set[str], present: dict[str, Path], gone: dict[str, Path]
    ) -> dict[str, Path]:
        """On-disk files under a flipped directory that this call has not named.

        They re-parse so their CONTAINS_FILE and CONTAINS_MODULE edges are
        re-emitted onto the container of the new kind: those edges are written
        only when the module is parsed, so a directory that changes kind needs
        its files parsed again or they stay anchored to the old node.
        """
        siblings: dict[str, Path] = {}
        for rel in flipped:
            directory = self.repo_path / rel if rel != "." else self.repo_path
            if not directory.is_dir():
                continue
            for candidate in sorted(directory.iterdir()):
                key = cached_relative_path(candidate, self.repo_path).as_posix()
                # A link is not walked (#2451), so it is not re-parsed here.
                if (
                    not candidate.is_file()
                    or path_utils.is_symlink_entry(candidate)
                    or key in present
                    or key in gone
                    or self._reingest_ignored(candidate)
                ):
                    continue
                siblings[key] = candidate
        return siblings

    def _recorded_container_kinds(self, directory: Path) -> set[str]:
        """Which container labels the GRAPH holds for this directory.

        Empty means "cannot tell" -- no query surface, the read failed, or no
        container node exists yet -- and the caller falls back to the
        in-memory map. TWO entries means the directory already holds both
        identities, which the caller must treat as changed whatever is on
        disk, because reconciling is the only thing that clears it.

        The graph is asked FIRST because the in-memory map is not a record of
        the previous state on every path. A fresh updater (the MCP tool builds
        one per project, and so does the watcher) runs
        `_hydrate_for_reingest` before the flip check, and that calls
        `identify_structure()`, which derives the map FROM DISK. Both sides of
        the comparison were then the post-change state, no flip was ever
        detected, and the whole fix was inert on the path it exists for
        (greptile-local, PR #1835).
        """
        if not isinstance(self.ingestor, QueryProtocol):
            return set()
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_CONTAINER_KIND,
                {cs.KEY_PATH: cached_resolve_posix(directory)},
            )
        except Exception:  # noqa: BLE001 -- an unreadable store is not a verdict
            return set()
        return self._container_kinds_from_rows(rows)

    @staticmethod
    def _container_kinds_from_rows(rows: list[ResultRow]) -> set[str]:
        """Container labels out of `CYPHER_CONTAINER_KIND` rows.

        Shared by both readers of that query rather than restated in each:
        two readers of one query drift, and this one already carries two
        non-obvious rules that would drift separately.

        EVERY row, not the first: row order is unspecified, and a directory
        can already hold BOTH kinds (#1872), so "the first row wins" answers
        Package or Folder for the same graph depending on the driver
        (CodeRabbit, PR #1835).
        """
        recorded: set[str] = set()
        for row in rows:
            raw = row.get(cs.KEY_LABELS) if isinstance(row, dict) else None
            # Narrowed to a list of str before the membership test: a result
            # scalar is a union wide enough that `in` is not defined on every
            # member of it, and the driver returns labels as plain strings.
            labels = (
                [item for item in raw if isinstance(item, str)]
                if (isinstance(raw, list))
                else []
            )
            recorded.update(
                label
                for label in labels
                if label in (cs.NodeLabel.PACKAGE.value, cs.NodeLabel.FOLDER.value)
            )
        return recorded

    def _package_ness_changed(self, structure: StructureProcessor, rel: str) -> bool:
        """Whether this directory's kind on DISK differs from the recorded one.

        Read-only: `is_package_dir` stats the filesystem and emits nothing.
        Deriving the structure to answer this would WRITE the new container
        node inside the prologue, and an abort in `before_write` then left the
        graph holding both container nodes for one directory while reporting
        that nothing changed (greptile-local, issue #1798).
        """
        directory = self.repo_path / rel if rel != "." else self.repo_path
        if not directory.is_dir():
            return False
        is_package_now = structure.is_package_dir(directory)
        # The graph's record first; the map only when it cannot answer. See
        # `_recorded_container_kinds` for why the map alone is wrong on a
        # fresh updater.
        recorded = self._recorded_container_kinds(directory)
        if len(recorded) > 1:
            # Already holds both identities. Whatever is on disk, this needs
            # reconciling -- the derivation plus the prune is the only thing
            # that removes the stale one.
            return True
        if recorded:
            was_package = cs.NodeLabel.PACKAGE.value in recorded
        else:
            was_package = bool(structure.structural_elements.get(Path(rel)))
        return is_package_now != was_package

    def _uncontained_dirs(self, present: dict[str, Path]) -> tuple[set[str], set[str]]:
        """Ancestor directories of `present` the graph holds no container for.

        Hydration used to emit a node for every directory on disk, which
        covered a directory that is NEW since the last index as a side
        effect. It no longer emits (issue #1872), and the scoped
        re-derivation does not cover these either: it re-derives directories
        whose package-ness FLIPPED, and a brand-new directory never flipped.
        Without this the re-parse writes CONTAINS_FILE and CONTAINS_MODULE
        edges out of a container node nothing wrote -- and in production the
        merge query MATCHes both endpoints, so the edge is not created at all
        and the new file is silently unparented (greptile-local, #1872).

        Guarded on the graph having NO container for the directory, not on
        the directory being in this call. An unconditional ancestor scope
        would re-derive an ancestor that changed independently and give it a
        second container identity -- the #1835 rule, which
        `test_an_independently_changed_ancestor_keeps_one_identity` pins.
        """
        new_dirs: set[str] = set()
        diverged: set[str] = set()
        for key in present:
            self._climb_uncontained(Path(key).parent, new_dirs, diverged)
        return new_dirs, diverged

    def _climb_uncontained(
        self, start: Path, new_dirs: set[str], diverged: set[str]
    ) -> None:
        """Climb from one file's directory to the first correct ancestor.

        Stops at the first directory the graph already records correctly --
        everything above it is correct too, since an ancestor is only wrong
        if something changed it, and that change would have been caught on
        its own climb.

        Split out of `_uncontained_dirs` to keep it under the
        cognitive-complexity limit; the nested loop was the whole cost.
        """
        parent = start
        while True:
            rel = parent.as_posix()
            if rel in new_dirs or rel in diverged:
                return
            needs = self._container_needs_deriving(rel)
            if needs is None:
                return
            (diverged if needs else new_dirs).add(rel)
            if rel == ".":
                return
            parent = parent.parent

    def _container_needs_deriving(self, rel: str) -> bool | None:
        """Whether this directory needs deriving, and if so which kind of need.

        `True` means its recorded kind DIVERGED from disk, `False` means the
        graph holds no container for it at all, and `None` means it is
        already correct and the walk can stop climbing.

        The two true cases differ in what the caller must then do: a new
        directory only needs deriving, while a diverged one also needs its
        stale node pruned. Both matter, and the second for a reason easy to
        miss -- a child's parent identity comes from `structural_elements`,
        which hydration fills from DISK, so a child under a diverged ancestor
        gets a containment edge naming an identity the graph does not hold
        and the subtree is left disconnected (Greptile, PR #1875).
        """
        directory = self.repo_path if rel == "." else self.repo_path / rel
        recorded = self._container_kinds_or_unknown(directory)
        if recorded is None:
            # "I could not ask" is not "there is nothing there". Treating an
            # unreadable store as an absent container would derive every
            # ancestor and re-create the duplicate identity this path
            # prevents. Abort in the read-only prologue, as the other
            # prologue reads do, rather than act on an unknown.
            raise ReingestAborted(
                "Re-ingest aborted: a directory's recorded container kind could not be read, so whether it is new or has diverged from disk is unknown"
            )
        if not recorded:
            return False
        return True if self._kind_diverged(directory, recorded) else None

    def _container_kinds_or_unknown(self, directory: Path) -> set[str] | None:
        """The recorded container kinds, or None when the read RAISED.

        ONE read with three outcomes, deliberately: a set (possibly empty,
        meaning no container node), or None meaning "could not ask".
        Asking twice -- once to test readability and once for the value --
        meant a failure BETWEEN the two turned an existing container into
        "no container", which skipped the prune and left both identities in
        the graph: the exact defect this path exists to remove, reachable
        through its own guard (Greptile, PR #1875).

        A sink with NO query surface is not a failure. It is a legitimate
        configuration the whole scoped path already tolerates, and treating
        it as unknown aborted every re-ingest against one.
        """
        if not isinstance(self.ingestor, QueryProtocol):
            return set()
        try:
            rows = self.ingestor.fetch_all(
                cs.CYPHER_CONTAINER_KIND,
                {cs.KEY_PATH: cached_resolve_posix(directory)},
            )
        except Exception:  # noqa: BLE001 -- the caller decides what to do
            return None
        return self._container_kinds_from_rows(rows)

    def _kind_diverged(self, directory: Path, recorded: set[str]) -> bool:
        """Whether the graph's container kind disagrees with the disk's.

        Two recorded kinds is already a disagreement with any disk state --
        one of them is stale whatever the directory is now.
        """
        if len(recorded) > 1:
            return True
        structure = self.factory.structure_processor
        is_package_now = bool(structure.is_package_dir(directory))
        return (cs.NodeLabel.PACKAGE.value in recorded) != is_package_now

    def _flip_derivation_scope(self, flipped_dirs: set[str]) -> set[str]:
        """Directories to re-derive: the flipped ones plus their CHILDREN.

        Children, because the prune DETACH DELETEs the node of the old kind
        and that takes its CONTAINS_PACKAGE / CONTAINS_FOLDER edges to child
        containers with it. The sibling re-parse cannot restore those -- a
        child directory is not a file it re-parses -- so re-deriving the
        children re-emits their parent edge onto the surviving node
        (Greptile, PR #1835).

        Never ANCESTORS. A re-derivation EMITS a node for whatever kind the
        directory is on disk now, so putting an ancestor in scope gave one
        that had changed independently a SECOND container identity beside the
        one it already had. The ancestor walk was there so a nested
        directory's parent lookup could find its enclosing package, and it is
        not needed: `structural_elements` persists across calls, so the
        parent's entry is already in the map.
        """
        scope = set(flipped_dirs)
        for rel in flipped_dirs:
            directory = self.repo_path / rel if rel != "." else self.repo_path
            if not directory.is_dir():
                continue
            scope.update(
                cached_relative_path(child, self.repo_path).as_posix()
                for child in directory.iterdir()
                if child.is_dir()
            )
        return scope

    def _prune_flipped_containers(self, flipped_dirs: set[str]) -> None:
        """Delete the node of the kind a flipped directory no longer is.

        A directory is represented by exactly ONE of Folder and Package, and
        the re-parse above has just written the correct one. The other is
        stale even though the directory still exists on disk -- the same
        `stale_kind` rule `_prune_orphan_nodes` applies at the end of a full
        run (issue #1570), scoped here to the directories this call flipped.

        Scoped rather than reusing `_prune_orphan_nodes` wholesale: that walks
        every node in the project and deletes anything whose path is absent
        from disk, which is a whole-project claim a scoped re-ingest has not
        earned -- it walked a handful of files and cannot say what the project
        still holds.
        """
        if not flipped_dirs or not isinstance(self.ingestor, QueryProtocol):
            return
        elements = self.factory.structure_processor.structural_elements
        for rel in sorted(flipped_dirs):
            # A Go file of the directory left alone still hangs off the old
            # node, as the run's prune keeps it (`_holds_left_alone`).
            if self._holds_left_alone(rel):
                continue
            directory = self.repo_path / rel if rel != "." else self.repo_path
            absolute = cached_resolve_posix(directory)
            # Keyed on Path(rel), which is Path(".") for the root -- the same
            # key `identify_structure` uses. An earlier version special-cased
            # a falsy `rel`, but `Path(key).parent.as_posix()` yields "." for
            # a root-level file and never "", so that branch was dead and the
            # root was never resolved (greptile-local, issue #1798).
            is_package_now = bool(elements.get(Path(rel)))
            stale = (
                cs.CYPHER_DELETE_FOLDER if is_package_now else cs.CYPHER_DELETE_PACKAGE
            )
            self.ingestor.execute_write(stale, {cs.KEY_PATH: absolute})

    def _require_flow_state_for_single_file(
        self,
        present: Collection[str],
        deleted: Collection[str],
        pristine_hashes: FileHashCache,
    ) -> None:
        """Refuse a single-file `run()` on a Python file before any deletion
        when other Python files are cached and the persisted flow-state
        baseline is missing, corrupt, or incomplete (CodeRabbit, PR #3900)."""
        if self._single_file is None:
            return
        self._require_flow_state_for_reingest((*present, *deleted), pristine_hashes)

    def _require_flow_state_for_reingest(
        self,
        all_keys: Collection[str],
        hashes: FileHashCache,
    ) -> None:
        """Refuse scoped re-ingest whenever the final rewrite set touches any
        Python file while other Python files are cached and the persisted
        flow-state file is missing, corrupt, or has an incomplete Python
        baseline, so callable-field edges cannot be silently dropped
        (CodeRabbit, #3900)."""
        rewritten = set(all_keys)
        if not any(key.endswith(".py") for key in rewritten):
            return
        if not any(key.endswith(".py") and key not in rewritten for key in hashes):
            return
        prior = _load_flow_state(_flow_state_file(self.state_dir, self.project_name))
        if prior is None or not prior.python_complete:
            raise RuntimeError("callable-flow state unavailable; run a full sync")

    def _reingest_callable_flow_closure(
        self,
        present: dict[str, Path],
        gone: dict[str, Path],
        joined: dict[str, Path],
        changed: Collection[str] = (),
        held: Collection[str] = (),
        known: dict[str, tuple[bytes, FileFlowFunctions | None]] | None = None,
        walked: Sequence[tuple[Path, str]] = (),
    ) -> dict[str, Path]:
        """The callable-flow passers, Go package files and member files the
        re-parse needs beside `present` and `joined`, until none brings in
        more; `run()` widens its set the same way
        (`_queue_callable_flow_closure`). `changed` names the files whose
        calls may hand on other callbacks (`_flow_changed_keys`), and
        `walked` the files Go's packages are read from
        (`_reingest_go_walk`)."""
        reached = dict(joined)
        flow_cache = {} if known is None else known
        while True:
            reached.update(
                self._reingest_callable_flow_passers(
                    present, gone, reached, changed, held, flow_cache
                )
            )
            flowed = len(reached)
            reached.update(
                self._reingest_go_package_files({*present, *gone, *reached}, walked)
            )
            reached.update(self._reingest_foreign_members({*present, *gone, *reached}))
            if len(reached) == flowed:
                return {key: path for key, path in reached.items() if key not in joined}

    def _pin_reingest_overlay(
        self, planned_bytes: dict[str, bytes], key: str, path: Path
    ) -> bytes | None:
        raw = _read_planned_bytes(planned_bytes, key, path, root=self.repo_path)
        if raw is None:
            return None
        self._reingest_pinned_sources[key] = raw
        return self._delombok_overlay.get(key, raw)

    def _queue_reingest_flow_callers(
        self,
        caller_keys: list[str],
        taken: set[str],
        passers: dict[str, Path],
        planned_bytes: dict[str, bytes],
    ) -> list[tuple[Path, str, bytes]]:
        queued: list[tuple[Path, str, bytes]] = []
        for key in caller_keys:
            # The keys come from the graph: a file replaced by a link
            # since it was indexed must not be read through it, and an
            # ignored one is not parsed, as for every other re-parsed file.
            if key in taken or (path := self._member_file_on_disk(key)) is None:
                continue
            if (data := self._pin_reingest_overlay(planned_bytes, key, path)) is None:
                continue
            taken.add(key)
            passers[key] = path
            queued.append((path, key, data))
        return queued

    def _read_reingest_flow_file(
        self,
        key: str,
        planned_bytes: dict[str, bytes],
        changed_keys: set[str],
    ) -> tuple[Path, bytes] | None:
        if (path := self._member_file_on_disk(key)) is None:
            return None
        try:
            raw = _read_planned_bytes(planned_bytes, key, path, root=self.repo_path)
        except OSError:
            if not self._changes_only_js_config(changed_keys):
                raise
            self._mark_unreadable_for_retry([key])
            return None
        if raw is None:
            return None
        return path, self._delombok_overlay.get(key, raw)

    def _reingest_callable_flow_passers(
        self,
        present: dict[str, Path],
        gone: dict[str, Path],
        joined: dict[str, Path],
        changed: Collection[str] = (),
        held: Collection[str] = (),
        known: dict[str, tuple[bytes, FileFlowFunctions | None]] | None = None,
    ) -> dict[str, Path]:
        """On-disk files the re-parse needs to re-derive a callable-flow edge
        out of a re-parsed file, beside `present` and the files it `joined`."""
        passers: dict[str, Path] = {}
        changed_keys = {*present, *gone}
        taken = {*changed_keys, *joined}
        # Raw bytes read while planning the flow closure: every file included in
        # the re-parse is pinned in `_reingest_pinned_sources` so interface
        # judgment, flow planning, parsing and hashing observe the same bytes.
        planned_bytes: dict[str, bytes] = dict(self._reingest_pinned_sources)

        def queue_callers(caller_keys: list[str]) -> list[tuple[Path, str, bytes]]:
            return self._queue_reingest_flow_callers(
                caller_keys, taken, passers, planned_bytes
            )

        def read(key: str) -> tuple[Path, bytes] | None:
            return self._read_reingest_flow_file(key, planned_bytes, changed_keys)

        initial = [
            (path, key, data)
            for key, path in {**present, **joined}.items()
            if (data := self._pin_reingest_overlay(planned_bytes, key, path))
            is not None
        ]
        self._expand_callable_flow(
            initial,
            present.keys(),
            queue_callers,
            known,
            moves=_FlowMoves(present.keys(), changed, gone.keys(), read, held),
        )
        return passers

    def _reingest_overlay_bytes(self, key: str, path: Path) -> bytes:
        pinned = self._reingest_pinned_sources.get(key)
        raw = _read_bytes(path, root=self.repo_path) if pinned is None else pinned
        return self._delombok_overlay.get(key, raw)

    def _reingest_dependents(
        self,
        present: dict[str, Path],
        gone: dict[str, Path],
        created: set[str] | None = None,
        stable: Mapping[str, str] | None = None,
        extra_config_keys: Collection[str] = (),
    ) -> dict[str, Path]:
        # Files whose bindings the change can move (one level, from the
        # graph's own edges) plus any file whose delombok overlay changed.
        keys = sorted({*present, *gone})
        affected: dict[str, Path] = {}
        # Inbound edges find dependents of files that already existed; the
        # unresolved-import lookup finds importers of files this call CREATED,
        # which by construction have no inbound edges yet (issue #1682).
        # Created files offer everything; modified files offer only the
        # definitions they gained (bot review on PR #1979).
        created_entries = [
            (key, self._reingest_overlay_bytes(key, path))
            for key, path in sorted(present.items())
            if created is not None and key in created
        ]
        modified_entries = [
            (key, self._reingest_overlay_bytes(key, path))
            for key, path in sorted(present.items())
            if created is None or key not in created
        ]
        # First, as on the batch path: they read the rules again.
        config_waiters = self._js_resolution_config_waiters(
            (*keys, *extra_config_keys)
        ) | self._python_layout_waiters(
            {*gone, *(key for key, _ in created_entries)}, keys
        )
        waiters = {
            *config_waiters,
            *self._unresolved_importer_keys(sorted(present)),
            *self._unresolved_reference_waiters(
                created_entries, modified_entries, gone
            ),
            *self._lua_annotation_waiters(keys),
            *self._dart_package_waiters(keys),
            *self._systemverilog_waiters(keys),
            *self._lean_lakefile_waiters(keys),
            *self._julia_nested_scope_waiters(sorted(gone)),
            *self._go_variable_waiters([*created_entries, *modified_entries], gone),
            *self._fixture_waiters([*created_entries, *modified_entries], stable or {}),
            *self._module_instance_waiters(set(keys).difference(stable or ())),
            # Dispatch dependents join the waiters, as on the batch
            # path: a new override or conformer rebinds callers the
            # caller query cannot see, and a waiter re-parses even when
            # the changed file's interface fingerprint held (issues
            # #3338 and #2531).
            *self._dispatch_dependent_keys(
                created_entries, modified_entries, sorted(gone)
            ),
        }
        for caller_key in (
            *self._dependent_keys(keys, stable or {}, waiters),
            *waiters,
        ):
            # The membership check, not a bare `is_file()`: a waiter is a
            # path the graph names, and one that is now a link (to a file
            # outside the repository, say) or ignored must not be read
            # here, as an explicit re-ingest of it is refused (#3983 review).
            caller_path = self._member_file_on_disk(caller_key)
            if (
                caller_key not in present
                and caller_key not in gone
                and caller_path is not None
                and (
                    caller_key not in config_waiters
                    or self._pinned_config_waiter(caller_key, caller_path)
                )
            ):
                affected[caller_key] = caller_path
        for key in self._delombok_stale_keys:
            if (
                key not in present
                and key not in gone
                and (self.repo_path / key).is_file()
            ):
                affected[key] = self.repo_path / key
        return affected

    def _changes_only_js_config(self, keys: Collection[str]) -> bool:
        """Whether every file a sync changes is one the JS/TS resolution rules
        are read from.

        The flow planning of a re-parse reads unchanged files for the facts
        its call sites need, and one there but unreadable aborts the sync
        before any delete, so a changed call site never commits without the
        callback edge it hands on (CodeRabbit, PR #3812). A config edit
        changes no call site: every flow input is unchanged, so one it cannot
        read is left for the next sync, marked, as an unreadable waiter is,
        and the edit applies (#3983 review).
        """
        import_processor = self.factory.import_processor
        return bool(keys) and all(
            import_processor.reads_js_resolution_config(key) for key in keys
        )

    def _pinned_config_waiter(self, key: str, path: Path) -> bool:
        """Whether a file a config edit re-parses can be read, its bytes
        pinned for the re-ingest if so.

        A config edit makes every JS/TS module a waiter, most of them
        unrelated to what the call names. One there but unreadable this
        moment raised in the flow planning and aborted the whole call, the
        config edit with it; it is left as it is instead and marked for the
        next sync, as a run leaves a caller it cannot read (#3983 review).
        """
        try:
            data = _read_planned_bytes(
                self._reingest_pinned_sources, key, path, root=self.repo_path
            )
        except OSError:
            data = None
        if data is not None:
            return True
        # Gone between the graph naming it and its read is marked too: back
        # with the same bytes before the next sync, its unchanged hash would
        # keep the links the old rules gave it; gone for good, the next sync
        # deletes it as it would anyway.
        self._mark_unreadable_for_retry([key])
        return False

    def _retry_unread_js_configs(self) -> None:
        """Mark for the next sync the JS/TS config files the rules in use
        could not read, and read the rules afresh on their next use.

        Such a config is unchanged on disk, so nothing else reads it again,
        and the importers parsed by rules without it would keep the links
        they lost under hashes that call them current (#3983 review). Marked,
        it reads as changed, which reads the rules again and re-parses every
        JS/TS file.
        """
        import_processor = self.factory.import_processor
        unread = import_processor.unread_js_resolution_configs()
        if not unread:
            return
        import_processor.reset_js_resolution_rules()
        # A run marks only files its walk hashed: a name its cache does not
        # hold reads as deleted next time. A re-ingest's cache keeps that rule
        # itself (`_reingest_update_hashes`). A base the walk never hashes
        # comes with the found config whose chain reached it, which is marked.
        if self._pending_hash_cache is not None:
            unread = unread & self._pending_hash_cache[1].keys()
        self._mark_unreadable_for_retry(sorted(unread))

    def _reingest_interface_stable(
        self,
        present: dict[str, Path],
        hashes: FileHashCache,
        flux_stems: set[str],
        flipped_dirs: set[str],
    ) -> dict[str, str]:
        """The files whose interface held during a scoped re-ingest.

        A created file, a file on a stem in flux and a file under a directory
        whose package-ness flipped are left out, as the batch path leaves out
        its added files and siblings. The bytes judged are the bytes the
        re-parse reads: a save landing in between would otherwise be parsed,
        and its fingerprint stored, without its callers ever being judged
        against it.
        """
        judged = {
            key: data
            for key, path in sorted(present.items())
            if key in hashes
            and not _on_flux_stem(key, flux_stems)
            and Path(key).parent.as_posix() not in flipped_dirs
            and (data := _read_source(path, root=self.repo_path)) is not None
        }
        held = self._interface_stable_modules(
            (present[key], key, self._delombok_overlay.get(key, data))
            for key, data in judged.items()
        )
        self._reingest_pinned_sources = {key: judged[key] for key in held}
        return held

    def _reingest_source(self, key: str, path: Path) -> bytes:
        """The bytes to re-parse `key` from: those its interface was judged
        on, when it was."""
        pinned = self._reingest_pinned_sources.pop(key, None)
        return (
            read_checkout_bytes(self.repo_path, path, allow_in_root_symlinks=True)
            if pinned is None
            else pinned
        )

    def _pin_reingest_go_sources(self, reparse: Mapping[str, Path]) -> dict[str, bytes]:
        """The bytes the re-parse takes of each Go file the engine read ahead
        for its rows (`_read_go_ahead`), pinned so it takes these
        (`_reingest_source`): those its interface or flow was judged on, else
        read now, before anything is deleted. A re-ingest has no change scan,
        so these are what the engine's read is held against
        (`_go_packages_read_apart`): a read of a version saved for a moment
        would otherwise replace the definitions the graph holds and drop
        the runtime observations on them for good. A file that cannot be
        read now has none, and its package is left alone."""
        pinned = self._reingest_pinned_sources
        for key in self._go_read_rows:
            if (
                key not in pinned
                and (data := _read_bytes_or_none(reparse[key], root=self.repo_path))
                is not None
            ):
                pinned[key] = data
        return {key: pinned[key] for key in self._go_read_rows if key in pinned}

    def _reingest_delete(
        self, reparse: dict[str, Path], gone: dict[str, Path], hashes: FileHashCache
    ) -> None:
        import_processor = self.factory.import_processor
        # A fresh updater read every definition's annotations back from the
        # graph into the pending type facts BEFORE this delete; the facts of
        # the files re-parsed or dropped here describe the old source, and
        # the re-parse queues the new ones, so without this both the stale
        # and the fresh RETURNS/ACCEPTS edge would be emitted (issue #1527).
        # Keyed on the FILE, not the module qn: `foo.py` and `foo/__init__.py`
        # share `proj.foo`, and a module-qn filter dropped the unchanged
        # file's facts with the re-parsed one's, leaving its detached
        # RETURNS/ACCEPTS unbuilt (issue #1892). A fact ingested without a
        # file (no path) falls back to the module-qn key.
        stale_keys = {*reparse, *gone}
        qn_to_path = self.factory.definition_processor.module_qn_to_file_path
        stale_paths = {*reparse.values(), *gone.values()}
        stale_modules = {
            base_module_qn(Path(key), self.project_name) for key in stale_keys
        } | {qn for qn, path in qn_to_path.items() if path in stale_paths}
        pending = self.factory.definition_processor.pending_type_facts
        pending[:] = [
            _without_stale_targets(fact, stale_modules)
            for fact in pending
            if (
                fact.path not in stale_keys
                if fact.path is not None
                else fact.module_qn not in stale_modules
            )
        ]
        # Prune requeued parameter/field/constant OF_TYPE facts for stale files
        # so changed annotations do not emit edges to both old and new types.
        dp = self.factory.definition_processor

        def _prune_pending[
            P: (PendingParameterType, PendingFieldType, PendingConstantType)
        ](
            pending_list: list[P], requeued_set: set[str], qn_of: Callable[[P], str]
        ) -> None:
            pending_list[:] = [
                fact for fact in pending_list if fact.path not in stale_keys
            ]
            requeued_set.intersection_update(qn_of(fact) for fact in pending_list)

        _prune_pending(
            dp.pending_parameter_types,
            dp.requeued_parameter_qns,
            lambda f: f.parameter_qn,
        )
        _prune_pending(
            dp.pending_field_types, dp.requeued_field_qns, lambda f: f.field_qn
        )
        _prune_pending(
            dp.pending_constant_types, dp.requeued_constant_qns, lambda f: f.constant_qn
        )
        for key, path in reparse.items():
            self.remove_file_from_state(path)
            self._delete_module_entities(key)
            # The Rust path caches were filled by the last run; a created or
            # modified file must be re-observed before crate::/super:: paths
            # resolve against them.
            import_processor.refresh_rust_path_caches_for(
                path, created=key not in hashes
            )
            _reset_layout_caches(import_processor, path)
        for key, path in gone.items():
            self.remove_file_from_state(path)
            self._delete_module_entities(key)
            # A deleted file invalidates the same layout caches reparse does.
            _reset_layout_caches(import_processor, path)
            self._drop_file_node(path)

    def _reingest_reparse(
        self, reparse: dict[str, Path], gone: dict[str, Path]
    ) -> dict[str, bytes]:
        touched_languages: set[cs.SupportedLanguage] = set()
        for path in (*reparse.values(), *gone.values()):
            spec = get_language_spec(path.suffix)
            if spec is not None and isinstance(spec.language, cs.SupportedLanguage):
                touched_languages.add(spec.language)
        self._run_symbol_frontends(
            (*reparse.values(), *gone.values()), self._walked_files
        )
        if touched_languages & cs.C_FAMILY_LANGUAGES and (
            settings.CPP_FRONTEND != cs.CppFrontend.HYBRID
        ):
            # LIBCLANG emits C/C++ definitions itself and marks the files it
            # covered so the tree-sitter pass skips them; the deleted subtrees
            # need it to run again BEFORE the re-parse, as run() does. (HYBRID
            # runs after Pass 2, inside the deferred stages.)
            self._cpp_frontend_covered = frozenset()
            self._run_cpp_frontend()
        parsed: dict[str, bytes] = {}
        for key, path in reparse.items():
            # Read once and hash those same bytes later: an edit landing
            # between the parse and a second read would otherwise be
            # recorded in the cache as already indexed.
            try:
                parsed[key] = self._reingest_source(key, path)
            except OSError as exc:
                # The file was classified from disk and has since become
                # unreadable -- deleted, or replaced by a directory, between
                # the split and this read. Its old entities are already gone
                # (`_reingest_delete` ran above), so staying silent here
                # reports the path as re-parsed while the graph no longer
                # holds it. `parsed` is what the report is built from, so
                # omitting the key is what makes the answer honest; the log
                # says why the caller sees one fewer file than it named.
                logger.warning(
                    "Re-ingest could not read {path} after classifying it from disk ({error}); it is not reported as re-parsed",
                    path=str(path),
                    error=str(exc),
                )
                continue
            # The delombok overlay stands in for the checked-in bytes exactly
            # as the batch path does (issue #1140).
            self._process_single_file(
                path, file_bytes=self._delombok_overlay.get(key, parsed[key])
            )
        self._rerun_frontends_for(touched_languages)
        return parsed

    def _prefetch_php_route_module_paths(
        self, all_keys: Iterable[str], gone: Mapping[str, Path]
    ) -> list[tuple[str, Path]] | None:
        if not self.capture.rel_enabled(cs.RelationshipType.EXPOSES) or not any(
            key.endswith(cs.EXT_PHP) for key in all_keys
        ):
            return None
        php_paths, ok = self._discover_graph_route_module_paths(cs.PHP_EXTENSIONS)
        if not ok:
            raise RuntimeError("Could not read PHP route modules from the graph")
        gone_paths = set(gone.values())
        return [(qn, path) for qn, path in php_paths if path not in gone_paths]

    def _reingest_resolve(
        self,
        reparse: dict[str, Path],
        captured: list[ResultRow],
        *,
        refresh_php: bool,
        prefetched_php_paths: list[tuple[str, Path]] | None = None,
        config_changed: bool = False,
    ) -> None:
        # The deferred definition-level stages run() applies after Pass 2
        # (C/C++ macros and includes, containment, forward declarations,
        # inheritance, Rust inline-mod arbitration): the deleted subtrees
        # held those relationships too. The registry is already live or was
        # hydrated above, so no registry read-back here.
        known_module_paths = self._resolve_deferred_definitions(
            rehydrate=False, carried=captured
        )
        # Re-read implementer pairs now that the re-parse registered traits
        # (#2403 review), counting captured OVERRIDES rows as read.
        self._rehydrate_interface_implementers(
            {cs.KEY_PROJECT_PREFIX: self.project_name + cs.SEPARATOR_DOT},
            carried=captured,
        )
        # The re-parsed files' own CALLS edges went with their Module
        # subtrees; a moved use must not serve last pass's cached answer.
        self.factory.call_processor.reset_resolution_caches()
        import_processor = self.factory.import_processor
        import_processor.recover_unparsed_csharp_state(known_module_paths)
        reparsed_paths = set(reparse.values())
        self._process_function_calls(only=reparsed_paths)
        import_processor.requeue_csharp_import_edges()
        import_processor.flush_deferred_import_edges(known_module_paths)
        self._emit_csharp_query_calls()
        self._emit_scala_query_calls()
        self._write_unresolved_references()
        self.factory.definition_processor.process_all_method_overrides(
            self._csharp_type_scopes, self.known_module_paths()
        )
        touched_modules = {
            qn
            for qn, module_path in self.factory.definition_processor.module_qn_to_file_path.items()
            if module_path in reparsed_paths
        }
        self._emit_pending_endpoints(only=touched_modules)
        # A config or dependency change can add, move or drop endpoints
        # on unchanged files. Include deletions in the invalidation.
        self._emit_route_call_endpoints(
            only=None if config_changed else touched_modules,
            refresh_php=refresh_php,
            prefetched_php_paths=prefetched_php_paths,
        )
        # A scoped pass covers only the touched modules, so it can owe a
        # cleanup but never settle one owed from elsewhere.
        self._record_exposes_cleanup(cleared_by_this_run=False)
        self._restore_inbound_edges(captured)
        self._emit_deferred_type_edges()
        if isinstance(self.ingestor, QueryProtocol):
            self.ingestor.execute_write(cs.CYPHER_DELETE_ORPHAN_EXTERNAL_MODULES)
        # Flush FIRST: the re-parsed definitions are still buffered in the
        # ingestor here, and the grading statement compares a note against
        # its subject's current `anchor_hash` in the store. Graded before the
        # flush it finds no subject (the old node is already deleted, the new
        # one not yet written) and the note on the very file that was just
        # edited stays EXACT until the following sync (issue #1808).
        self.ingestor.flush_all()
        self._reanchor_glosses()

    def _mark_reingested_for_retry(self, hashes: FileHashCache) -> None:
        for key in self._failed_call_keys():
            if key in hashes:
                hashes[key] = cs.HASH_CACHE_UNREADABLE
        # Re-parsed, then out of reach when a later stage read it again
        # (`_mark_unreadable_for_retry`): its rows are missing, so the next
        # run reads it again, as it does a file a sync marks.
        if retry := sorted(self._unreadable_for_retry & hashes.keys()):
            for key in retry:
                hashes[key] = cs.HASH_CACHE_UNREADABLE
            logger.warning(ls.INCREMENTAL_UNREADABLE_RETRY, count=len(retry))

    def _reingest_update_hashes(
        self,
        cache_path: Path,
        hashes: FileHashCache,
        reparse: dict[str, Path],
        parsed: dict[str, bytes],
        gone: dict[str, Path],
    ) -> None:
        # Keep the hash cache honest so the next update_repository does not
        # re-parse what this call already applied.
        # Recorded first, so the modules this call's check did not cover
        # stay owed when the cache below is missing or fails to publish.
        self._record_go_types_owed()
        if not cache_path.is_file():
            return
        try:
            observed_at = cache_path.stat().st_mtime
        except OSError:
            return
        lacks_subtree_edges = self._capture_lacks_subtree_edges()
        for key in reparse:
            data = parsed.get(key)
            if data is None:
                hashes.pop(key, None)
            elif lacks_subtree_edges:
                # A scoped re-ingest under an incomplete capture leaves the
                # project's parser fingerprint at the previous capture, so a
                # later full-capture sync would skip these files on hash match
                # while stamping Project complete (Greptile, PR #3886).
                hashes[key] = cs.HASH_CACHE_UNREADABLE
            else:
                hashes[key] = hashlib.md5(data, usedforsecurity=False).hexdigest()
        for key in gone:
            hashes.pop(key, None)
        # The re-ingest ran the type checker again: a module it did not
        # finish has its files read again by the next run, as a run's do.
        self._mark_go_types_degraded_for_retry(hashes)
        self._mark_reingested_for_retry(hashes)
        self._settle_call_failures(hashes)
        if self._exposes_map_kept:
            # As at the batch commit: the cache owes the skipped cleanup.
            hashes = _unconfirmed(hashes)
        # The cache's mtime is the instant every file NOT in it was last
        # judged (`_is_already_in_sync` and the walk skip files no newer
        # than it). A write moves it to now, which would hide an edit made
        # before this call to a file this call was not told about: the next
        # update would read it as older than the cache and keep the stale
        # hash. So the previous instant is kept, and set before the cache
        # becomes visible, by the publish `run()` uses (#1646, #1700).
        # Written in place and backdated after, the cache followed a link at
        # its path, and a stop between the write and the backdate left the
        # write time on it (issue #3726). The files re-ingested here are
        # newer than that instant, so the next run re-hashes them and finds
        # them already current.
        if _publish_hash_cache(cache_path, hashes, observed_at):
            return
        self._handle_reingest_hash_publish_failure(
            cache_path, lacks_subtree_edges, bool(parsed)
        )

    def _handle_reingest_hash_publish_failure(
        self, cache_path: Path, lacks_subtree_edges: bool, has_parsed: bool
    ) -> None:
        # A failed publish leaves the previous cache whole and at its own
        # instant, as it does for `run()`. Being one call behind costs the
        # next run a re-hash of the files re-parsed here, which are newer
        # than that instant. It stays: it is the record the watcher reads to
        # retract the files under a deleted directory or a file that became
        # a link, and no later scoped call recreates a missing one
        # (Greptile and CodeRabbit, PR #3733).
        if lacks_subtree_edges and has_parsed:
            # Keep `cache_path` intact so the watcher's `indexed_files_under`
            # and `has_indexed` retain every indexed path (Greptile P1,
            # PR #3886). Drop the parser fingerprint stamp instead so the next
            # full-capture project run treats the parser state as changed and
            # re-parses every file to restore structure edges.
            stamp_path = self.state_dir / cs.PARSER_FINGERPRINT_FILENAME
            try:
                stamp_path.unlink(missing_ok=True)
            except OSError as unlink_error:
                logger.warning(
                    "Could not remove parser fingerprint {path} after hash cache publish failed ({error}); re-run a full project index once the state directory is writable to restore structure edges",
                    path=stamp_path,
                    error=unlink_error,
                )
        if not self._exposes_map_kept:
            return
        # Unless this call owes a skipped EXPOSES cleanup that only the cache
        # could record (`_unconfirmed` above): the previous one marks every
        # file confirmed, so the next run could take the in-sync path past
        # it. Fail closed: no cache costs that run a rebuild instead.
        logger.warning(
            "Could not publish {path} stamped with the observed instant; removing it so the next run rebuilds rather than trusting a cache that does not record the EXPOSES cleanup this re-ingest owes",
            path=cache_path,
        )
        try:
            cache_path.unlink(missing_ok=True)
        except OSError as unlink_error:
            logger.warning(
                "Could not remove {path} after its publish failed ({error}); it still marks every file confirmed, so the next run may treat the project as in sync and skip the EXPOSES cleanup this re-ingest owes. Delete it by hand, or re-run once the path is writable",
                path=cache_path,
                error=unlink_error,
            )

    def has_indexed(self, path: Path) -> bool:
        """Whether the last run or re-ingest indexed the file at `path`.

        Asked by the watcher about a path that is a link now (issue #2451):
        the link is not indexed, but the file it replaced was, and its nodes
        must go.
        """
        try:
            key = path.relative_to(self.repo_path).as_posix()
        except ValueError:
            return False
        return key in _load_hash_cache(self.state_dir / cs.HASH_CACHE_FILENAME)

    def indexed_files_under(self, directory: Path) -> list[Path]:
        """Files the last run or re-ingest indexed beneath `directory`.

        A deleted or moved-away directory arrives from the watcher as one
        event and its files are no longer on disk to list. The hash cache is
        the record every run and `reingest` keep of what they indexed, so it
        names exactly the files whose nodes must now go.
        """
        try:
            prefix = directory.relative_to(self.repo_path).as_posix()
        except ValueError:
            return []
        if prefix == ".":
            return []
        hashes = _load_hash_cache(self.state_dir / cs.HASH_CACHE_FILENAME)
        return [
            self.repo_path / key
            for key in sorted(hashes)
            if key.startswith(prefix + "/")
        ]

    def _require_current_capture(self) -> None:
        """Refuse a re-ingest under a selection the project no longer has."""
        if not self._capture_inherited:
            return
        try:
            saved, _, error = _project_defaults(
                self.ingestor,
                self.project_name,
                self.repo_path,
                state_dir=self.state_dir,
                single_file=False,
            )
        except Exception as exc:
            raise ReingestAborted(str(exc)) from exc
        if error is not None:
            raise ReingestAborted(error)
        if saved is not None and saved.enabled_rels != self.capture.enabled_rels:
            raise CaptureChangedError(
                ls.REINGEST_CAPTURE_CHANGED.format(project=self.project_name)
            )

    @holds_sync_lock(wait=True)
    def reingest(
        self,
        paths: Iterable[Path | str],
        deleted: Iterable[Path | str] = (),
        before_write: Callable[[], None] | None = None,
    ) -> ReingestReport:
        """Re-ingest the given files with file-scoped call resolution.

        `before_write`, when given, runs once at the exact point the prologue
        ends and the first DELETE or content write is about to be issued. A
        caller persisting recovery state uses it to record that the graph is
        about to change; if it raises, the run aborts as `ReingestAborted`
        with the graph as it was, the same as any other prologue failure
        (#1705 review). "As it was" rather than "untouched": on a fresh
        updater the prologue's structure hydration re-emits Package and
        Folder upserts, which are idempotent and change nothing a later run
        would not write identically; nothing is deleted and no definition is
        written before the hook.

        The batch incremental path already knows how to do this for the
        files a hash walk finds changed: re-parse them plus the files that
        depend on them (one level, via the graph's edges), restore every
        other inbound edge verbatim, and resolve calls only in the re-parsed
        set. This is the same recipe cut down to an explicit file list, so
        an agent's edit reaches the graph in the time it takes to parse
        those files rather than to walk and re-resolve the project (issue
        #1524). The watcher and the MCP ``reingest`` tool both run through
        here.

        ``paths`` that no longer exist on disk are treated as deleted;
        ``deleted`` names files whose removal should be applied even if a
        same-named file has since reappeared (a watch DELETE event). The old
        file's definitions go in that case, but a reappeared path that is
        still a file is re-parsed rather than retracted, so the graph ends up
        describing what is on disk (issue #1799). Paths the project's ignore
        rules exclude are reported as ``skipped`` and left out of the graph,
        as the walk would leave them.

        Waits while another writer holds the checkout's sync lock, then
        applies the change to the graph that sync finished; the lock is
        taken by `holds_sync_lock` (issue #2441).
        """
        started = time.perf_counter()
        self._reset_common_run_state()
        # A scoped re-ingest is never a full build, whatever the previous
        # run() was: failed inbound-edge capture must abort, not drop edges.
        self._is_full_build = False
        (
            self._prior_subtree_incomplete,
            self._prior_subtree_unreadable,
        ) = self._read_prior_subtree_state()
        # Per call: a caller holding this updater across many events must see
        # THIS call's answer, not the last one's.
        self.reingest_mutated = False
        self.reingest_scope = ()
        self._reingest_pinned_sources = {}
        self._python_flow_rebuilt_this_run = False
        self._flow_unreadable_py = False
        self._flow_call_sites_this_run = {}
        self._flow_reparsed_files = []
        self._forgotten_flux_claims = {}
        self._pending_flux_sweep = {}
        self._read_go_types_owed()
        present, gone, skipped = self._reingest_split(paths, deleted)
        if skipped:
            logger.warning(
                "Re-ingest skipped path(s) the ignore rules exclude: {paths}",
                paths=sorted(skipped),
            )
        skipped_js_configs = self._reingest_skipped_js_configs(skipped)
        if not present and not gone and not skipped_js_configs:
            return ReingestReport((), (), (), tuple(sorted(skipped)), 0.0)

        # Everything up to the inbound-edge capture issues no delete and no
        # content write (a fresh updater's structure hydration
        # derives the package map and emits nothing, #1872). A failure
        # there leaves the graph as it was and says so with ReingestAborted,
        # so a caller holding the updater (the MCP tool, the watcher) keeps
        # it rather than treating the graph as partially rewritten.
        # Even without a hash cache, an explicit file list can leave
        # untouched files using the saved project capture selection.
        if self._settings_read_error is not None:
            raise ReingestAborted(self._settings_read_error)
        self._require_current_capture()
        try:
            self._hydrate_for_reingest()
            # Generated-source roots and the delombok overlay are per-run inputs;
            # a watcher's updater lives across many events, so refresh them per
            # call (the batch path does the same through _delombok_stale_keys).
            self._register_generated_sources()
            cache_path = self.state_dir / cs.HASH_CACHE_FILENAME
            hashes = _load_hash_cache(cache_path)
            self._js_ts_judged = dict(hashes)

            existing_paths = self._existing_module_paths()
            if existing_paths is None:
                # The sink claims a query surface but the read failed: the taken
                # qns are unknown, and seeding nothing would let a re-parsed
                # file claim a qn the graph already holds. Abort before any
                # delete, as the inbound-edge capture does.
                raise RuntimeError(ls.REINGEST_MODULE_PATHS_UNKNOWN)
            graph_paths = set(existing_paths)
            known_paths = hashes.keys() | graph_paths
            # Same-stem reconciliation, as the batch path does it (issue #1569):
            # a stem with a sibling added or deleted by this call is in flux, its
            # on-disk survivors re-parse unseeded, and the module-qn map is
            # seeded from the graph for everything else so the disambiguator
            # sees the taken qns on a fresh updater.
            flux_stems, survivors = self._reingest_flux_survivors(
                present, gone, known_paths
            )
            self._seed_module_qns_from_graph(graph_paths - set(gone), flux_stems)
            # A gone file seeds regardless: its map entry is what the state drop
            # below keys on to free its qn and forget its rehydrated form.
            self._seed_module_qns_from_graph(set(gone) & graph_paths, frozenset())

            # A directory that gained or lost a package indicator changes the
            # container every file under it hangs off, so those files re-parse
            # too and the stale node of the other kind is pruned below.
            flipped_dirs, flip_siblings = self._reingest_package_flip(present, gone)
            survivors.update(flip_siblings)
            waiting = self.ast_grep_tier.import_waiters(
                (graph_paths - set(gone)) | set(present),
                {*present, *gone},
                self.ingestor,
            )
            survivors.update({key: self.repo_path / key for key in waiting})

            held = self._reingest_interface_stable(
                present, hashes, flux_stems, flipped_dirs
            )
            created = {key for key in present if key not in hashes}
            # Before the dependents, which they join as targets, as a sync
            # does: a file whose names move with this call's files re-parses
            # with them, and its callers with it (#3947).
            named = self._reingest_name_partners(present, gone, survivors, known_paths)
            affected = self._reingest_dependents(
                {**present, **survivors, **named},
                gone,
                created=created,
                stable=held,
                extra_config_keys=skipped_js_configs,
            )
            affected.update(named)
            # Go's same-folder rule names the files beside the changed ones
            # from the walk when Go's index is the engine's.
            go_walked = self._reingest_go_walk(present)
            affected.update(
                self._reingest_go_package_files(
                    {*present, *gone, *survivors, *affected}, go_walked
                )
            )
            reingest_flow_cache: dict[str, tuple[bytes, FileFlowFunctions | None]] = {}

            def read_reingest_flow(key: str, path: Path) -> bytes | None:
                return self._pin_reingest_overlay(
                    self._reingest_pinned_sources, key, path
                )

            affected.update(
                self._reingest_callable_flow_closure(
                    present,
                    gone,
                    {**survivors, **affected},
                    self._flow_changed_keys(
                        present,
                        held,
                        created,
                        read_bytes=read_reingest_flow,
                        known=reingest_flow_cache,
                    ),
                    held=held,
                    known=reingest_flow_cache,
                    walked=go_walked,
                )
            )
            # Walk order, as the batch path re-parses (issue #1569): the first
            # same-stem sibling parsed claims the bare module qn, so a header
            # found before its dependent source file would take the qn a clean
            # index gives the source.
            reparse = dict(
                sorted(
                    {**present, **survivors, **affected}.items(),
                    key=lambda item: walk_position(item[0]),
                )
            )
            # Before the scope is published, before_write runs, or edges are
            # captured: a Go package the engine could not read ahead, or read
            # other bytes of than the re-parse takes, is left alone, so both
            # the published scope and the edge captures match what this call
            # will rewrite, and any capture failure aborts before writing.
            go_walked, reparse = self._reingest_prepare_go_ahead(
                go_walked, reparse, hashes
            )
            all_keys = sorted({*reparse, *gone})
            self._require_flow_state_for_reingest(all_keys, hashes)
            js_ts_walked, python_walked = self._read_js_ts_and_python_ahead_of_reingest(
                reparse, all_keys, skipped_js_configs, go_walked, graph_paths
            )
            captured = self._capture_inbound_edges(all_keys)
            captured_trace = self._capture_trace_edges(all_keys)
            prefetched_php_paths = self._prefetch_php_route_module_paths(all_keys, gone)
            # Here, still reading, so a mark it cannot make aborts with the
            # graph as it was (#3985 review). A refusal by `before_write`
            # leaves the marks, which cost the next sync a re-parse and
            # nothing more.
            self._checkpoint_unchanged_reparse(
                cache_path, reparse.keys() - present.keys()
            )
        except Exception as exc:
            self._forget_go_rows()
            self._forget_js_ts_rows()
            self._forget_python_rows()
            self._reingest_pinned_sources = {}
            raise ReingestAborted(str(exc)) from exc
        # The caller's last word before the first write. Still inside the
        # read-only prologue: a refusal here leaves the graph exactly as it
        # was, and `reingest_mutated` stays False so the caller classifies
        # it as "nothing changed". The scope is published first so the hook
        # can read what this call is about to replace (issue #1718).
        self.reingest_scope = tuple(all_keys)
        try:
            if before_write is not None:
                before_write()
        except Exception as exc:
            self._forget_go_rows()
            self._forget_js_ts_rows()
            self._forget_python_rows()
            self._reingest_pinned_sources = {}
            raise ReingestAborted(str(exc)) from exc
        finally:
            # Published for the hook only: the declaration promises an empty
            # scope outside a call, and a long-lived updater (the watcher,
            # the MCP server) would otherwise carry the last call's keys into
            # whatever reads it next (bot review, #1718).
            self.reingest_scope = ()
        # Past this point the run WILL issue deletes and writes. Callers that
        # persist recovery state need to know whether a failure left the graph
        # untouched or partial, and classifying by exception TYPE is not
        # enough: a future abort raised mid-run would be misread as "nothing
        # changed" and clear a marker that is protecting a partial graph
        # (#1705 review, round 7). This flag records what actually happened.
        self.reingest_mutated = True
        self._reparsed_file_keys = set(all_keys)
        # Go's part of the re-ingest is the engine's, as a run's is: its index
        # of every walked Go file at stage 6, its link, and its calls of the
        # re-parsed ones (go_engine.py).
        self._go_engine_files = go_walked
        self._js_ts_engine_walk = js_ts_walked
        self._js_ts_walk_hashes = None
        self._python_engine_walk = python_walked

        # Past the caller's refusal point, so this may finally WRITE. Re-deriving
        # the structure updates `structural_elements` and emits the container
        # node of the new kind; the sibling re-parse below re-points the
        # containment edges onto it, and `_prune_flipped_containers` removes
        # the node of the old kind once both have happened.
        # New directories first: their container has to exist before the
        # re-parse writes containment edges out of it.
        # A directory with no container yet only needs deriving. One whose
        # recorded kind DIVERGED from disk also needs its stale node pruned,
        # or the derivation emits the new kind beside the old one -- the very
        # duplicate identity this path exists to prevent. Pruning is what
        # `flipped_dirs` already means, so it joins that set rather than
        # getting a second, parallel mechanism to keep in step.
        new_dirs, diverged_dirs = self._uncontained_dirs(present)
        flipped_dirs |= diverged_dirs
        if scope := (new_dirs | diverged_dirs):
            self.factory.structure_processor.identify_structure(only=scope)
        if flipped_dirs:
            # Scoped to the flipped directories and their CHILDREN, never
            # their ancestors -- see `_flip_derivation_scope` for both halves
            # of that rule.
            #
            # Scoped at all because the unrestricted walk emits a node for
            # every directory that changed on disk since the last derivation,
            # so an unrelated directory whose indicator was removed elsewhere
            # gained a second container identity beside the one it already
            # had (Greptile, PR #1835).
            self.factory.structure_processor.identify_structure(
                only=self._flip_derivation_scope(flipped_dirs)
            )
        if js_ts_walked is not None:
            self._js_ts_walk_hashes = self._reingest_js_ts_walk_hashes(
                hashes, reparse, gone, skipped_js_configs
            )
        self._interrupted_trace_edges = load_trace_edges(
            _trace_carry_file(self.state_dir, self.project_name)
        )
        self._save_captured_trace_edges(captured_trace, gone.keys())
        # Build the File rows for every file about to re-parse BEFORE deleting
        # stale subtrees, matching the batch path so a failure here leaves the
        # existing subtrees and inbound edges intact (#3766).
        self.factory.structure_processor.settle_file_rows(list(reparse.values()))
        if reparse and self._capture_lacks_subtree_edges():
            # Record incomplete capture before deleting and recreating
            # definitions without structure edges, so even an interrupted
            # re-ingest leaves Project.captured_relationships honest
            # (Greptile, PR #3886).
            self._stamp_incomplete_capture()
            self.ingestor.flush_all()
        self._reingest_delete(reparse, gone, hashes)
        self._resync_dependencies((*reparse, *gone), reparse)
        self.factory.import_processor.reset_java_path_caches(
            (known_paths - gone.keys()) | present.keys()
        )
        with self._settling_a_reparse(
            cache_path, captured, captured_trace, gone.keys()
        ):
            parsed = self._reingest_reparse(reparse, gone)
            self.ast_grep_tier.finish_imports()
            self.factory.structure_processor.file_rows.clear()
            self._finish_manifests()
            # After BOTH seed calls and after the re-parse, so a re-parsed
            # file's own entry is exempt while its Module node is still
            # unflushed (issue #1712). The exemption is the paths THIS call
            # re-parsed, not `_parsed_files`: that field accumulates here on
            # purpose, since `_hydrate_for_reingest` reads it as a liveness
            # proxy, so the default would exempt everything the process has
            # ever parsed and the map would never shrink on the retained
            # updater this fix exists for.
            self._prune_stale_seeded_module_qns(set(reparse.values()))
            if self._js_resolution_rules_refreshed:
                self._merge_js_ts_walk_excluded_hashes(
                    self._js_excluded_config_hashes()
                )
            self._merge_js_ts_walk_excluded_hashes(
                self.factory.import_processor.js_observed_config_digests()
            )
            self._reingest_resolve(
                reparse,
                captured,
                refresh_php=any(key.endswith(cs.EXT_PHP) for key in (*reparse, *gone)),
                prefetched_php_paths=prefetched_php_paths,
                config_changed=any(is_route_config(Path(key)) for key in all_keys),
            )
        # AFTER the re-parse, never before: the surviving node of the correct
        # kind and its re-pointed containment edges are written by the parse
        # above, so pruning first would delete the old node while every edge
        # still hung off it and leave the files unparented in between.
        self._prune_flipped_containers(flipped_dirs)
        # BEFORE the hash commit, matching `run()`, which does both passes
        # ahead of its cache write. `_reingest_update_hashes` saves the hash
        # cache to disk, which records these files as indexed; queueing the
        # rebuilt finding and link writes after it meant an interruption in
        # between left caches claiming the files were done while those writes
        # never landed -- and the next run would skip them as unchanged
        # (raised in review of #1852).
        self._reingest_rebuild_findings(reparse)
        resolved = self._link_endpoint_resources()
        self._refresh_source_facts()
        self._refresh_deployment(resolved)
        # Unconditionally, because neither post-pass guarantees one:
        # `_reingest_rebuild_findings` only QUEUES its nodes and edges, and
        # `_link_endpoint_resources` returns early when RESOLVES_TO is
        # disabled or the ingestor cannot query, so on those paths nothing
        # flushes what the rebuild queued. The hash cache below records these
        # files as current, and a later run would take the in-sync path and
        # skip the post-passes entirely -- so an unflushed queue here is lost
        # for good rather than retried (raised by CodeRabbit on #1852).
        self.ingestor.flush_all()
        # Nothing parses a file of this call any more.
        self._python_sources = {}
        self._retry_unread_js_configs()
        # A file the engine holds no read of wrote no rows: not current.
        unread_ahead = self._unread_ahead()
        self._mark_unreadable_for_retry(sorted(unread_ahead))
        self._persist_flow_state(
            self._build_updated_flow_state(
                {*gone.keys(), *(reparse.keys() - parsed.keys()), *unread_ahead},
                is_full_build=False,
            )
        )
        self._reingest_update_hashes(cache_path, hashes, reparse, parsed, gone)
        self._keep_python_layout()
        self._reingest_refresh_js_config_hashes((*present, *gone, *skipped_js_configs))

        report = ReingestReport(
            # `parsed`, not `present`: a file that became unreadable between
            # the split and the read never re-entered the graph, and its old
            # entities were already deleted. Reporting it as re-parsed would
            # tell the caller the graph holds something it does not. Nor is a
            # file the engine could not read ahead, which no rows wrote back;
            # the hand-back marked it for the next run.
            reparsed=tuple(sorted(present.keys() & parsed.keys() - unread_ahead)),
            # Survivors of a stem in flux re-parsed with the dependents and
            # are reported with them: the caller sees every file this call
            # touched, excluding any dependents deferred for retry.
            affected=tuple(sorted(({*affected, *survivors}) - unread_ahead)),
            removed=tuple(sorted(gone)),
            skipped=tuple(sorted(skipped)),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            # Left as the graph held them: a caller that re-ingests them once
            # the engine reads them alike need not wait for the next sync.
            deferred=tuple(sorted(unread_ahead)),
        )
        self._warn_missing_grammars()
        self.ast_grep_tier.warn_unparsed()
        logger.info(
            "Re-ingested {reparsed} file(s) (+{affected} dependent, -{removed} removed) in {ms} ms",
            reparsed=len(report.reparsed),
            affected=len(report.affected),
            removed=len(report.removed),
            ms=round(report.elapsed_ms, 1),
        )
        return report

    def _reingest_rebuild_findings(self, reparse: dict[str, Path]) -> None:
        """Re-run the finding analysis for the RE-PARSED modules only.

        `CYPHER_DELETE_MODULE` takes a re-parsed Module's finding nodes
        (`HAS_SMELL`, `HAS_VULNERABILITY`, `IMPLEMENTS_PATTERN`) with it
        (issue #2536), and without this pass nothing wrote them again until
        the next full `update_repository` (issue #1670). A re-ingested file
        therefore lost its findings and stayed lost, which reads as "this
        file is clean".

        Scoped rather than repo-wide, because the full pass is not cheap
        enough to run on every re-ingest -- the other option the issue
        offers. Measured over this repo's own parser tree: 1.001s for 125
        modules against 0.001s for one, so the full pass would dominate a
        scoped re-ingest and grow with the repository rather than with the
        change. The analyzer already takes a module map, so the scope is the
        argument and needs no new machinery.
        """
        touched = set(reparse.values())
        scoped = {
            module_qn: path
            for module_qn, path in self._analysable_modules().items()
            if path in touched
        }
        if scoped:
            self.finding_analyzer.analyze(scoped)

    def _analysable_modules(self) -> dict[str, Path]:
        """Every module the findings pass can analyse: the definition pass's
        and the ast-grep tier's, whose Ruby files the shipped rule packs
        cover (issue #2781)."""
        return {
            **self.ast_grep_tier.module_qn_to_file_path,
            **self.factory.definition_processor.module_qn_to_file_path,
        }

    def _reanchor_glosses(self) -> None:
        """Re-attach this project's Glosses to the definitions their own records
        name, then grade them.

        A gloss lives only in the graph, so a rebuild that deletes and
        recreates a definition, or an inbound-edge capture that could not be
        read, would otherwise leave the note unattached and the next sweep
        would delete it. The note records its subject and mentions by
        qualified name, and this rebuilds the edges from that record after
        every sync (issue #1808). Never raises: the sync has already landed,
        and an unattached note is recoverable by the next run, so a failure
        here is logged rather than reported as a failed sync.
        """
        if not isinstance(self.ingestor, QueryProtocol):
            return
        try:
            # Only this project's definitions changed (issue #3236).
            scope = self._gloss_scope(self.ingestor.fetch_all)
            # First the notes whose definition this run renamed: by name they
            # would go to whatever holds the old one now.
            renamed_mentions = follow_renames(
                self.ingestor.fetch_all,
                self.ingestor.execute_write,
                scope,
                self._note_places,
            )
            self._note_places = []
            self.ingestor.execute_write(cq.CYPHER_REANCHOR_GLOSSES, scope)
            # A note whose name did not come back is placed by content hash
            # (MOVED) or marked AMBIGUOUS / LOST. Before the mentions restore,
            # so a note that moved gets its MENTIONS edges back this run.
            repair_unanchored(
                self.ingestor.fetch_all,
                self.ingestor.execute_write,
                self._read_project_source,
                project_name=self.project_name,
            )
            # Mentions are placed the way the subject was: by name while the
            # name holds the recorded code, else by hash or quote, else
            # listed as lost rather than dropped or handed to a newcomer.
            repair_mentions(
                self.ingestor.fetch_all,
                self.ingestor.execute_write,
                self._read_project_source,
                project_name=self.project_name,
                renamed=renamed_mentions,
            )
            # Then grade: the subject's `anchor_hash` was just re-emitted by
            # the parse, so comparing it with the note's recorded hash here
            # is what makes a note about changed code read STALE.
            self.ingestor.execute_write(cq.CYPHER_GRADE_GLOSS_ANCHORS, scope)
        except Exception as error:  # noqa: BLE001 -- see docstring
            logger.warning(
                f"Could not re-attach Gloss notes to their symbols after the sync: {error}. Unattached notes are re-attached by the next run."
            )

    def _read_project_source(self, project_name: str, path: str) -> ParsedSource | None:
        """A file of THIS updater's project, parsed, for the gloss quote tier.

        Another project's definition carries a relative path that may exist
        under this checkout too and would read the wrong file, so a note
        about another project gets no source here (the `source_root_for`
        rule). A path that escapes the root, or cannot be read, is None.
        """
        if project_name != self.project_name:
            return None
        target = self.repo_path / path
        try:
            text = (
                read_checkout_bytes(self.repo_path, target, allow_in_root_symlinks=True)
                .decode(cs.ENCODING_UTF8, errors="replace")
                .replace("\r\n", "\n")
                .replace("\r", "\n")
            )
        except OSError:
            return None
        return ParsedSource(text, parse_source(self.parsers, target, text))

    def _prune_orphan_nodes(self) -> None:
        """Remove graph nodes whose files/folders no longer exist on disk."""
        if not isinstance(self.ingestor, QueryProtocol):
            return
        if self._single_file is not None:
            # A single-file run walked one file and cannot say what the
            # project still holds, exactly as it cannot speak for the
            # project's file set (`deleted_keys`) or its exclusion set (the
            # stamp in `run`). The prune is a whole-project claim: it deletes
            # every node whose path is absent from disk, on the premise that
            # a full walk established which paths those are.
            #
            # Left unguarded it did not merely over-reach, it emptied the
            # graph (issue #1756). At the time `repo_path` was the TARGET'S
            # PARENT, so `pkg/module_a.py` made it `pkg/` and every module's
            # relative path resolved against the wrong root: `root_module.py`
            # was tested as `pkg/root_module.py`, found absent, and deleted.
            # Modules are the worst case because
            # CYPHER_ALL_MODULE_PATHS_INTERNAL returns no `absolute_path`, so
            # the containment gate that spares out-of-repo File and Folder
            # rows never runs for them.
            #
            # #1775 fixed that misrooting: `repo_path` is now the project
            # root whenever an ancestor holds the hash cache or a `.git`.
            #
            # That removes the MEASURED cause of #1756 rather than the guard's
            # justification. Two things were checked while looking at #1776:
            #
            # * the path test now agrees with disk truth -- on a correctly
            #   rooted single-file run, surviving siblings survive and only a
            #   genuinely absent path is selected;
            # * `packages_now` is NOT a partial-walk artefact either, because
            #   `identify_structure` rglobs the whole of `repo_path`
            #   independently of which FILES are parsed. An earlier version of
            #   this comment claimed the opposite; a test written to pin that
            #   claim failed, which is how the error was found.
            #
            # So the guard is now conservative rather than load-bearing, and
            # narrowing it is #1776. It is kept because "conservative" is the
            # right default for a whole-project delete, and because the
            # premise above is worth re-measuring against a live database
            # before acting on it -- these observations come from the
            # emulated store, which models fewer node kinds than production.
            logger.info(
                "Single-file run: skipping the orphan prune, which can only speak for a full project walk."
            )
            # The two sweeps below still run. Unlike the path-keyed loop they
            # take no path and no project: each deletes only nodes with zero
            # inbound edges, so a partial walk cannot make them over-delete.
            # And a single-file run DOES orphan them -- it deletes and
            # re-ingests its target's entities, which is exactly what strands
            # an ExternalModule whose import was removed or a Resource whose
            # endpoint was (#1756 review).
            self.ingestor.execute_write(cs.CYPHER_DELETE_ORPHAN_EXTERNAL_MODULES)
            prune_unanchored_resources(self.ingestor)
            return

        logger.info("--- Pruning orphan nodes from graph ---")
        total_pruned = 0
        tally = _PruneTally()

        repo_abs = self.repo_path.resolve().as_posix()
        # Scoped to this repository or project: unscoped, the reads pulled
        # every node of every project in the shared graph on each sync with
        # changes (issue #2405). The rows they no longer return were all
        # skipped below anyway, as outside the repository or not owned.
        repo_scope = self._repo_scope_params(repo_abs)
        project_scope: PropertyParams = {
            cs.KEY_PROJECT_NAME: self.project_name,
            cs.KEY_PROJECT_PREFIX: f"{self.project_name}{cs.SEPARATOR_DOT}",
        }
        prune_specs: list[tuple[str, PropertyParams, str, str]] = [
            (cs.CYPHER_REPO_FILE_PATHS, repo_scope, cs.CYPHER_DELETE_FILE, "File"),
            (
                cs.CYPHER_PROJECT_PRUNABLE_MODULES,
                project_scope,
                cs.CYPHER_DELETE_MODULE,
                "Module",
            ),
            (
                cs.CYPHER_REPO_FOLDER_PATHS,
                repo_scope,
                cs.CYPHER_DELETE_FOLDER,
                "Folder",
            ),
            (
                cs.CYPHER_PROJECT_PACKAGE_PATHS,
                project_scope,
                cs.CYPHER_DELETE_PACKAGE_BY_QN,
                "Package",
            ),
        ]
        # A directory is represented by exactly one of Folder and Package,
        # decided by identify_structure this run; the node of the other kind
        # is stale even though the directory exists (issue #1570).
        structure = self.factory.structure_processor.structural_elements
        packages_now = {rel.as_posix() for rel, qn in structure.items() if qn}
        # Every directory this run's walk admitted. One still on disk but now
        # excluded (`.cgrignore`, `--exclude`) is not among them, and a fresh
        # index of the tree has no node for it (issue #2884).
        directories_now = {rel.as_posix() for rel in structure}

        read_failed = False
        for query_all, scope, delete_query, label in prune_specs:
            try:
                rows = self.ingestor.fetch_all(query_all, scope)
            except Exception:
                # A graph that cannot be read cannot be pruned safely; the
                # next healthy run sweeps whatever this one left behind.
                logger.warning(ls.PRUNE_QUERY_FAILED, label=label)
                read_failed = True
                continue
            orphans = self._orphan_rows(
                rows, label, repo_abs, (packages_now, directories_now), tally
            )
            total_pruned += self._delete_orphans(
                self.ingestor, orphans, label, delete_query
            )

        # Rows left for the next healthy run are only swept by one that
        # actually prunes, so owe it through a marker the in-sync fast path
        # refuses on (CodeRabbit, PR #2125).
        self._record_prune_pending(read_failed or tally.registry_skipped > 0)
        if read_failed:
            # The same outage that broke the path reads would break (or act
            # on stale state through) the cleanup below; leave everything
            # for the next healthy run.
            return

        total_pruned += self._sweep_legacy_file_identities()

        # Drop external import-target modules that no module imports anymore,
        # e.g. an imported name renamed/removed on an incremental rebuild.
        self.ingestor.execute_write(cs.CYPHER_DELETE_ORPHAN_EXTERNAL_MODULES)

        # Drop shared Resource nodes whose component no longer reaches any
        # code node, e.g. an endpoint whose route changed on a rebuild.
        prune_unanchored_resources(self.ingestor)

        if tally.registry_skipped:
            logger.warning(
                "Project registry unreadable; left {count} qualified-name rows unpruned so a project whose name extends this one keeps its nodes. The next healthy run prunes them.",
                count=tally.registry_skipped,
            )
        if total_pruned:
            logger.info(
                "Pruning complete. Removed {count} orphan nodes.", count=total_pruned
            )
        else:
            logger.info("No orphan nodes found. Graph is clean.")

    def _orphan_rows(
        self,
        rows: list[ResultRow],
        label: str,
        repo_abs: str,
        structure_now: _StructureNow,
        tally: _PruneTally,
    ) -> list[_Orphan]:
        """Every orphan among one label's rows."""
        orphans = []
        for r in rows:
            orphan = self._orphan_row(r, label, repo_abs, structure_now, tally)
            if orphan is not None:
                orphans.append(orphan)
        return orphans

    def _orphan_row(
        self,
        r: ResultRow,
        label: str,
        repo_abs: str,
        structure_now: _StructureNow,
        tally: _PruneTally,
    ) -> _Orphan | None:
        """One row's node, when it is an orphan."""
        path = r.get("path")
        if not isinstance(path, str) or not path:
            return None
        if _is_inline_module_path(path):
            return None
        abs_path = r.get("absolute_path")
        qn = r.get("qualified_name", "")
        if self._foreign_row(path, abs_path, repo_abs):
            return None
        # The root directory's own node is qualified as exactly the
        # project name, with no dot: testing only the dotted prefix
        # dropped it here and let a stale root Package survive beside
        # the Folder that replaced it. `_package_paths` reads these
        # same rows and admits both forms; the two must agree.
        # Ownership, not the prefix: `svc.` prefixes `svc.v2`'s rows
        # too, and a file only `svc.v2` holds is absent from `svc`'s
        # tree, so the prefix rule pruned it (issue #1985).
        # With the registry unread `_owns` degrades to that same
        # prefix rule, so a row it cannot place is left for the next
        # healthy run, which prunes the whole project again
        # (CodeRabbit, PR #2125). Path-keyed rows carry no qn and
        # still prune.
        if isinstance(qn, str) and qn:
            owned = self._owns(qn)
            if self._registry_unread:
                tally.registry_skipped += 1
                return None
            if not owned:
                return None
        key = self._stale_orphan_key(path, abs_path, label, structure_now)
        if key is None:
            return None
        read_at = abs_path if isinstance(abs_path, str) and abs_path else key
        # Package rows are read by qualified name, and one is deleted by it:
        # two can share an absolute path (issue #2451).
        if label == cs.NodeLabel.PACKAGE and isinstance(qn, str) and qn:
            return _Orphan(path, qn, read_at)
        return _Orphan(
            path, key, read_at, self._unadmitted_folder(path, label, structure_now)
        )

    def _unadmitted_folder(
        self, path: str, label: str, structure_now: _StructureNow
    ) -> bool:
        """Whether a stale Folder's directory is on disk, out of this walk only.

        Every project over these files reads the same disk, so a directory
        that is gone or turned into a package is stale for all of them. Each
        has its own walk, though: one checkout indexed under two names, or a
        project nested in another, can admit what this one excludes.
        """
        _packages_now, directories_now = structure_now
        return (
            label == cs.NodeLabel.FOLDER
            and path not in directories_now
            and not _vanished(self.repo_path / path)
        )

    def _foreign_row(
        self, path: str, abs_path: ResultValue | None, repo_abs: str
    ) -> bool:
        """Whether a row's node lies outside this repository, not this prune's.

        Component-aware containment: a bare prefix test would also match a
        sibling root such as <repo>-old (issue #897). A node a build before
        #2451 derived through one of this repository's own links carries its
        target's path, outside for an outside link; the link places it here,
        and nothing derives it any more. Unless that path is `<root>/<path>`:
        that is the node another checkout under this project name writes for
        its own directory at the same relative path, and the upsert shares
        one node between the two, so that checkout's stays even when this
        repository's link points at it (#2451 review).
        """
        if not isinstance(abs_path, str) or not self._outside_repo_row(
            abs_path, repo_abs
        ):
            return False
        if not path_utils.is_symlink_entry(self.repo_path / path):
            return True
        return abs_path.endswith(f"{cs.SEPARATOR_SLASH}{path}")

    @staticmethod
    def _outside_repo_row(abs_path: str, repo_abs: str) -> bool:
        """Whether a row's absolute path lies outside this repository."""
        return not (abs_path == repo_abs or abs_path.startswith(repo_abs + "/"))

    @staticmethod
    def _repo_scope_params(repo_abs: str) -> PropertyParams:
        return {cs.KEY_REPO_ROOT: repo_abs, cs.KEY_REPO_PREFIX: repo_abs + "/"}

    def _left_alone_at(self, path: str) -> bool:
        """Whether `path`, from the root, is a Go file this run left alone as
        the engine read its package apart ahead of pass 2, or a folder that
        holds one (`_leave_go_packages_read_apart_alone`). Its subtree and
        what hangs on it stay through the run however long it is out of
        reach; its unreadable mark has the next sync re-parse it, or delete
        it if it is gone for good."""
        prefix = path + cs.SEPARATOR_SLASH
        return any(key == path or key.startswith(prefix) for key in self._go_left_alone)

    def _holds_left_alone(self, path: str) -> bool:
        """Whether the directory at `path`, from the root, directly holds a Go
        file this run left alone (`_left_alone_at`). The file's Module and
        File hang off the directory's node until a run re-parses the file,
        so a node of the kind the directory no longer is stays through the
        run: deleted, it would take the file's containment with it until
        then. The file's retry mark has the next sync re-parse it under the
        new node, and that sync's prune drops the old one."""
        return any(Path(key).parent.as_posix() == path for key in self._go_left_alone)

    def _stale_orphan_key(
        self,
        path: str,
        abs_path: ResultValue | None,
        label: str,
        structure_now: _StructureNow,
    ) -> str | None:
        """The delete key of a node that is stale or whose path is gone."""
        packages_now, directories_now = structure_now
        # Whatever kind its directory is now, a container still holds the Go
        # files the run left alone, until a sync re-parses them.
        holds_left_alone = label in (
            cs.NodeLabel.FOLDER,
            cs.NodeLabel.PACKAGE,
        ) and self._holds_left_alone(path)
        stale_kind = not holds_left_alone and (
            (
                label == "Folder"
                and (path in packages_now or path not in directories_now)
            )
            or (label == "Package" and path not in packages_now)
            # No node is derived at a link's path any more (issue #2451). A
            # Folder is exempt: one is keyed on its absolute path, and a link
            # to a directory shared its target's node.
            or (
                label != "Folder" and path_utils.is_symlink_entry(self.repo_path / path)
            )
            # The walk no longer enters `.git`, `.hg` or `.svn` unless a `!`
            # line names a path through it, but a graph indexed before that
            # rule holds Folders there whose directories still exist (issue
            # #3642). The rule is in the parser fingerprint's inputs, so the
            # first sync after the upgrade re-parses and reaches this prune.
            or (
                label == cs.NodeLabel.FOLDER
                and path_utils.has_unrescued_vcs_part(
                    tuple(path.split(cs.SEPARATOR_SLASH)), self.unignore_paths
                )
            )
        )
        # `_vanished`, not `exists()`: since 3.12 `Path.exists()`
        # re-raises PermissionError instead of reading it as
        # absence, so a link whose target sits behind an
        # unreadable directory aborted the whole run HERE -- after
        # the unreadable branch had marked it for retry but before
        # that marker could commit, so the retry this PR adds never
        # landed (bot review on PR #1993).
        if stale_kind or (
            _vanished(self.repo_path / path) and not self._left_alone_at(path)
        ):
            # File/Folder deletes key on the absolute path: a sibling
            # project's node can share the relative path (issue #897).
            return (
                abs_path
                if isinstance(abs_path, str) and abs_path
                else (self.repo_path / path).resolve().as_posix()
            )
        return None

    def _delete_orphans(
        self,
        ingestor: QueryProtocol,
        orphans: list[_Orphan],
        label: str,
        delete_query: str,
    ) -> int:
        """Delete one label's orphans; how many were deleted."""
        if orphans:
            logger.info(
                "Found {count} orphan {label} nodes to remove",
                count=len(orphans),
                label=label,
            )
            for orphan in orphans:
                logger.debug(ls.PRUNE_DELETING, label=label, path=orphan.path)
                if delete_query == cs.CYPHER_DELETE_MODULE:
                    # Module deletes are project-scoped; a sibling
                    # project's module can share the relative path.
                    self._delete_module_entities(orphan.path)
                elif delete_query == cs.CYPHER_DELETE_PACKAGE_BY_QN:
                    self._delete_package(ingestor, orphan.key, orphan.absolute_path)
                elif orphan.unadmitted:
                    self._release_entry(ingestor, orphan.key, cs.NodeLabel.FOLDER)
                else:
                    ingestor.execute_write(delete_query, {cs.KEY_PATH: orphan.key})
        return len(orphans)

    def _release_entry(
        self, ingestor: QueryProtocol, absolute_path: str, label: cs.NodeLabel
    ) -> None:
        """Release this project's claim, deleting only an unshared entry."""
        params: PropertyParams = {
            cs.KEY_PATH: absolute_path,
            cs.KEY_PROJECT_NAME: self.project_name,
            cs.KEY_PROJECT_PREFIX: f"{self.project_name}{cs.SEPARATOR_DOT}",
        }
        if label == cs.NodeLabel.FOLDER:
            ingestor.execute_write(cq.CYPHER_RELEASE_FOLDER, params)
            ingestor.execute_write(cq.CYPHER_DELETE_UNCLAIMED_FOLDER, params)
        else:
            ingestor.execute_write(cq.CYPHER_RELEASE_FILE, params)
            ingestor.execute_write(cq.CYPHER_DELETE_UNCLAIMED_FILE, params)

    def _delete_package(
        self, ingestor: QueryProtocol, qualified_name: str, absolute_path: str
    ) -> None:
        """Delete one orphan Package of this project, as the prune read it.

        A project name that two checkouts share puts both on one Package
        node, holding the path of whichever wrote it last; only the absolute
        path the prune judged (in this repository, or behind one of its own
        links) may be deleted, so the other checkout's stays (#2451 review).
        """
        ingestor.execute_write(
            cs.CYPHER_DELETE_PACKAGE_BY_QN,
            {
                cs.KEY_QUALIFIED_NAME: qualified_name,
                cs.KEY_PROJECT_NAME: self.project_name,
                cs.KEY_PROJECT_PREFIX: f"{self.project_name}{cs.SEPARATOR_DOT}",
                cs.KEY_ABSOLUTE_PATH: absolute_path,
            },
        )

    def _sweep_legacy_file_identities(self) -> int:
        """Delete legacy target-resolved File records, sparing shared keys.

        Legacy pre-GHSA-85gg File nodes were keyed on an external symlink's
        dereferenced TARGET, outside the repository, where the containment
        gate would leak them forever. A key that disagrees with the identity
        derivable from the relative path is such a record; one that agrees
        is a file under a symlinked ancestor directory, legitimate under the
        current scheme (issue #1156). File nodes MERGE globally on
        absolute_path, so the stale key can be the very node another project
        legitimately owns (its repo contains the old link's target); any
        container from outside this repository vetoes the delete.

        Candidates are only out-of-repo Files this project's own containers
        hold, and their containers are read in one query. Every other
        project's File used to be a candidate, each vetoed after its own
        round trip: 5,697 of them for a one-line edit (issue #2405).
        """
        if not isinstance(self.ingestor, QueryProtocol):
            return 0
        repo_abs = self.repo_path.resolve().as_posix()
        try:
            rows = self._graph_rows(
                cs.CYPHER_PROJECT_OUTSIDE_FILE_KEYS,
                {
                    **self._repo_scope_params(repo_abs),
                    cs.KEY_PROJECT_NAME: self.project_name,
                },
            )
        except Exception:
            logger.warning(ls.PRUNE_QUERY_FAILED, label="legacy File identities")
            return 0
        candidates = [
            (path, abs_path)
            for row in rows
            if isinstance(path := row.get(cs.KEY_PATH), str)
            and path
            and isinstance(abs_path := row.get(cs.KEY_ABSOLUTE_PATH), str)
            and abs_path
            and abs_path != cached_file_identity_posix(self.repo_path / path)
        ]
        if not candidates:
            return 0
        owned = self._file_keys_owned_only_by_this_project(
            [abs_path for _path, abs_path in candidates], repo_abs
        )
        swept = 0
        for path, abs_path in candidates:
            if abs_path not in owned:
                continue
            logger.debug(ls.PRUNE_DELETING, label="File", path=path)
            self.ingestor.execute_write(cs.CYPHER_DELETE_FILE, {cs.KEY_PATH: abs_path})
            swept += 1
        if swept:
            logger.info(
                "Swept {count} legacy target-resolved File record(s)", count=swept
            )
        return swept

    def _file_keys_owned_only_by_this_project(
        self, keys: list[str], repo_abs: str
    ) -> set[str]:
        """The keys whose every container is this project's, with at least
        one. A sibling project's node can share both the key and the relative
        path (issue #897), and a node whose containers are missing or
        unreadable offers no evidence of sole ownership, so both veto the
        sweep.
        """
        try:
            rows = self._graph_rows(
                cs.CYPHER_FILE_CONTAINERS, {cs.CYPHER_PARAM_PATHS: keys}
            )
        except Exception:
            # Unreadable ownership is unknown ownership: never delete a
            # globally merged key on a failed read, and never let the
            # failure escape mid-update.
            logger.warning(ls.PRUNE_QUERY_FAILED, label="File containers")
            return set()
        containers: dict[str, list[ResultRow]] = {}
        for row in rows:
            key = row.get(cs.KEY_FILE_KEY)
            if isinstance(key, str):
                containers.setdefault(key, []).append(row)
        return {
            key
            for key, found in containers.items()
            if all(self._container_is_ours(row, repo_abs) for row in found)
        }

    def _container_is_ours(self, row: ResultRow, repo_abs: str) -> bool:
        """Whether one container row proves THIS project's ownership.

        A foreign Project or Folder, and equally a container with no usable
        identity, reads as not-ours: partial evidence must never delete a
        globally merged key.
        """
        labels = row.get("labels")
        if isinstance(labels, list) and cs.NodeLabel.PROJECT.value in labels:
            return row.get("name") == self.project_name
        container_abs = row.get("absolute_path")
        if isinstance(container_abs, str) and container_abs:
            return container_abs == repo_abs or container_abs.startswith(repo_abs + "/")
        return False

    def _embedding_candidate(
        self, row: ResultRow
    ) -> tuple[int, EmbeddingSymbol, str] | None:
        # (node id, symbol, source) for one query row; None when the row does
        # not parse or its source cannot be read back from disk.
        parsed = self._parse_embedding_result(row)
        if parsed is None:
            return None
        qualified_name = parsed[cs.KEY_QUALIFIED_NAME]
        start_line = parsed.get(cs.KEY_START_LINE)
        end_line = parsed.get(cs.KEY_END_LINE)
        file_path = parsed.get(cs.KEY_PATH)
        source_code = (
            None
            if start_line is None or end_line is None or file_path is None
            else self._extract_source_code(
                qualified_name, file_path, start_line, end_line
            )
        )
        if not source_code:
            logger.debug("No source code found for {name}", name=qualified_name)
            return None
        return parsed[cs.KEY_NODE_ID], _embedding_symbol(parsed), source_code

    def _embeddings_off_reason(self) -> str | None:
        """Why this run is set up to generate no embeddings, or None."""
        if self.skip_embeddings:
            return "Skipping semantic embedding generation (--no-embeddings / CGR_SKIP_EMBEDDINGS)"
        if not has_semantic_dependencies():
            return "Semantic search dependencies not available, skipping embedding generation"
        return None

    def _embeddings_owed(self) -> bool:
        if not self._owes_embeddings():
            return False
        # Only a run that embeds can pay what an earlier one owes, so a run
        # without embeddings keeps the fast path and leaves the marker for
        # the next run that has them.
        return self._embeddings_off_reason() is None and isinstance(
            self.ingestor, QueryProtocol
        )

    def _owes_embeddings(self) -> bool:
        if _embeddings_marker(self.state_dir, self.project_name).exists():
            return True
        if not _stamp_names_selected_store(
            _embeddings_store_stamp(self.state_dir, self.project_name)
        ):
            return True
        shared = _load_shared_embeddings_owed(
            self.state_dir / cs.EMBEDDINGS_PENDING_FILENAME
        )
        return shared is None or self.project_name in shared

    def _record_embeddings_pending(self, pending: bool) -> None:
        """Owe the embeddings pass to the next sync, or settle what was owed.

        The run publishes its hash cache whatever the pass did, so after a
        pass that left a symbol without its point, or a stale point behind,
        an unchanged checkout took the in-sync fast path, which never
        embeds: an edited function whose new point the store refused stayed
        unsearchable until another file changed (review of PR #2550). The
        marker makes that fast path refuse. Each pass covers every function
        of the project, so one that stores, verifies and prunes them all
        settles whatever an earlier run of it owed, and only that: one
        checkout can be indexed under several projects, each with a marker
        of its own (review of PR #3358).
        """
        if pending:
            logger.warning(
                f"Embeddings of project '{self.project_name}' are incomplete; the next sync retries them even if no file changed"
            )
        else:
            _save_embeddings_store(
                _embeddings_store_stamp(self.state_dir, self.project_name)
            )
        recorded = _save_embeddings_owed(
            _embeddings_marker(self.state_dir, self.project_name),
            self.project_name,
            pending,
        )
        self._split_shared_embeddings_marker(recorded)

    def _split_shared_embeddings_marker(self, recorded: bool) -> None:
        """Hand each project a shared marker names a marker of its own.

        Only created, never removed, for the others: a project that syncs
        at the same time and settles its debt in between owes one more pass
        at worst. This run's own debt is what its pass decided, `recorded`
        whether its marker took that. The shared marker goes only once every
        debt it holds is in a file of its own: a write that failed (a full
        disk refuses a new file but not a removal) leaves it for the next
        sync to split again (review of PR #3358).
        """
        shared = self.state_dir / cs.EMBEDDINGS_PENDING_FILENAME
        owed = _load_shared_embeddings_owed(shared)
        if owed == frozenset():
            return
        if owed is None:
            # Naming no one, it is every project's debt: each one indexed
            # from this tree still retries once.
            owed = frozenset(
                _load_project_stamps(self.state_dir / cs.EXCLUSION_STATE_FILENAME)
            )
        failed = [
            project
            for project in sorted(owed - {self.project_name})
            if not _save_embeddings_owed(
                _embeddings_marker(self.state_dir, project), project, True
            )
        ]
        if failed or not recorded:
            return
        try:
            shared.unlink(missing_ok=True)
        except OSError:
            logger.debug(ls.EMBEDDINGS_PENDING_NOT_UPDATED)

    def _generate_semantic_embeddings(self) -> None:
        if (off_reason := self._embeddings_off_reason()) is not None:
            logger.info(off_reason)
            return

        if not isinstance(self.ingestor, QueryProtocol):
            logger.info(
                "Ingestor does not support querying, skipping embedding generation"
            )
            return

        try:
            from .vector_store import (
                close_qdrant_client,
                delete_stale_embeddings,
                store_embedding_batch,
                verify_stored_ids,
            )

            logger.info(ls.PASS_5_EMBEDDINGS)

            # The query is prefix-scoped, and `svc.` also selects a nested
            # `svc.v2` project's functions, which that project embeds itself.
            nested = self._nested_project_names()
            results = [
                row
                for row in self.ingestor.fetch_all(
                    cs.CYPHER_QUERY_EMBEDDINGS, {"project_name": self.project_name}
                )
                if not _under_any_project(row.get(cs.KEY_QUALIFIED_NAME), nested)
            ]
            current = self._current_symbols(results)
            stored_ids: set[int] = set()

            if not results:
                logger.info("No functions or methods found for embedding generation")
                # The project's last function may just have gone; its point
                # must go with it.
                pruned = self._delete_stale_embeddings(
                    current, stored_ids, delete_stale_embeddings
                )
                self._record_embeddings_pending(not pruned)
                close_qdrant_client()
                return

            from .embedder import (
                _embeddings_on_cpu,
                embed_code_batch,
                get_embedding_cache,
            )

            logger.info(
                "Generating embeddings for {count} functions/methods",
                count=len(results),
            )

            embedded_count = 0
            expected: dict[int, EmbeddingSymbol] = {}
            pending: list[tuple[int, EmbeddingSymbol, str]] = []
            flush_at = settings.QDRANT_BATCH_SIZE
            if len(results) > flush_at and _embeddings_on_cpu():
                logger.info(
                    "Embedding on CPU can take a long time for large repositories."
                    " Use --no-embeddings to skip this pass."
                )
            progress = _EmbeddingProgress(len(results), time.monotonic())
            project_name = self.project_name
            self._emit_progress(
                IndexingPhase.EMBEDDINGS,
                files_processed=self._last_files_processed,
                files_total=self._last_files_total,
                items_processed=0,
                items_total=len(results),
            )

            def store(points: list[EmbeddingPoint]) -> int:
                return store_embedding_batch(project_name, points)

            def flush() -> int:
                return _flush_embedding_batch(
                    pending, expected, stored_ids, embed_code_batch, store
                )

            for processed, row in enumerate(results, start=1):
                candidate = self._embedding_candidate(row)
                if candidate is None:
                    continue
                pending.append(candidate)
                if len(pending) >= flush_at:
                    embedded_count += flush()
                    progress.report(processed, embedded_count)
                    self._emit_progress(
                        IndexingPhase.EMBEDDINGS,
                        files_processed=self._last_files_processed,
                        files_total=self._last_files_total,
                        items_processed=processed,
                        items_total=len(results),
                    )

            embedded_count += flush()
            self._emit_progress(
                IndexingPhase.EMBEDDINGS,
                files_processed=self._last_files_processed,
                files_total=self._last_files_total,
                items_processed=len(results),
                items_total=len(results),
            )

            logger.info(
                "Successfully generated {count} semantic embeddings",
                count=embedded_count,
            )

            # Before the check, so it reads the store as the sync leaves it.
            # The prune still drops the point of a symbol whose replacement
            # was refused: search answers with the node a point names, and
            # this one names the node the re-parse deleted. The symbol is
            # owed to the next sync instead.
            pruned = self._delete_stale_embeddings(
                current, stored_ids, delete_stale_embeddings
            )
            verified = self._reconcile_embeddings(expected, verify_stored_ids)
            self._record_embeddings_pending(not (pruned and verified))

            get_embedding_cache().save()
            close_qdrant_client()

        except KeyboardInterrupt:
            self._stop_interrupted_embeddings()
        except Exception as e:
            logger.warning("Failed to generate semantic embeddings: {error}", error=e)
            self._record_embeddings_pending(True)

    def _current_symbols(self, rows: list[ResultRow]) -> dict[int, EmbeddingSymbol]:
        """Every function and method the graph holds for the project now,
        by node id, whether or not its source can be read to embed it."""
        current: dict[int, EmbeddingSymbol] = {}
        for row in rows:
            parsed = self._parse_embedding_result(row)
            if parsed is not None:
                current[parsed[cs.KEY_NODE_ID]] = _embedding_symbol(parsed)
        return current

    def _delete_stale_embeddings(
        self,
        current: Mapping[int, EmbeddingSymbol],
        stored_ids: Collection[int],
        delete_fn: Callable[
            [str, Mapping[int, EmbeddingSymbol], Collection[int], Sequence[str]], int
        ],
    ) -> bool:
        """Drop the project's vectors of symbols `current` no longer holds,
        and say whether the delete ran.

        A re-parse re-creates a file's nodes, and a deleted function leaves
        nothing to overwrite its vector, so without this the store kept a
        vector per edit and every deleted function's (issue #2447). A vector
        keyed the old way goes only once `stored_ids` says its replacement is
        in, and a nested project's vectors are its own sync's business.
        With the registry unread a nested project's vectors pass as this
        one's, so nothing goes until a sync that reads it.
        """
        nested = self._nested_project_names()
        if self._registry_unread:
            logger.warning(
                f"Skipped removing stale embeddings for project '{self.project_name}': the project registry could not be read, so a nested project's vectors cannot be told from this one's; the next sync removes them"
            )
            return False
        try:
            removed = delete_fn(self.project_name, current, stored_ids, nested)
        except Exception as e:
            logger.warning(
                f"Failed to remove stale embeddings for project '{self.project_name}': {e}"
            )
            return False
        if removed:
            logger.info(
                f"Removed {removed} stale embeddings of project '{self.project_name}' (functions/methods deleted or re-created since they were stored)"
            )
        return True

    def _stop_interrupted_embeddings(self) -> None:
        """Hold a Ctrl+C in the embeddings pass until `run` has committed.

        The graph writes are flushed before this pass, so letting the
        interrupt escape here would only skip `_commit_run_state`: with no
        hash cache the next sync re-parses the whole repository, and after
        `--clean` there is not even the old cache to fall back on. The run
        publishes its hash cache, so the pass is owed before that: otherwise
        an unchanged checkout took the in-sync fast path and the functions
        this pass had not reached stayed out of search (review of PR
        #3358). The next sync embeds every function again, and saving the
        embedding cache lets it reuse the vectors this pass already computed.
        """
        from .embedder import get_embedding_cache
        from .vector_store import close_qdrant_client

        logger.warning(
            "Semantic embedding generation interrupted; the graph is saved without the remaining embeddings"
        )
        self._record_embeddings_pending(True)
        get_embedding_cache().save()
        close_qdrant_client()
        self._embeddings_interrupted = True

    def _reconcile_embeddings(
        self,
        expected: Mapping[int, EmbeddingSymbol],
        verify_fn: Callable[[str, Mapping[int, EmbeddingSymbol]], set[int]],
    ) -> bool:
        """Check the store holds a point for each node in `expected`, and say
        whether it does; a check that failed proves nothing."""
        if not expected:
            return True
        try:
            stored_ids = verify_fn(self.project_name, expected)
        except Exception as e:
            logger.warning(f"Vector store reconciliation check failed: {e}")
            return False
        missing = set(expected) - stored_ids
        if missing:
            sample = sorted(missing)[:10]
            logger.warning(
                f"Vector store reconciliation: {len(missing)} of {len(expected)} embeddings missing (IDs: {sample})"
            )
            return False
        logger.info(
            f"Vector store reconciliation: all {len(expected)} expected embeddings found"
        )
        return True

    def _extract_source_code(
        self, qualified_name: str, file_path: str, start_line: int, end_line: int
    ) -> str | None:
        if not file_path or not start_line or not end_line:
            return None

        file_path_obj = self.repo_path / file_path
        if file_path_obj.is_symlink():
            return None
        try:
            resolved_file = file_path_obj.resolve()
            resolved_root = self.repo_path.resolve()
        except OSError:
            return None
        if not resolved_file.is_relative_to(resolved_root):
            return None

        ast_extractor = None
        if file_path_obj in self.ast_cache:
            root_node, language = self.ast_cache[file_path_obj]
            fqn_config = LANGUAGE_FQN_SPECS.get(language)

            if fqn_config:

                def ast_extractor_func(qname: str, path: Path) -> str | None:
                    return find_function_source_by_fqn(
                        root_node,
                        qname,
                        path,
                        self.repo_path,
                        self.project_name,
                        fqn_config,
                    )

                ast_extractor = ast_extractor_func

        return extract_source_with_fallback(
            file_path_obj, start_line, end_line, qualified_name, ast_extractor
        )

    def _parse_embedding_result(self, row: ResultRow) -> EmbeddingQueryResult | None:
        node_id = row.get(cs.KEY_NODE_ID)
        qualified_name = row.get(cs.KEY_QUALIFIED_NAME)
        # Part of the symbol's identity: a Function and a Method may share a
        # qualified name, so a row without its label cannot be keyed.
        label = _embedded_label(row.get(cs.KEY_LABEL))

        if (
            not isinstance(node_id, int)
            or not isinstance(qualified_name, str)
            or label is None
        ):
            return None

        start_line = row.get(cs.KEY_START_LINE)
        end_line = row.get(cs.KEY_END_LINE)
        file_path = row.get(cs.KEY_PATH)

        return EmbeddingQueryResult(
            node_id=node_id,
            qualified_name=qualified_name,
            label=label,
            start_line=start_line if isinstance(start_line, int) else None,
            end_line=end_line if isinstance(end_line, int) else None,
            path=file_path if isinstance(file_path, str) else None,
        )
