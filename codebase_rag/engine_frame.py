"""The Rust engine's frame (docs/reports/PHASE2_FRAME.md).

Phase 2 of the Rust rewrite moved the indexing work that does not depend on
a language into the extension: finding the files, hashing them, telling what
changed, the folder structure and the File nodes. Since #3766, the indexing
path calls the frame directly for all five parts, with no Python copy beside
it and no production fallback: a failure in the frame is the run's error, as
any other indexing error is.

The extension's `Engine` (rust/cgr_graph_rs/src/engine) runs its work on a
thread pool of its own, with the interpreter lock released, and returns
results in the order of its inputs whatever the number of threads; a batch
too small to share runs on the calling thread instead. Its `IgnoreRules`
(src/engine/ignore.rs) are the walk's ignore rules, a port of
`utils/path_utils.py`'s matching and of pathspec's patterns.

- **Discovery** (src/engine/discover.rs): `require_file_plan` walks the
  repository in walk order, hashes every file and reports links, special
  files and undecodable names.
- **Change detection, the file half** (src/engine/state.rs):
  `require_in_sync`, `require_change_baseline` and `require_changes` decide
  whether a checkout is in sync and which files are new, changed or deleted,
  preparing the hash cache and folder times that the updater publishes at
  its commit point.
- **Structure and File rows** (src/engine/structure.rs): `require_structure`
  and `require_file_rows` build the Package, Folder and File rows and the
  `structural_elements` map; the structure processor writes them at the
  point it always has.
- **The merge** (src/engine/merge.rs): folds each parsed file's summary into
  the project's index in walk order. From phase 3's step 12, pass 2 of a
  run whose selection puts a language on Rust names its modules by the
  frame's module-name plan (`module_plan_for_run`), with Python's naming
  beside it (`ModulePlan`); `modules_for_run` compares the two once pass 2
  is done, and on every other run compares the plan with Python's module
  map, under `ENABLED` / `CHECK` (scoped per run by `one_run`).
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextvars import ContextVar
from functools import cache, wraps
from pathlib import Path, PurePath, PurePosixPath
from typing import NamedTuple, Protocol

from loguru import logger

from . import constants as cs
from . import logs as ls
from .canonical_graph import difference_in_order
from .embedded_graph.extension import rust_extension
from .language_spec import LANGUAGE_SPECS, get_language_for_extension
from .types_defs import (
    DescribedNode,
    EngineFlowScan,
    GoCallRow,
    GoDefinitionLink,
    GoDefinitionRow,
    GoLinkNode,
    GoLinkRelationship,
    JsTsAccessorCaller,
    JsTsCallsQuery,
    JsTsCompilerCalls,
    JsTsCompilerLinks,
    JsTsNameQuery,
    NodeIdentifier,
    PropertyDict,
    PropertyValue,
    TreeRules,
)
from .utils.path_utils import (
    cached_relative_path,
    readable_name,
    walk_eligible_files,
)

# Whether the indexer uses the frame, on since phase 2's last step. Not a
# setting: Python's answers stand beside the frame's, and a run falls back to
# them on any difference, so there is nothing for a user to turn off. The
# parity tests compare the frame with the Python engine either way.
ENABLED: bool = True


class WalkedFile(NamedTuple):
    """A file the walk yields: `walk_eligible_files`' tuple."""

    dirpath: str
    name: str
    rel_path: str


class VisitedDir(NamedTuple):
    """A folder the walk lists: what its `on_dir` receives."""

    key: str
    dirpath: str


class FilePlan(NamedTuple):
    """What a repository walk finds.

    The files in walk order, the folders listed in the order they were
    listed, each entry reported as a link, a special file or a name that is
    not UTF-8 by its path from the root, and each file's md5, or None for a
    file that cannot be read. Python's walk hashes nothing: its plan has no
    hashes until `hashed` adds them.
    """

    files: tuple[WalkedFile, ...]
    dirs: tuple[VisitedDir, ...]
    symlinks: tuple[str, ...]
    special: tuple[str, ...]
    undecodable: tuple[str, ...]
    hashes: tuple[str | None, ...]


class IgnoreFiles(NamedTuple):
    """What the frame reads from CGR and Git ignore files.

    `exclude` and `unignore` are `config.load_ignore_patterns`' sets, the
    tracked-source rescue included. The rest is what Python logs while
    reading: each line left out as `(file name, line number)`, each file it
    could not read, and the folders the rescue keeps files in.
    """

    exclude: frozenset[str]
    unignore: frozenset[str]
    refused_lines: tuple[tuple[str, int], ...]
    unreadable: tuple[str, ...]
    tracked_dirs: tuple[str, ...]


class StateInputs(NamedTuple):
    """Where a run's change detection reads its state, and under which sets.

    `cgr_home` is CGR_HOME, its `~` expanded, when the run's state folder is
    the one `checkout_state.state_dir` names, which the frame then names
    too; None for a run given a folder of its own.
    """

    repo_path: Path
    cache_path: Path
    dir_mtimes_path: Path
    exclude: frozenset[str] | None
    unignore: frozenset[str] | None
    cgr_home: Path | None


class FileChanges(NamedTuple):
    """What a run's change detection decides.

    The state folder (when it is the default one), the cache mtime the run
    compares files against and whether it is a full build, the files forced
    through a re-parse, then each settled file's hash or `unreadable` mark
    in walk order, the files unreadable and still current, those to
    re-parse in walk order with whether each is new, a single-file target
    that is gone, the files deleted before and after the parse, a
    single-file run's cache to merge into, the stamp the cache is published
    with (a project run's watermark, or a single-file run's previous cache
    mtime), the folder times in walk order, and the cache and folder times
    as the text that would be written: `cache_text` None when the run
    publishes no cache, `mtimes_text` None when it writes no folder times.
    """

    state_dir: str | None
    cache_mtime: float
    full_build: bool
    forced: tuple[str, ...]
    hashes: tuple[tuple[str, str], ...]
    unreadable: tuple[str, ...]
    current: frozenset[str]
    changed: tuple[tuple[str, bool], ...]
    gone: str | None
    deleted_first: tuple[str, ...]
    deleted: tuple[str, ...]
    merge_base: tuple[tuple[str, str], ...] | None
    stamp: float
    mtimes: tuple[tuple[str, float], ...] | None
    cache_text: str | None
    mtimes_text: str | None


class NodeRow(NamedTuple):
    """A node the ingestor writes: its label and its properties, in the
    order its dict holds them."""

    label: cs.NodeLabel
    properties: tuple[tuple[str, str], ...]


class RelationshipRow(NamedTuple):
    """An edge the ingestor writes: `start -[rel_type]-> end`."""

    start: NodeIdentifier
    rel_type: cs.RelationshipType
    end: NodeIdentifier


class ContainedRow(NamedTuple):
    """A node and the edge from what contains it, written in that order:
    what the structure pass writes for each package, folder and file."""

    node: NodeRow
    relationship: RelationshipRow


class Structure(NamedTuple):
    """What the structure pass derives for a repository.

    `elements` is `structural_elements` in the order it is filled: each
    folder's path from the root as `as_posix()` spells it (`.` for the
    root) and its package's qualified name, None for a plain folder.
    `rows` are the Package and Folder rows in the order they are written.
    """

    elements: tuple[tuple[str, str | None], ...]
    rows: tuple[ContainedRow, ...]


class ModuleClaim(NamedTuple):
    """A file a run parsed into the module map, as the frame's summary of it
    carries it: its place in the order the run parses its files, which is
    the file plan's, its path from the root, and the language it was read
    as."""

    walk_index: int
    rel_path: str
    language: cs.SupportedLanguage


class ModuleNaming(Protocol):
    """The language tables the frame derives module names by, held for
    `Engine.module_plan`."""


class ChangeBaseline(Protocol):
    """The frame's baseline for a run, held for `Engine.changes`."""

    @property
    def cache_mtime(self) -> float: ...

    @property
    def full_build(self) -> bool: ...


type RawFilePlan = tuple[
    list[tuple[str, str, str]],
    list[tuple[str, str]],
    list[str],
    list[str],
    list[str],
    list[str | None],
]
# `Engine.changes`: `FileChanges` but its state folder, in its order.
type RawChanges = tuple[
    float,
    bool,
    list[str],
    list[tuple[str, str]],
    list[str],
    list[str],
    list[tuple[str, bool]],
    str | None,
    list[str],
    list[str],
    list[tuple[str, str]] | None,
    float,
    list[tuple[str, float]] | None,
    str | None,
    str | None,
]
type RawIgnoreFiles = tuple[
    list[str], list[str], list[tuple[str, int]], list[str], list[str]
]
type RawNodeId = tuple[str, str, str]
# A row as `Engine` hands it on: the node's label and properties, then the
# edge from what contains it.
type RawRow = tuple[str, list[tuple[str, str]], RawNodeId, str, RawNodeId]
type RawStructure = tuple[list[tuple[str, str | None]], list[RawRow]]
# A module the frame's plan holds: its qualified name, then the path from the
# root and the language of the file that claimed it.
type PlannedModule = tuple[str, str, str]
# A Go build constraint as the Go engine hands it back: `builds.Expr`'s
# fields in order, `(op, name, parts, size, depth)`, each part the same.
type RawGoConstraint = tuple[str, str, tuple[RawGoConstraint, ...], int, int]
# Go's part of the engine's project index (`Engine.go_index`), in
# `GoIndexParts`' order: each definition `(qn, natural, label, name, line,
# column, origin)`, each method `(qn, params, results, package, file)`.
type RawGoDefinition = tuple[str, str, str, str, int, int, str | None]
# A name another language holds, as `go_index` takes it: `HeldName`'s fields
# in order, `(qn, natural, line, column, origin)`.
type RawHeldName = tuple[str, str, int, int, str | None]
# The same, with the label it is registered under and whether it is a type.
type RawPythonHeldName = tuple[str, str, int, int, str | None, str, bool]
type RawGoMethod = tuple[str, list[str], list[str], str, str]
type RawGoIndex = tuple[
    list[tuple[str, str]],
    list[RawGoDefinition],
    list[tuple[str, list[str]]],
    list[tuple[str, list[tuple[str, str]]]],
    list[tuple[str, str]],
    list[RawGoMethod],
    list[tuple[str, str]],
    list[tuple[str, RawGoConstraint]],
    list[RawGoInterface],
    list[str],
    GoIndexHandle,
]
# The Go type checker's facts as the engine hands them back
# (`Engine.go_type_facts`), `GoSemanticFacts`' fields in order: call sites
# `(file, line, col, name, target_file, target_line, target_col)`, external
# sites `(file, line, col, name)`, pairs `(file, line, col, interface_file,
# interface_line, interface_col)`, the degraded and analysed anchors, the
# checked files and the compared types `(file, line, col)`.
type RawGoSite = tuple[str, int, int, str]
type RawGoPosition = tuple[str, int, int]
type RawGoTypeFacts = tuple[
    list[tuple[str, int, int, str, str, int, int]],
    list[RawGoSite],
    list[tuple[str, int, int, str, int, int]],
    list[str],
    list[str],
    list[str],
    list[RawGoPosition],
    list[tuple[str, int, int, str, int, int]],
]
# One Go caller as the I/O group's walks read it, as `Engine.go_calls` hands
# it back: its node's kind and byte span, its qualified name, label and
# class context, its local types `(name, type)`, its parameter slots and
# variadic slot, and each call's callee `((line, col, name), (label, qn) or
# None, verdict)`.
type RawGoCaller = tuple[
    str,
    int,
    int,
    str,
    str,
    str | None,
    list[tuple[str, str]],
    tuple[list[str | None], int | None],
    list[tuple[tuple[int, int, str], tuple[str, str] | None, str]],
]
# One Go file's stage 7 as `Engine.go_calls` hands it back: `GoFileCalls`'
# fields in order, its callers raw, then the md5 of the bytes it read.
type RawGoFileCalls = tuple[
    str, str, Sequence[GoCallRow], list[str], list[RawGoCaller], str | None
]
# One thing the driver has to say: the `logs.py` template it names, the
# level Python logs it at, and the template's fields.
type RawGoTypeEvent = tuple[str, str, dict[str, str | int | None]]
# A Go module the discovery found: its module path, its folder from the root
# dotted, and its folder (`discover_go_module_paths`).
type GoModulePath = tuple[str, str, Path]
# A Go interface's declaration as `Engine.go_index` hands it back: `(qn,
# embeds as written, package, file)`.
type RawGoInterface = tuple[str, list[str], str, str]
# A position the type checker names a declaration by: its file from the root,
# its line and column.
type GoPosition = tuple[str, int, int]
# A Go file's node rows as its `GoIndexHandle` hands them back: its path from
# the root, then each row `(label, qualified name, [(key, value), ...])`.
type RawGoDefinitionRow = tuple[str, str, list[tuple[str, PropertyValue]]]
type RawGoDefinitionFile = tuple[str, list[RawGoDefinitionRow]]
# A relationship row as a `GoIndexHandle` hands it back: `(start, rel_type,
# end, properties)`, each end a `(label, key, value)` node identifier and the
# properties None or `[(key, value), ...]`, as Python passes them.
type RawGoDefinitionLink = tuple[
    RawNodeId, str, RawNodeId, list[tuple[str, PropertyValue]] | None
]
# A Go file's rows: its path from the root, its node rows, then its
# relationship rows.
type RawGoDefinitionRows = tuple[
    str, Sequence[RawGoDefinitionRow], Sequence[RawGoDefinitionLink]
]
# An annotation's span as a `GoIndexHandle` hands it back: its masked text,
# its row from 0 and its byte column (`AnnotationSpan`).
type RawGoSpan = tuple[str, int, int]
# A type fact: `(label, qn, module qn, path, return type, parameter types,
# the return's span, each parameter's span)`, as `PendingTypeFact` holds it.
type RawGoTypeFact = tuple[
    str,
    str,
    str,
    str,
    str | None,
    list[str] | None,
    RawGoSpan | None,
    list[RawGoSpan | None] | None,
]
# A parameter's or field's declared type: `(qn, module qn, type, path)`.
type RawGoMemberType = tuple[str, str, str, str]
# An import's IMPORTS entry: `(module qn, target, (line, col, end_line,
# end_col), alias or None)`.
type RawGoImport = tuple[str, str, tuple[int, int, int, int], str | None]
# A Go file's pending facts: its path from the root, what its pass 2 queues
# `(type facts, parameter types, field types, imports)`, and what its
# receiver methods queue at stage 6 `(type facts, parameter types)`.
type RawGoDefinitionFacts = tuple[
    str,
    tuple[
        list[RawGoTypeFact],
        list[RawGoMemberType],
        list[RawGoMemberType],
        list[RawGoImport],
    ],
    tuple[list[RawGoTypeFact], list[RawGoMemberType]],
]
# A definition pass 2 registers of a Go file, in its order, as
# `GoReadHandle.go_definitions` hands it back: `(name, scope parts, label,
# line, column, container, per file)`, its container the place of an
# earlier definition of the file, or None for the module.
type RawGoSlotDefinition = tuple[str, list[str], str, int, int, int | None, bool]
# What `GoIndexHandle.go_records` hands back: each location `((module, line,
# column), (label, qn, container or None))`, each single result's type
# `(natural name, type)`, each struct's fields `(qn, [(field, type), ...])`
# each callable's invoked parameters `(qn, [(parameter, place), ...])`, and
# the types embedded in each struct, in declaration order.
type RawGoRecords = tuple[
    list[tuple[tuple[str, int, int], tuple[str, str, str | None]]],
    list[tuple[str, str]],
    list[tuple[str, list[tuple[str, str]]]],
    list[tuple[str, list[tuple[str, int]]]],
    list[tuple[str, list[str]]],
]
# `Engine.go_link`: `GoLinkParts` but each pair's builds as a raw constraint.
type RawGoLink = tuple[
    list[GoLinkRelationship],
    list[GoLinkNode],
    list[tuple[str, str]],
    list[tuple[str, str]],
    list[tuple[str, list[str]]],
    list[tuple[tuple[str, str], RawGoConstraint]],
    list[tuple[str, list[str]]],
    list[tuple[str, list[tuple[str, list[str]]]]],
    list[tuple[str, list[str]]],
]


# `Engine.python_read`: a file's path from the root, the md5 of the bytes read,
# its rows `(label, qualified name, properties)`, the names its `__all__`
# lists and its imports: each statement's site, why it does not run when the
# module is imported, whether an `if` or a `try` decides if it runs, a `from`
# import's dots and module, the names `(written, local)` and whether it takes
# every name.
type RawPythonImport = tuple[
    tuple[int, int, int, int],
    str | None,
    bool,
    tuple[int, str] | None,
    list[tuple[str, str | None]],
    bool,
]
# What the imports bind: each name and its target, the names in the order they
# were bound last where that is another one, the site of each name's last
# import, `(place, alias, name taken, why it does not run with the module)`,
# every target of a name bound to two, the names bound under an `if` or a
# `try`, and the IMPORTS edges: what each leads to with its site.
type RawPythonEdgeSite = tuple[
    tuple[int, int, int, int], str | None, str | None, str | None
]
type RawPythonBindings = tuple[
    list[tuple[str, str]],
    list[str] | None,
    list[RawPythonEdgeSite],
    list[tuple[str, set[str]]],
    set[str],
    list[tuple[str, RawPythonEdgeSite]],
]
# What a name holds once its module has run, a target or the number of a late
# read, neither where it is not known; the names on each way through the
# module, and the late reads `(what was bound then, name, attribute)`.
type RawPythonValue = tuple[str | None, int | None]
type RawPythonPath = list[tuple[str, RawPythonValue]]
type RawPythonRuntime = tuple[
    list[RawPythonPath], list[tuple[RawPythonPath, str, str | None]]
]
# What a file's pass 2 queues for after stage 6 besides its IMPORTS edges: the
# type facts, the parameters' types and the fields'.
type RawPythonPending = tuple[
    list[RawGoTypeFact], list[RawGoMemberType], list[RawGoMemberType]
]
# What the call pass asks: the byte each folded `@overload` stub starts at, and
# the parameters each definition's body calls, by its place among the file's.
type RawPythonCalls = tuple[list[int], list[tuple[int, list[tuple[str, int]]]]]
# The capture groups whose members are read: `parameters`, `fields`,
# `enum_variants`, and with `constants` on the most characters a value may have.
type RawPythonGroups = tuple[bool, bool, bool, int | None]
type RawPythonFile = tuple[
    str,
    str,
    str,
    list[RawGoDefinitionRow],
    set[str] | None,
    list[RawPythonImport],
    RawPythonBindings,
    RawPythonRuntime | None,
    list[RawGoDefinitionLink],
    list[RawGoDefinitionRow],
    RawPythonPending,
    RawPythonCalls,
]
# A class's base: the class, the base's place among its bases, the name pass 2
# gives it, what stage 6 names it and whether that is outside the project, None
# for a base with no edge, and where it is written.
type RawPythonBase = tuple[
    str, int, str, tuple[str, bool] | None, tuple[int, int, int, int]
]
# A run's Python files as the engine folds them: each module and its file, the
# files, each definition `(qualified name, natural name, label, name, line,
# column)` in the order registered, the classes' bases in that order, the files
# it could not read, and what says where a name leads.
type RawPythonIndex = tuple[
    list[tuple[str, str]],
    list[RawPythonFile],
    list[tuple[str, str, str, str, int, int]],
    list[RawPythonBase],
    list[str],
    PythonLinkedHandle,
]
# A file `Engine.python_read_ahead` read: its path from the root, the md5 of the
# bytes read, its module, its definitions `(name asked for, name, label, line,
# column, place of its class)`, the names kept for a class with where it starts,
# and the names an invalid byte cut short.
type RawPythonSlots = tuple[
    str,
    str,
    str,
    list[tuple[str, str, str, int, int, int | None]],
    list[tuple[str, tuple[int, int]]],
    list[str],
]
# Where a repository keeps its Python packages (`PythonLayout`): whether the
# root is one, whether it holds a folder of the project's name, and the source
# roots by the first part of the names they answer for.
type RawPythonLayout = tuple[bool, bool, dict[str, list[tuple[str, str]]]]
# `Engine.js_ts_read`: for each file it read, its path from the root, the md5
# of the bytes read, its rows `(label, qualified name, properties)`, the
# module extras' tables `(direct export, load calls, default export)` and
# each class's parents `(name, label, append, extends, implements)`, each
# parent `(as written, site, what the module's imports bind it to)`.
type RawSite = tuple[int, int, int, int]
type RawJsTsExtras = tuple[str | None, list[tuple[str, str]], str | None]
type RawJsTsParent = tuple[str, RawSite, str | None]
type RawJsTsClass = tuple[str, str, bool, list[RawJsTsParent], list[RawJsTsParent]]
# A module's import tables: the map, each binding's site `(local, site,
# alias, imported)`, the bare and package imports, the locals destructured
# from a module's object, the imports that bind no local name `(target, site,
# alias, imported)`, the unresolved specifiers, the missing patterns' edges
# and each `import(...)` by the byte it starts at, with the module it loads.
type RawJsTsImports = tuple[
    list[tuple[str, str]],
    list[tuple[str, RawSite, str | None, str | None]],
    list[str],
    list[str],
    list[str],
    list[tuple[str, RawSite, str | None, str | None]],
    list[str],
    list[str],
    list[tuple[int, str | None]],
]
type RawJsTsFile = tuple[
    str,
    str,
    list[RawGoDefinitionRow],
    RawJsTsExtras,
    list[RawJsTsClass],
    RawJsTsImports | None,
]
# `Engine.js_ts_index`: each JS/TS file the fold registered `(module, file
# as js_ts_read gives it, [(extends, implements)], [(name, binding, kind)],
# [Symbol constant], folded overload starts or None, read again, its
# prototype links' [(constructor, base, place among the parents or None,
# site)], how many definitions it registered, its language)`; each registration `(qn, natural, label, name, line, column, entry's label)`,
# the label None for a name another language holds; a name another language
# holds under a JS/TS module's `(name, natural, line, column, origin,
# label)`; another language's definition a base may name
# `(name, label, walk index of its file, [simple names])`.
type RawJsTsFolded = tuple[
    str,
    RawJsTsFile,
    list[tuple[list[str], list[str]]],
    list[tuple[str, str, str]],
    list[str],
    list[int] | None,
    bool,
    list[tuple[str, str, int | None, RawSite]],
    int,
    str,
]
type RawJsTsDefinition = tuple[str, str, str, str, int, int, str | None]
type RawJsTsHeldName = tuple[str, str, int, int, str | None, str | None]
type RawJsTsOther = tuple[str, str, int, list[str]]
# An IMPORTS entry a JS/TS file's pass 2 queues: its target, and the site of
# the binding or side-effect import that wrote it, `(span, alias, imported
# name)`, or None for one that records none.
type RawJsTsImport = tuple[str, tuple[RawSite, str | None, str | None] | None]
# What a JS/TS file's pass 2 queues for after stage 6: its language and
# module, its type facts, its parameters' and fields' types, and its IMPORTS
# entries, each as a Go file's are.
type RawJsTsPending = tuple[
    str,
    str,
    list[RawGoTypeFact],
    list[RawGoMemberType],
    list[RawGoMemberType],
    list[RawJsTsImport],
]
# A JS/TS file's rows: its path from the root, its node rows, the nodes
# pass 2 writes again, then its relationship rows, and what its pass 2
# queues for after stage 6.
type RawJsTsDefinitionRows = tuple[
    str,
    list[RawGoDefinitionRow],
    list[RawGoDefinitionRow],
    list[RawGoDefinitionLink],
    RawJsTsPending,
]
type RawJsTsIndex = tuple[
    list[tuple[str, str, str]],
    list[RawJsTsFolded],
    list[RawJsTsDefinition],
    list[tuple[str, list[str]]],
    list[tuple[str, list[str]]],
    str | None,
    list[str],
    list[RawJsTsDefinitionRows] | None,
    list[tuple[str, str | None]],
]
# The same with the handle a run's calls are asked with (`calls`).
type RawJsTsLinkedIndex = tuple[*RawJsTsIndex, JsTsLinkedHandle]
# Where a JS/TS function or method starts and what is registered there:
# `(line, column, label, qualified name, class or None, named)`.
type RawJsTsLocation = tuple[int, int, str, str, str | None, bool]
# `Engine.js_ts_read_ahead`: a file read before pass 2, `(path, md5 of the
# bytes read, module, [(natural name, qualified name, name, label, typed,
# line, column)], locations, names an invalid byte cut short)`.
type RawJsTsSlot = tuple[str, str, str, str, bool, int, int]
type RawJsTsSlots = tuple[
    str, str, str, list[RawJsTsSlot], list[RawJsTsLocation], list[str]
]
# `JsTsLinked.js_ts_tables`: each module's locations, each mark's
# definitions, the object literals' members `(member, binding, key)`, the
# definitions their modules do not export, each two names of one function,
# and each function's invoked parameters.
type RawJsTsTables = tuple[
    list[tuple[str, list[RawJsTsLocation]]],
    list[tuple[str, list[str]]],
    list[tuple[str, str, str]],
    list[str],
    list[tuple[str, str]],
    list[tuple[str, list[tuple[str, int]]]],
]
# `Engine.python_local_types`: a caller of a Python file by its node's start
# byte, end byte and kind, and the class whose method it is.
type RawPythonCaller = tuple[int, int, str, str | None]
# `Engine.python_imports`: a name as a call asks for it, `PythonNameAsked`'s
# fields, and what it means there, `PythonNameMeaning`'s.
type RawPythonNameAsked = tuple[str, str, str | None, int | None, bool]
type RawPythonNameMeaning = tuple[
    str, str | None, list[str] | None, str | None, str | None, bool
]
# `Engine.python_callees`: a call, `PythonCall`'s fields; a caller's calls,
# `PythonCalls`'s; and what a call leads to, `PythonCallee`'s.
type RawPythonCallAsked = tuple[str, int | None, bool, str, bool]
type RawPythonCallerAsked = tuple[
    str | None,
    str | None,
    tuple[int, int, str] | None,
    dict[str, str],
    Sequence[RawPythonCallAsked],
]
type RawPythonCallee = tuple[tuple[str, str] | None, str, tuple[str, int] | None]
# `Engine.python_reached`: a caller's calls by where they stand,
# `PythonPlacedCalls`'s fields, and what a call can reach, `PythonReach`'s.
type RawPythonPlacedCall = tuple[int, int, str | None]
type RawPythonPlacedCaller = tuple[
    str | None,
    str | None,
    tuple[int, int, str],
    dict[str, str],
    Sequence[RawPythonPlacedCall],
]
type RawPythonReach = tuple[
    str,
    list[RawPythonCallee],
    tuple[list[str | None], bool] | None,
    tuple[str, bool] | None,
]
# `Engine.python_edges`: an edge's type, the label and the qualified name of what
# it leads to, and its properties.
type RawPythonEdge = tuple[str, str, str, PropertyDict]
# `Engine.python_files`: a caller's label and qualified name, and its edges.
type RawPythonWritten = tuple[str, str, list[RawPythonEdge]]
# `Engine.js_ts_local_types`: a caller of a JS/TS file by its node's start
# byte, end byte and kind; and its variables' types, with where they hold
# another, `(start byte, end byte, variable, type)`.
type RawJsTsCaller = tuple[int, int, str]
type RawJsTsLocalTypes = tuple[dict[str, str], list[tuple[int, int, str, str]]]
# `Engine.js_ts_accessor_uses`: an access that runs an accessor, `(start byte,
# end byte, label, qualified name, is one of several)`.
type RawJsTsAccessorUse = tuple[int, int, str, str, bool]
# `Engine.js_ts_resolved_names`: what a call's name resolves to,
# `JsTsResolvedName`'s fields.
type RawJsTsResolvedName = tuple[
    tuple[str, str] | None, str, tuple[str, int] | None, str | None
]
# `Engine.js_ts_callees`: what a call calls, `JsTsCallee`'s fields.
type RawJsTsCallee = tuple[
    str | None, tuple[str, str] | None, str, tuple[str, int] | None, str | None
]
# `Engine.js_ts_call_edges`: what a call writes, `JsTsCallEdges`' fields, an
# edge as `JsTsCallEdge`'s.
type RawJsTsCallEdges = tuple[list[tuple[str, str, str, PropertyDict]], list[str]]
# One JS/TS caller as the I/O group's walks read it, as
# `Engine.js_ts_file_edges` hands it back: `JsTsCaller`'s fields, its callees
# as `((start byte, end byte), (label, qn) or None)`.
type RawJsTsIoCaller = tuple[
    str, int, int, str, str, list[tuple[tuple[int, int], tuple[str, str] | None]]
]
# `Engine.js_ts_file_edges`: what each file writes, `JsTsFileEdges`' fields,
# its callers raw; and with that of each file, the rows that take all of them.
type RawJsTsFileEdges = tuple[
    list[GoCallRow], list[str], list[RawJsTsIoCaller], str | None
]
type RawJsTsRunEdges = tuple[list[RawJsTsFileEdges], list[GoCallRow], JsTsFlowsHandle]
# A config's rules, as `types_defs.TsconfigRules` holds them.
type RawJsTsConfigRules = tuple[
    str, str, list[tuple[str, str, bool]], bool, str | None, list[str]
]
# What `Engine.js_ts_configs` answers: each config's rules, the digest of each
# file the `extends` chains name and of each config read, the configs there but
# unreadable, whether part of a chain is unknown, and the warnings, `(which,
# path, digest)`.
type RawJsTsConfigs = tuple[
    list[RawJsTsConfigRules],
    dict[str, str],
    dict[str, str],
    list[str],
    bool,
    list[tuple[str, Path, str]],
]
# `Engine.js_ts_resolve`: each request's `(module or external name, is a
# package, names no file, names a folder holding only an index)`, the
# resolution's `js_package` and `js_tsconfig` lines, and each manifest and
# tsconfig read `(path from the root, md5 or None)`.
type RawJsTsResolution = tuple[
    list[tuple[str, bool, bool, bool]],
    list[str],
    list[tuple[str, str | None]],
]


class GoIndexHandle(Protocol):
    """The Go project index `Engine.go_index` read, held for
    `Engine.go_link` at stage 6. Read with the tree walks' rules, it hands
    back each Go file's node rows: what pass 2 writes on the file's Module
    and on each of its definitions."""

    def go_definition_props(
        self, paths: Sequence[str]
    ) -> list[RawGoDefinitionFile]: ...

    # The same files' node rows, and the relationship rows that contain
    # their Modules and definitions, given the run's structure map
    # `(folder, package qn or None)`, what other languages hold under a Go
    # module's name `(qn, label)`, and the case table paths compare by.
    def go_definition_rows(
        self,
        paths: Sequence[str],
        elements: Sequence[tuple[str, str | None]],
        others: Sequence[tuple[str, str]],
        case_table: Sequence[tuple[str, str]] | None = None,
    ) -> list[RawGoDefinitionRows]: ...

    # The md5 of the bytes the index read each Go file of `paths` from, as
    # lowercase hex; None for one it did not read.
    def go_read_digests(self, paths: Sequence[str]) -> list[str | None]: ...

    # The same files' type facts, import sites and members' types, as pass 2
    # queues them for after stage 6, and their receiver methods' as stage 6
    # does.
    def go_definition_facts(
        self, paths: Sequence[str]
    ) -> list[RawGoDefinitionFacts]: ...

    # What pass 2 and stage 6 record of Go's definitions besides the
    # registry: their locations, single results' types, structs' fields and
    # callables' invoked parameters (`RawGoRecords`).
    def go_records(self) -> RawGoRecords: ...


class JsTsFlowsHandle(Protocol):
    """What the walks of a project's JS/TS files read of the functions one
    hands to another, held for the next run's `Engine.js_ts_file_edges`."""


class JsTsLinkedHandle(Protocol):
    """What the JS/TS fold leaves for the run's call pass, held for
    `Engine.js_ts_local_types`: the project index as stage 6 left it and the
    import processor's tables."""

    def missing_modules(self) -> set[str]: ...

    def js_ts_tables(self) -> RawJsTsTables: ...


class PythonLinkedHandle(Protocol):
    """What the fold of a run's Python files leaves for the passes after it:
    the registry, what each module binds and each class extends, and where the
    files are."""

    # Where each name leads through the modules that re-export it
    # (`follow_reexports`): by `python_runtime_star_rules` when `runtime` is
    # set, else by `python_star_rules`.
    def follow(self, names: list[str], runtime: bool) -> list[str]: ...


class PythonReadHandle(Protocol):
    """A run's Python files `Engine.python_read_ahead` read before pass 2, with
    the bytes the run read itself, held for `Engine.python_index` to fold at
    stage 6."""


class JsTsReadHandle(Protocol):
    """A run's JS/TS files `Engine.js_ts_read_ahead` read before pass 2, with
    the bytes the run read itself, held for `Engine.js_ts_index` to fold at
    stage 6."""


class GoReadHandle(Protocol):
    """A run's Go files `Engine.go_read` read before pass 2, held for
    `Engine.go_index` to fold at stage 6. Meanwhile it hands back what pass
    2 registers of each file."""

    def go_constants(
        self, path: str
    ) -> list[tuple[str, int, int, str | None, str | None, str | None]]: ...

    def go_definitions(
        self, paths: Sequence[str]
    ) -> list[list[RawGoSlotDefinition] | None]: ...

    # The names of each file that an invalid byte cut short (issue #1810).
    def go_cut_names(self, paths: Sequence[str]) -> list[list[str]]: ...

    # The md5 of the bytes the read read of each file, None for one it could
    # not read or does not hold.
    def go_digests(self, paths: Sequence[str]) -> list[str | None]: ...


class Engine(Protocol):
    @property
    def threads(self) -> int: ...

    @staticmethod
    def languages() -> list[str]: ...

    def md5_files(self, paths: Sequence[Path]) -> list[str | None]: ...

    def file_plan(
        self,
        root: Path,
        exclude: Iterable[str] | None = None,
        unignore: Iterable[str] | None = None,
    ) -> RawFilePlan: ...

    def ignore_patterns(self, root: Path) -> RawIgnoreFiles: ...

    def state_dir(self, cgr_home: Path, repo: Path) -> str | None: ...

    def prepare_state_dir(
        self, cgr_home: Path, repo: Path
    ) -> tuple[str, list[str], list[tuple[str, str]], str | None] | None: ...

    def read_hash_cache(
        self, path: Path
    ) -> tuple[list[tuple[str, str]], str | None]: ...

    def read_dir_mtimes(self, path: Path) -> list[tuple[str, float]]: ...

    def hash_cache_text(self, entries: Sequence[tuple[str, str]]) -> str: ...

    def dir_mtimes_text(self, entries: Sequence[tuple[str, float]]) -> str: ...

    def publish_hash_cache(
        self, path: Path, entries: Sequence[tuple[str, str]], stamp: float
    ) -> None: ...

    def save_dir_mtimes(
        self, path: Path, entries: Sequence[tuple[str, float]]
    ) -> None: ...

    def in_sync(
        self,
        repo: Path,
        cache_path: Path,
        dir_mtimes_path: Path,
        discard_cache: bool,
        exclude: Iterable[str] | None = None,
        unignore: Iterable[str] | None = None,
    ) -> bool: ...

    def change_baseline(
        self,
        cache_path: Path,
        force: bool,
        single: bool,
        cache_dead: bool,
        project_mismatch: bool,
        parser_changed: bool,
        stale_keys: Iterable[str],
    ) -> ChangeBaseline: ...

    def changes(
        self,
        baseline: ChangeBaseline,
        repo: Path,
        exclude: Iterable[str] | None = None,
        unignore: Iterable[str] | None = None,
        single_path: Path | None = None,
        single_key: str | None = None,
        graph_paths: Iterable[str] | None = None,
    ) -> RawChanges: ...

    def structure(
        self,
        root: Path,
        project_name: str,
        markers: Iterable[str],
        exclude: Iterable[str] | None = None,
        unignore: Iterable[str] | None = None,
        case_table: Sequence[tuple[str, str]] | None = None,
    ) -> RawStructure: ...

    def file_rows(
        self,
        root: Path,
        project_name: str,
        elements: Sequence[tuple[str, str | None]],
        paths: Sequence[Path],
        dot_suffix: bool,
        loop_raises: bool = False,
        case_table: Sequence[tuple[str, str]] | None = None,
    ) -> list[RawRow | None]: ...

    def module_plan(
        self,
        root: Path,
        project_name: str,
        naming: ModuleNaming,
        claims: Sequence[ModuleClaim],
        dot_suffix: bool,
        exclude: Iterable[str] | None = None,
        unignore: Iterable[str] | None = None,
    ) -> list[PlannedModule]: ...

    @staticmethod
    def folder_order(
        root: Path,
        keys: Sequence[str],
        case_table: Sequence[tuple[str, str]] | None = None,
    ) -> list[str]: ...

    # What Python asks of single Go files (go_sources.py; docs/reports/
    # PHASE3_GO.md, section 10, step 3), each in its input's order: each file
    # parsed and described, the build constraint it is under, whether each
    # group of files builds together (True), apart (False) or neither
    # (None), and its package clause.
    def go_parse(self, paths: Sequence[Path]) -> list[list[DescribedNode] | None]: ...

    def go_build_constraints(
        self, root: Path, rel_paths: Sequence[str]
    ) -> list[RawGoConstraint]: ...

    def go_build_decisions(
        self, root: Path, groups: Sequence[Sequence[str]]
    ) -> list[bool | None]: ...

    def go_package_clauses(self, paths: Sequence[Path]) -> list[str | None]: ...

    # What the callable-flow closure of a sync reads of each Go file's bytes
    # (go_engine.py), and of each JS/TS file's, given as its path, its
    # language and its bytes (js_ts_engine.py).
    def go_flow_scans(
        self, sources: Sequence[bytes]
    ) -> list[EngineFlowScan | None]: ...

    def js_ts_flow_scans(
        self, sources: Sequence[tuple[str, str, bytes]]
    ) -> list[EngineFlowScan | None]: ...

    # Go's definitions (phase 3, step 4; go_engine.py): the project index of
    # a run's files with Go's part filled, read on the pool and folded in
    # walk order, the Go files it could not read, and the handle that holds
    # it for the interface link. With the tree walks' `rules`, each Go file is also
    # read for its node rows, which the handle hands back; the graph's names
    # those rows carry, by their names in `constants`, and the keywords that
    # are never a modifier are `GO_DEFINITION_NAMES`, and those the
    # relationship rows carry `GO_DEFINITION_ROW_NAMES`. With `rows_paths`,
    # only the Go files of those paths are read for their rows, which with
    # `members`, `(parameters, fields)`, hold each callable's parameters and
    # each struct's fields too; the names those and the pending facts carry, and
    # the node kinds of other languages' annotations no Go tree holds, are
    # `GO_DEFINITION_FACT_NAMES`.
    GO_DEFINITION_NAMES: tuple[list[tuple[str, str]], list[str]]
    GO_DEFINITION_ROW_NAMES: list[tuple[str, str]]
    GO_DEFINITION_FACT_NAMES: tuple[list[tuple[str, str]], list[str]]

    def go_index(
        self,
        root: Path,
        project_name: str,
        naming: ModuleNaming,
        claims: Sequence[ModuleClaim],
        dot_suffix: bool,
        module_paths: Sequence[GoModulePath],
        exclude: Iterable[str] | None = None,
        unignore: Iterable[str] | None = None,
        held: Sequence[RawHeldName] | None = None,
        rules: TreeRules | None = None,
        rows_paths: Sequence[str] | None = None,
        members: tuple[bool, bool] = (False, False),
        read: GoReadHandle | None = None,
    ) -> RawGoIndex: ...

    # The run's Go files read and extracted on the pool before pass 2, for
    # `go_index` to fold at stage 6 (`read`), with the rows `rules` and the
    # members `(parameters, fields)` ask for, for the files of
    # `rows_paths`.
    def go_read(
        self,
        root: Path,
        paths: Sequence[str],
        rules: TreeRules | None = None,
        rows_paths: Sequence[str] | None = None,
        members: tuple[bool, bool] = (False, False),
        constant_limit: int | None = None,
    ) -> GoReadHandle: ...

    # JavaScript, TypeScript and TSX (phase 4, step 4a; js_ts_engine.py):
    # each file `(path from the root, language, module name)` read under
    # `root` and summarised as pass 2 registers it; None for one it could
    # not read or parse. `JS_TS_DEFINITION_NAMES` holds the graph's names
    # its rows carry beyond Go's and each language's highlights query.
    JS_TS_DEFINITION_NAMES: tuple[list[tuple[str, str]], list[tuple[str, str]]]
    JS_TS_QUERIES: list[tuple[str, str]]
    JS_TS_NODE_KINDS: list[str]
    JS_TS_TOKENS: list[str]
    JS_TS_FIELDS: list[str]
    # The constants module resolution holds a copy of (js_ts_engine.py).
    JS_TS_RESOLUTION_NAMES: list[tuple[str, list[str]]]

    def js_ts_read(
        self,
        root: Path,
        claims: Sequence[tuple[str, str, str]],
        rules: TreeRules,
        project_name: str | None = None,
    ) -> list[RawJsTsFile | None]: ...

    # Python (phase 4; python_engine.py): each file `(path from the root,
    # module name, whether it is a notebook)` read under `root` and summarised as pass 2 registers it;
    # None for one it could not read or parse. `decode` is Python's own
    # reader, for a source in an encoding the engine has no table of;
    # `project` the project's name and its layout.
    # `PYTHON_DEFINITION_NAMES` holds the graph's names its rows carry beyond
    # Go's and JS/TS's and the highlights query its modifiers are read with.
    PYTHON_DEFINITION_NAMES: tuple[list[tuple[str, str]], str | None]
    PYTHON_NODE_KINDS: list[str]
    PYTHON_TOKENS: list[str]
    PYTHON_PROPERTY_DECORATORS: list[str]
    # The classes whose subclasses are enums, the calls that make no member of
    # one, and the node kinds masking an annotation reads that no Python tree
    # holds.
    PYTHON_FACT_NAMES: tuple[list[str], list[str], list[str]]
    PYTHON_FIELDS: list[str]

    def python_read(
        self,
        root: Path,
        claims: Sequence[tuple[str, str, bool]],
        rules: TreeRules,
        decode: Callable[[str, bytes], bytes],
        project: tuple[str, RawPythonLayout],
        groups: RawPythonGroups = (False, False, False, None),
    ) -> list[RawPythonFile | None]: ...

    # The same of every Python file of a run's walk, each under the module name
    # the walk's claims give it, its definitions registered in one registry
    # around the names `held` (step 4a's fold).
    def python_index(
        self,  # NOSONAR
        root: Path,
        project_name: str,
        naming: ModuleNaming,
        claims: Sequence[ModuleClaim],
        dot_suffix: bool,
        exclude: Iterable[str] | None,
        unignore: Iterable[str] | None,
        held: Sequence[RawPythonHeldName],
        rules: TreeRules,
        decode: Callable[[str, bytes], bytes],
        layout: RawPythonLayout,
        library: str,
        elements: Sequence[tuple[str, str | None]],
        case_table: Sequence[tuple[str, str]] | None = None,
        no_local_methods: bool = False,
        groups: RawPythonGroups = (False, False, False, None),
        read: PythonReadHandle | None = None,
    ) -> RawPythonIndex: ...

    # The same Python files read before pass 2 (step 4d), from the bytes the
    # run read itself (`sources`, by their path from the root) and else from
    # the disk, held for the fold, and what each file of `sources` registers.
    def python_read_ahead(
        self,  # NOSONAR
        root: Path,
        project_name: str,
        naming: ModuleNaming,
        claims: Sequence[ModuleClaim],
        dot_suffix: bool,
        exclude: Iterable[str] | None,
        unignore: Iterable[str] | None,
        rules: TreeRules,
        decode: Callable[[str, bytes], bytes],
        layout: RawPythonLayout,
        sources: Mapping[str, bytes],
        no_local_methods: bool = False,
        groups: RawPythonGroups = (False, False, False, None),
    ) -> tuple[PythonReadHandle, list[RawPythonSlots]]: ...

    # The same JS/TS files read before pass 2 (step 4d), from the bytes the run read
    # itself (`sources`, by their path from the root) and else from the disk,
    # held for the fold, and what each file of `rows_paths` registers.
    def js_ts_read_ahead(
        self,  # NOSONAR
        root: Path,
        project_name: str,
        naming: ModuleNaming,
        claims: Sequence[ModuleClaim],
        dot_suffix: bool,
        exclude: Iterable[str] | None,
        unignore: Iterable[str] | None,
        rules: TreeRules,
        sources: Mapping[str, bytes],
        rows_paths: Sequence[str],
        parameters: bool = False,
        fields: bool = False,
        variants: bool = False,
        constant_limit: int | None = None,
    ) -> tuple[JsTsReadHandle, list[RawJsTsSlots]]: ...

    # The fold (js_ts_engine.py): every file of a run `(walk index, path,
    # language)` named as `module_plan` names it, each JS/TS one read, its
    # specifiers resolved by the engine's module resolution, registered in
    # walk order around `held`, its bases searched with `others`' answers,
    # and the project index hand-off's JS/TS sections; with `rows_paths`,
    # those files' definition rows, their Modules contained by the
    # structure map `elements`, their members those of the capture groups
    # `parameters`, `fields` and `variants` name, with `constant_limit` each
    # module's constants, and what their pass 2 queues for after stage 6;
    # with `index`, the simple names, the parents and the index text come back
    # too, which no run reads; with `calls`, the handle
    # the run's calls are asked with comes last; with `read`, the files
    # `js_ts_read_ahead` read, folded as it read them.
    # Protocol stub mirroring Engine::js_ts_index in rust/cgr_graph_rs (python:S107 accepted).
    def js_ts_index(
        self,  # NOSONAR
        root: Path,
        project_name: str,
        naming: ModuleNaming,
        claims: Sequence[ModuleClaim],
        dot_suffix: bool,
        exclude: Iterable[str] | None,
        unignore: Iterable[str] | None,
        held: Sequence[RawJsTsHeldName],
        rules: TreeRules,
        others: Callable[[list[str]], list[RawJsTsOther]],
        rows_paths: Sequence[str] | None = None,
        elements: Sequence[tuple[str, str | None]] | None = None,
        case_table: Sequence[tuple[str, str]] | None = None,
        parameters: bool = False,
        fields: bool = False,
        variants: bool = False,
        index: bool = False,
        calls: bool = False,
        compiler: JsTsCompilerLinks | None = None,
        constant_limit: int | None = None,
        read: JsTsReadHandle | None = None,
    ) -> RawJsTsIndex | RawJsTsLinkedIndex: ...

    # The types of the variables of Python callers, each module's in the order
    # asked, None for a caller its file does not hold.
    def python_local_types(
        self,
        linked: PythonLinkedHandle,
        callers: Sequence[tuple[str, Sequence[RawPythonCaller]]],
    ) -> list[list[dict[str, str] | None]]: ...

    # What each name of `asked` means where it stands, and the definition each
    # name of `imported`, which an import has, leads to.
    def python_imports(
        self,
        linked: PythonLinkedHandle,
        asked: Sequence[RawPythonNameAsked],
        imported: Sequence[str],
    ) -> tuple[list[RawPythonNameMeaning], list[str | None]]: ...

    # What the calls of Python callers lead to, each module's callers in the
    # order asked, None for one its file does not hold; `foreign_bases`: what
    # each class of another language extends.
    def python_callees(
        self,
        linked: PythonLinkedHandle,
        foreign_bases: Mapping[str, list[str]],
        asked: Sequence[tuple[str, Sequence[RawPythonCallerAsked]]],
    ) -> list[list[list[RawPythonCallee] | None]]: ...

    def python_reached(
        self,
        linked: PythonLinkedHandle,
        foreign_bases: Mapping[str, list[str]],
        asked: Sequence[tuple[str, Sequence[RawPythonPlacedCaller]]],
    ) -> list[list[list[RawPythonReach | None] | None]]: ...

    # What the same calls write, and the `with` statements of each caller.
    def python_edges(
        self,
        linked: PythonLinkedHandle,
        foreign_bases: Mapping[str, list[str]],
        asked: Sequence[tuple[str, Sequence[RawPythonPlacedCaller]]],
    ) -> list[list[list[RawPythonEdge] | None]]: ...

    # What whole files write, by caller; each module with what a type checker
    # says of its calls, by start and end byte.
    def python_files(
        self,
        linked: PythonLinkedHandle,
        foreign_bases: Mapping[str, list[str]],
        asked: Sequence[tuple[str, Sequence[tuple[int, int, str]]]],
    ) -> list[list[RawPythonWritten] | None]: ...

    # The types of the variables of JS/TS callers (phase 4, step 7), each
    # module's in the order asked, None for a caller its file does not hold;
    # `expression_types` is the TypeScript compiler's class of each
    # expression by `(path from the root, line, byte column)`.
    def js_ts_local_types(
        self,
        linked: JsTsLinkedHandle,
        expression_types: Mapping[tuple[str, int, int], str],
        callers: Sequence[tuple[str, Sequence[RawJsTsCaller]]],
    ) -> list[list[RawJsTsLocalTypes | None]]: ...

    # The getters and setters JS/TS callers run, each module's callers in the
    # order asked (`JsTsAccessorCaller`), None as above.
    def js_ts_accessor_uses(
        self,
        linked: JsTsLinkedHandle,
        expression_types: Mapping[tuple[str, int, int], str],
        callers: Sequence[tuple[str, Sequence[JsTsAccessorCaller]]],
    ) -> list[list[list[RawJsTsAccessorUse] | None]]: ...

    # What the names of JS/TS calls resolve to, each module's in the order
    # asked, which is the order its calls are resolved in (`JsTsNameQuery`);
    # None as above, or for a name whose lookup gave up.
    def js_ts_resolved_names(
        self,
        linked: JsTsLinkedHandle,
        expression_types: Mapping[tuple[str, int, int], str],
        asked: Sequence[tuple[str, Sequence[JsTsNameQuery]]],
    ) -> list[list[RawJsTsResolvedName | None]]: ...

    # What JS/TS callers call, each module's callers in the order asked, which
    # is the order their calls are resolved in (`JsTsCallsQuery`), and each
    # call in its caller's: None as above.
    def js_ts_callees(
        self,
        linked: JsTsLinkedHandle,
        expression_types: Mapping[tuple[str, int, int], str],
        asked: Sequence[tuple[str, Sequence[JsTsCallsQuery]]],
    ) -> list[list[list[RawJsTsCallee | None] | None]]: ...

    # The edges the calls of JS/TS callers write, asked for and answered as
    # above.
    def js_ts_call_edges(
        self,
        linked: JsTsLinkedHandle,
        compiler: JsTsCompilerCalls,
        asked: Sequence[tuple[str, Sequence[JsTsCallsQuery]]],
    ) -> list[list[list[RawJsTsCallEdges | None] | None]]: ...

    # What JS/TS files write of their calls and of what they refer to, by
    # their modules, in the order asked, and the rows that take all of them.
    # `strings` is what `go_calls` takes; `before` what the last call left of
    # the files `modules` leaves out. With `io`, each file lists its callers
    # for the I/O group's walks.
    def js_ts_file_edges(
        self,
        linked: JsTsLinkedHandle,
        compiler: JsTsCompilerCalls,
        modules: Sequence[str],
        strings: tuple[
            Sequence[tuple[str, int]],
            Sequence[tuple[str, Sequence[tuple[str, bool]]]],
        ]
        | None,
        before: JsTsFlowsHandle | None,
        io: bool,
    ) -> RawJsTsRunEdges: ...

    # JS/TS module resolution (js_ts_engine.py): each `(importer's path,
    # specifier, require)` resolved against the manifests and tsconfigs
    # under `root`.
    def js_ts_resolve(
        self,
        root: Path,
        project_name: str,
        requests: Sequence[tuple[str, str, bool]],
    ) -> RawJsTsResolution: ...

    # The tsconfig, jsconfig and Vite configs under `root`
    # (parsers/js_configs.py), and every config TypeScript reads for some,
    # following `budget` `extends` entries at most.
    def js_ts_configs(self, root: Path, budget: int) -> RawJsTsConfigs: ...

    def js_ts_config_inputs(
        self, root: Path, budget: int, configs: Sequence[Path]
    ) -> list[Path]: ...

    # Go's interfaces (phase 3, step 6; go_engine.py): the type checker's
    # join and the interface link at stage 6, on the index `go_index` read,
    # given each Go module's imports and every definition directly under a
    # Go module's name `(qn, label)` as the run holds them then, and the
    # type checker's facts.
    def go_link(
        self,
        index: GoIndexHandle,
        imports: Sequence[tuple[str, Sequence[tuple[str, str]]]],
        others: Sequence[tuple[str, str]],
        implements: Sequence[tuple[GoPosition, GoPosition]],
        analysed: Sequence[str],
        checked: Sequence[str],
        compared: Sequence[GoPosition],
        refuted: Sequence[tuple[GoPosition, GoPosition]],
    ) -> RawGoLink: ...

    # Go's calls (phase 3, step 7; go_engine.py): stage 7 on the index the
    # link ran on, for the run's Go files in walk order, given the type
    # checker's exact and external call sites and the files it checked;
    # then the paths it could not read again, and last those it read again
    # as other bytes than the index was read from, left out. With `io` (step
    # 9), each file's callers as the I/O group's walks read them.
    def go_calls(
        self,
        index: GoIndexHandle,
        paths: Sequence[str],
        calls: Sequence[tuple[str, int, int, str, str, int, int]],
        externals: Sequence[tuple[str, int, int, str]],
        checked: Sequence[str],
        io: bool = False,
        # The declared dispatchers and what each simple name finds
        # (`go_engine.StringCallNames`).
        strings: tuple[
            Sequence[tuple[str, int]],
            Sequence[tuple[str, Sequence[tuple[str, bool]]]],
        ]
        | None = None,
    ) -> tuple[list[RawGoFileCalls], Sequence[GoCallRow], list[str], list[str]]: ...

    # Go's same-folder rule (phase 3, step 8; go_engine.py): the walked
    # files a sync re-parses beside its changed Go files and the method
    # owners of its re-parsed ones, sorted.
    @staticmethod
    def go_package_siblings(
        changed: Sequence[str],
        reparsed: Sequence[str],
        owners: Sequence[tuple[str, str]],
        walked: Sequence[str],
    ) -> list[str]: ...

    # The Go type checker's driver (phase 3, step 5; go_type_checker.py):
    # the facts of a repository once `go` is found, and those of one run's
    # raw output, each with the events Python logs. `GO_TYPES_LIMITS` holds
    # the bounds `limits` overrides, `GO_TYPES_EVENTS` every template an
    # event names.
    GO_TYPES_LIMITS: dict[str, float | int]
    GO_TYPES_EVENTS: list[str]

    def go_type_facts(
        self,
        repo: Path,
        module_paths: Sequence[GoModulePath],
        go: Path,
        helper: Path,
        cgr_home: Path,
        ignored_dirs: Sequence[str],
        limits: dict[str, float | int] | None = None,
    ) -> tuple[RawGoTypeFacts, list[RawGoTypeEvent]]: ...

    def go_types_payload(
        self,
        stdout: bytes,
        stderr: bytes,
        in_repo_modules: Sequence[tuple[str, Sequence[Path]]],
    ) -> tuple[RawGoTypeFacts | None, list[RawGoTypeEvent]]: ...


class IgnoreRules(Protocol):
    """The ignore rules over one exclude set and one unignore set.

    Each method answers what the `utils/path_utils.py` function of its name
    answers when given those sets as `exclude_paths` and `unignore_paths`,
    and raises `ValueError` where that function raises on a pattern pathspec
    refuses. `should_skip_rel_path` is `should_skip_path` for the path's
    relative POSIX spelling, once it is known to resolve inside the root.
    """

    def matches_exclude(self, rel_path: str) -> bool: ...

    def matches_unignore(self, rel_path: str) -> bool: ...

    def should_keep_dir(self, dirname: str, dir_prefix: str) -> bool: ...

    def should_skip_rel_file(self, rel_path: str, dir_parts: Sequence[str]) -> bool: ...

    def should_skip_rel_path(self, rel_path: str, is_file: bool) -> bool: ...

    def unignore_names_this_file(self, rel_path: str) -> bool: ...

    def unignore_could_match_within(self, rel_dir: str) -> bool: ...

    def unignore_names_vcs_dir(self, rel_dir: str) -> bool: ...


class PlanCheck(Protocol):
    """What replaces the warning when the frame's module-name plan and
    Python's module map differ.

    The tests' strict check (`codebase_rag/tests/engine_modes.py`) and the
    pinned repositories' (`scripts/handoff.py`): `compares_modules` says
    whether this run's module names can be compared at all, and
    `modules_differ` receives the difference, as `-` lines of Python's map
    and `+` lines of the frame's.
    """

    def compares_modules(self) -> bool: ...

    def modules_differ(self, repo_path: Path, difference: Sequence[str]) -> None: ...


# None in production. While a check is in place every run compares the two
# plans, with the frame on or off, and a run the check compares that names
# its modules by the frame's plan (`ModulePlan`) keeps the plan's names
# whenever the frame is on, even where the two differ.
CHECK: PlanCheck | None = None


class _Run:
    """One run's standing with the frame: whether it has gone back to
    Python's answers, which it does once its one warning is logged."""

    __slots__ = ("on_python",)

    def __init__(self) -> None:
        self.on_python = False


# The run in progress in this context (`one_run`); None outside one.
_RUN: ContextVar[_Run | None] = ContextVar("cgr_engine_frame_run", default=None)


def one_run[**P, R](method: Callable[P, R]) -> Callable[P, R]:
    """`method` as one run of the frame: every hook it reaches shares the
    run's one warning and its fallback to Python's answers. A hook reached
    outside a run is a run of its own."""

    @wraps(method)
    def scoped(*args: P.args, **kwargs: P.kwargs) -> R:
        token = _RUN.set(_Run())
        try:
            return method(*args, **kwargs)
        finally:
            _RUN.reset(token)

    return scoped


def _this_run() -> _Run:
    current = _RUN.get()
    return _Run() if current is None else current


def _asked_in_production() -> bool:
    """With no check in place, whether a run asks the frame: while it is
    on, until the run goes back to Python's answers."""
    return ENABLED and not _this_run().on_python


def new_engine(threads: int = 0) -> Engine | None:
    """An engine on `threads` worker threads (0: one per core), or None when
    the extension is from before the frame."""
    engine_type = getattr(rust_extension(), cs.EG_RUST_ENGINE, None)
    return None if engine_type is None else engine_type(threads)


@cache
def engine() -> Engine | None:
    """The process's engine, one thread per core, made on first use."""
    return new_engine()


@cache
def engine_languages() -> frozenset[str]:
    """The languages the extension's engine indexes (`Engine.languages()`),
    asked of the class so no engine is started; none for an extension from
    before the list."""
    engine_type = getattr(rust_extension(), cs.EG_RUST_ENGINE, None)
    languages = getattr(engine_type, "languages", None)
    return frozenset() if languages is None else frozenset(languages())


def require_engine() -> Engine:
    """The process's engine, raising when the extension lacks it (#3766)."""
    made = engine()
    if made is None:
        raise RuntimeError(ls.ENGINE_FRAME_UNAVAILABLE)
    return made


def new_ignore_rules(
    exclude: Iterable[str] | None = None, unignore: Iterable[str] | None = None
) -> IgnoreRules | None:
    """The frame's ignore rules for `exclude` and `unignore`, or None when the
    extension is from before them."""
    rules_type = getattr(rust_extension(), "IgnoreRules", None)
    return None if rules_type is None else rules_type(exclude, unignore)


def frame_file_plan(
    repo_path: Path,
    exclude: Iterable[str] | None = None,
    unignore: Iterable[str] | None = None,
) -> FilePlan | None:
    """The frame's plan for the repository under these sets, as
    `walk_eligible_files(repo_path, exclude, unignore)` walks it, with every
    file hashed; None when the extension is from before the walk. Raises
    `ValueError` where Python's walk raises on a pattern."""
    made = engine()
    if made is None or not hasattr(made, "file_plan"):
        return None
    files, dirs, symlinks, special, undecodable, hashes = made.file_plan(
        repo_path, exclude, unignore
    )
    return FilePlan(
        files=tuple(WalkedFile(*file) for file in files),
        dirs=tuple(VisitedDir(*visited) for visited in dirs),
        symlinks=tuple(symlinks),
        special=tuple(special),
        undecodable=tuple(undecodable),
        hashes=tuple(hashes),
    )


def require_file_plan(
    repo_path: Path,
    exclude: Iterable[str] | None = None,
    unignore: Iterable[str] | None = None,
) -> FilePlan:
    """The frame's file plan for the repository, raising when the frame is
    unavailable (#3766)."""
    plan = frame_file_plan(repo_path, exclude, unignore)
    if plan is None:
        raise RuntimeError(ls.ENGINE_FRAME_UNAVAILABLE)
    return plan


def frame_ignore_patterns(repo_path: Path) -> IgnoreFiles | None:
    """What the frame reads from the repository's ignore files, or None when
    the extension is from before its reader."""
    made = engine()
    if made is None or not hasattr(made, "ignore_patterns"):
        return None
    exclude, unignore, refused, unreadable, tracked = made.ignore_patterns(repo_path)
    # Config imports the frame to validate the index-engine setting.
    from .config import index_exclusions

    return IgnoreFiles(
        exclude=index_exclusions(repo_path, set(exclude)),
        unignore=frozenset(unignore),
        refused_lines=tuple(refused),
        unreadable=tuple(unreadable),
        tracked_dirs=tuple(tracked),
    )


def python_file_plan(
    repo_path: Path,
    exclude: frozenset[str] | None = None,
    unignore: frozenset[str] | None = None,
    on_dir: Callable[[str, str], None] | None = None,
) -> FilePlan:
    """Python's walk of the repository as a plan, without hashes, handing
    each folder to `on_dir` as the walk lists it."""
    dirs: list[VisitedDir] = []
    symlinks: list[str] = []
    special: list[str] = []
    undecodable: list[str] = []

    def visited(key: str, dirpath: str) -> None:
        dirs.append(VisitedDir(key, dirpath))
        if on_dir is not None:
            on_dir(key, dirpath)

    files = tuple(
        WalkedFile(*walked)
        for walked in walk_eligible_files(
            repo_path,
            exclude,
            unignore,
            on_dir=visited,
            on_symlink=symlinks.append,
            on_special=special.append,
            on_undecodable=undecodable.append,
        )
    )
    return FilePlan(
        files=files,
        dirs=tuple(dirs),
        symlinks=tuple(symlinks),
        special=tuple(special),
        undecodable=tuple(undecodable),
        hashes=(),
    )


def file_path(file: WalkedFile) -> Path:
    """The path the indexer opens the file by."""
    return Path(f"{file.dirpath}/{file.name}")


def _md5(path: Path) -> str | None:
    # What the sync records: the md5 of the raw bytes, none when unreadable.
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def hashed(plan: FilePlan) -> FilePlan:
    """The plan with each file's md5 as Python reads it."""
    return plan._replace(hashes=tuple(_md5(file_path(file)) for file in plan.files))


def plan_lines(plan: FilePlan) -> list[str]:
    """The plan as lines: each file in walk order, with its hash, each folder
    in the order it was listed, then each report, sorted.

    Reports are compared as sets: Python meets a folder's subfolders in the
    order the system lists them, and the indexer sorts its reports before
    logging them. A name that is not UTF-8 is spelled as the log spells it.
    """
    lines = [
        f"file\t{file.rel_path}\t{cs.HASH_CACHE_UNREADABLE if md5 is None else md5}\t{readable_name(file.dirpath)}\t{file.name}"
        for file, md5 in zip(plan.files, plan.hashes, strict=True)
    ]
    lines.extend(f"dir\t{key}\t{readable_name(dirpath)}" for key, dirpath in plan.dirs)
    reports = (
        (cs.FramePlanReport.SYMLINK, plan.symlinks),
        (cs.FramePlanReport.SPECIAL, plan.special),
        (cs.FramePlanReport.UNDECODABLE, plan.undecodable),
    )
    for kind, paths in reports:
        lines.extend(f"{kind}\t{readable_name(path)}" for path in sorted(paths))
    return lines


def _same_plan(python: FilePlan, frame: FilePlan) -> bool:
    """Whether `plan_lines` spells the two plans alike, told without
    spelling them: the same files, folders and hashes in the same order,
    one hash to each file, and the same reports in any order."""
    return (
        python.files == frame.files
        and python.dirs == frame.dirs
        and python.hashes == frame.hashes
        and len(python.files) == len(python.hashes)
        and all(
            sorted(ours) == sorted(theirs)
            for ours, theirs in (
                (python.symlinks, frame.symlinks),
                (python.special, frame.special),
                (python.undecodable, frame.undecodable),
            )
        )
    )


def plan_difference(python: FilePlan, frame: FilePlan) -> list[str]:
    """How the frame's plan differs from Python's, in order: `-` for a line
    only Python's holds, `+` for one only the frame's does."""
    # Most runs agree, and two plans alike spell the same lines.
    if _same_plan(python, frame):
        return []
    return _difference(plan_lines(python), plan_lines(frame))


def _frame_failed(error: BaseException) -> bool:
    """Whether `error` is the frame failing, which a run must not end on:
    any `Exception`, or a panic in the extension, which pyo3 raises as a
    `BaseException` of its own so that `except Exception` misses it, under
    a name no module exports. An interrupt, an exit or a cancelled task
    stops the run as before."""
    kind = type(error)
    return (
        isinstance(error, Exception)
        or (kind.__module__, kind.__qualname__) == cs.PYO3_PANIC_TYPE
    )


def _compared[T](
    ask: Callable[[], T | None], differ: Callable[[T], list[str]]
) -> tuple[T | None, list[str]] | None:
    """The frame's answer, from `ask`, and how it differs from Python's,
    from `differ`; None when the frame has no answer to offer (an extension
    from before it).

    Whatever the frame raises on the way is a difference of its own, with
    no answer: a pattern it refuses where Python's walk does not, or any
    other failure of the frame's (`_frame_failed`).
    """
    try:
        frame = ask()
        if frame is None:
            return None
        return frame, differ(frame)
    except BaseException as error:
        if not _frame_failed(error):
            raise
        return None, _raised(error)


def _warned(
    repo_path: Path,
    difference: Sequence[str],
    report: Callable[[Path, Sequence[str]], None] | None,
    warning: str,
) -> bool:
    """Tell the check of a difference, or, with no check in place, log the
    run's one warning naming its first lines, the run going back to
    Python's answers; whether the run is on Python's."""
    if not difference:
        return False
    if report is not None:
        report(repo_path, difference)
        return False
    run = _this_run()
    if not run.on_python:
        run.on_python = True
        logger.warning(
            warning.format(
                repo=repo_path,
                first=", ".join(difference[: cs.FRAME_PLAN_NAMED_LINES]),
            )
        )
    return True


def _raised(error: BaseException) -> list[str]:
    """A frame that raised, as the one line only its side holds: a pattern
    it refused by its message, any other failure by its kind too."""
    shown = (
        str(error)
        if isinstance(error, ValueError)
        else f"{type(error).__name__}: {error}"
    )
    return [cs.REFERENCE_ONLY_ACTUAL.format(line=f"raised\t{shown}")]


def _difference(python: Sequence[str], frame: Sequence[str]) -> list[str]:
    # Most runs agree, and a large cache is long: equal lines need no diff.
    return [] if python == frame else difference_in_order(python, frame)


def frame_in_sync(inputs: StateInputs, discard_cache: bool) -> bool | None:
    """The frame's in-sync check, or None when the extension is from before
    it. Raises `ValueError` where Python raises on a pattern."""
    made = engine()
    if made is None or not hasattr(made, "in_sync"):
        return None
    return made.in_sync(
        inputs.repo_path,
        inputs.cache_path,
        inputs.dir_mtimes_path,
        discard_cache,
        inputs.exclude,
        inputs.unignore,
    )


def require_in_sync(inputs: StateInputs, discard_cache: bool) -> bool:
    """The frame's in-sync verdict, raising when the frame is unavailable
    (#3766)."""
    in_sync = frame_in_sync(inputs, discard_cache)
    if in_sync is None:
        raise RuntimeError(ls.ENGINE_FRAME_UNAVAILABLE)
    return in_sync


def frame_change_baseline(
    cache_path: Path,
    *,
    force: bool,
    single: bool,
    cache_dead: bool,
    project_mismatch: bool,
    parser_changed: bool,
    stale_keys: Iterable[str],
) -> ChangeBaseline | None:
    """The frame's baseline for a run, read before placeholder caches are
    written; None when the extension is from before it."""
    made = engine()
    if made is None or not hasattr(made, "change_baseline"):
        return None
    return made.change_baseline(
        cache_path,
        force,
        single,
        cache_dead,
        project_mismatch,
        parser_changed,
        sorted(stale_keys),
    )


def require_change_baseline(
    cache_path: Path,
    *,
    force: bool,
    single: bool,
    cache_dead: bool,
    project_mismatch: bool,
    parser_changed: bool,
    stale_keys: Iterable[str],
) -> ChangeBaseline:
    """The frame's baseline for a run, raising when the frame is unavailable
    (#3766)."""
    baseline = frame_change_baseline(
        cache_path,
        force=force,
        single=single,
        cache_dead=cache_dead,
        project_mismatch=project_mismatch,
        parser_changed=parser_changed,
        stale_keys=stale_keys,
    )
    if baseline is None:
        raise RuntimeError(ls.ENGINE_FRAME_UNAVAILABLE)
    return baseline


def frame_read_hash_cache(path: Path) -> tuple[dict[str, str], str | None]:
    """The hash cache at `path` as the frame reads it, with any error note."""
    entries, error = require_engine().read_hash_cache(path)
    return dict(entries), error


def frame_changes(
    baseline: ChangeBaseline,
    inputs: StateInputs,
    single: tuple[Path, str | None] | None,
    graph_paths: Iterable[str] | None,
) -> FileChanges | None:
    """The frame's change detection from its baseline: the repository walked
    under the inputs' sets, or the single target `(path, key)` (the key None
    when the rules leave it out), with the graph's module paths (None when
    the graph could not answer). None when the extension is from before it.
    Raises `ValueError` where Python's walk raises on a pattern."""
    made = engine()
    if made is None or not hasattr(made, "changes"):
        return None
    single_path, single_key = (None, None) if single is None else single
    found = made.changes(
        baseline,
        inputs.repo_path,
        inputs.exclude,
        inputs.unignore,
        single_path,
        single_key,
        graph_paths,
    )
    state_dir = (
        None
        if inputs.cgr_home is None
        else made.state_dir(inputs.cgr_home, inputs.repo_path)
    )
    (
        cache_mtime,
        full_build,
        forced,
        hashes,
        unreadable,
        current,
        changed,
        gone,
        deleted_first,
        deleted,
        merge_base,
        stamp,
        mtimes,
        cache_text,
        mtimes_text,
    ) = found
    return FileChanges(
        state_dir=state_dir,
        cache_mtime=cache_mtime,
        full_build=full_build,
        forced=tuple(forced),
        hashes=tuple(hashes),
        unreadable=tuple(unreadable),
        current=frozenset(current),
        changed=tuple(changed),
        gone=gone,
        deleted_first=tuple(deleted_first),
        deleted=tuple(deleted),
        merge_base=None if merge_base is None else tuple(merge_base),
        stamp=stamp,
        mtimes=None if mtimes is None else tuple(mtimes),
        cache_text=cache_text,
        mtimes_text=mtimes_text,
    )


def cache_text(hashes: Mapping[str, str] | None) -> str | None:
    """The hash cache as `_publish_hash_cache` writes it, None for none."""
    if hashes is None:
        return None
    return json.dumps(hashes, indent=cs.HASH_CACHE_JSON_INDENT)


def mtimes_text(mtimes: Mapping[str, float] | None) -> str | None:
    """The folder times as `_save_dir_mtimes` writes them, None for none."""
    return None if mtimes is None else json.dumps(mtimes)


def change_lines(changes: FileChanges) -> list[str]:
    """A run's change detection as lines: the state folder, the baseline,
    the cache it would publish as the lines it would write, then the files
    unreadable, changed (in walk order), gone and deleted, then the folder
    times, each and as the text written, and a single-file run's kept
    mtime. A project run's watermark is each engine's own and is left out.
    """
    lines = []
    if changes.state_dir is not None:
        lines.append(f"state\t{changes.state_dir}")
    lines.append(f"cache mtime\t{repr(changes.cache_mtime)}")
    lines.append(f"full build\t{changes.full_build}")
    lines.extend(f"forced\t{key}" for key in changes.forced)
    if changes.cache_text is None:
        lines.append("no cache")
    else:
        lines.extend(
            f"cache\t{line}" for line in changes.cache_text.split(cs.LINE_FEED)
        )
    lines.extend(f"unreadable\t{key}" for key in changes.unreadable)
    lines.extend(
        f"changed\t{key}\t{cs.FrameChange.NEW if is_new else cs.FrameChange.CHANGED}"
        for key, is_new in changes.changed
    )
    if changes.gone is not None:
        lines.append(f"gone\t{changes.gone}")
    lines.extend(f"deleted before the parse\t{key}" for key in changes.deleted_first)
    lines.extend(f"deleted\t{key}" for key in changes.deleted)
    if changes.mtimes is not None:
        lines.extend(f"mtime\t{key}\t{repr(mtime)}" for key, mtime in changes.mtimes)
    if changes.mtimes_text is not None:
        lines.append(f"mtimes\t{changes.mtimes_text}")
    if changes.merge_base is not None:
        lines.append(f"kept mtime\t{repr(changes.stamp)}")
    return lines


def require_changes(
    baseline: ChangeBaseline,
    inputs: StateInputs,
    single: tuple[Path, str | None] | None,
    graph_paths: Iterable[str] | None,
) -> FileChanges:
    """The frame's change detection from its baseline, raising when the
    frame is unavailable (#3766)."""
    changes = frame_changes(baseline, inputs, single, graph_paths)
    if changes is None:
        raise RuntimeError(ls.ENGINE_FRAME_UNAVAILABLE)
    return changes


# Whether this Python gives a name ending in a dot a suffix (3.14 on), which
# the frame's File rows and module names are told, so their extension is this
# Python's.
DOT_SUFFIX: bool = PurePath("a.").suffix == "."
# Whether this Python's `Path.resolve()` raises on a loop of links, as it
# did before 3.13 whatever `strict` said, so that the frame's File rows
# leave out the file Python's cannot place either.
_LOOP_RAISES: bool = sys.version_info < cs.FRAME_RESOLVE_LOOP_RAISES_BEFORE


def python_case_table() -> list[tuple[str, str]]:
    """`str.lower`'s table: each character it changes, and what to.

    This Python's own, which follows the Unicode version it was built with:
    the frame lowers names by it where paths compare without case, since
    Rust's Unicode is newer and lowers letters Python's does not.
    """
    return [
        (char, lowered)
        for char in map(chr, range(sys.maxunicode + 1))
        if (lowered := char.lower()) != char
    ]


@cache
def _case_table() -> list[tuple[str, str]] | None:
    """The table the frame compares names by where this Python's paths
    compare them without case (Windows), made on first use; None where they
    compare them exactly."""
    if isinstance(PurePath(), PurePosixPath):
        return None
    return python_case_table()


def path_case_table() -> list[tuple[str, str]] | None:
    """The table the engine compares paths from the root by, as the frame
    does (`_case_table`): None where this Python compares them exactly."""
    return _case_table()


def _identifier(raw: RawNodeId) -> NodeIdentifier:
    label, key, value = raw
    return (cs.NodeLabel(label), key, value)


def definition_row(raw: RawGoDefinitionRow) -> GoDefinitionRow:
    """A definition's node row as an engine built it, with the schema's own
    label."""
    label, qualified_name, properties = raw
    return GoDefinitionRow(cs.NodeLabel(label), qualified_name, dict(properties))


def definition_link(raw: RawGoDefinitionLink) -> GoDefinitionLink:
    """A relationship row of a definition, with the schema's own labels and edge
    type."""
    start, rel_type, end, properties = raw
    return GoDefinitionLink(
        _identifier(start),
        cs.RelationshipType(rel_type),
        _identifier(end),
        None if properties is None else dict(properties),
    )


def _row(raw: RawRow) -> ContainedRow:
    """A row the frame built, with the schema's own label and edge type."""
    label, properties, start, rel_type, end = raw
    return ContainedRow(
        node=NodeRow(label=cs.NodeLabel(label), properties=tuple(properties)),
        relationship=RelationshipRow(
            start=_identifier(start),
            rel_type=cs.RelationshipType(rel_type),
            end=_identifier(end),
        ),
    )


def frame_structure(
    repo_path: Path,
    project_name: str,
    markers: Iterable[str],
    exclude: frozenset[str] | None = None,
    unignore: frozenset[str] | None = None,
) -> Structure | None:
    """The frame's structure of the repository under these sets, a folder
    holding a file named as any of `markers` a package; None when the
    extension is from before it. Raises `ValueError` where Python's walk
    raises on a pattern."""
    made = engine()
    if made is None or not hasattr(made, "structure"):
        return None
    elements, rows = made.structure(
        repo_path, project_name, sorted(markers), exclude, unignore, _case_table()
    )
    return Structure(elements=tuple(elements), rows=tuple(_row(row) for row in rows))


def frame_file_rows(
    repo_path: Path,
    project_name: str,
    elements: Sequence[tuple[str, str | None]],
    paths: Sequence[Path],
) -> tuple[ContainedRow | None, ...] | None:
    """The frame's File row of each of `paths`, under the structure map
    `elements`, None for a path it cannot place under the root or whose
    folder this Python cannot resolve; None when the extension is from
    before it."""
    made = engine()
    if made is None or not hasattr(made, "file_rows"):
        return None
    rows = made.file_rows(
        repo_path,
        project_name,
        list(elements),
        list(paths),
        DOT_SUFFIX,
        _LOOP_RAISES,
        _case_table(),
    )
    return tuple(None if row is None else _row(row) for row in rows)


def frame_folder_order(
    root: Path,
    keys: Sequence[str],
    case_table: Sequence[tuple[str, str]] | None,
) -> list[str] | None:
    """`keys`, folders' paths from `root` (`.` for the root itself), in the
    order the frame's structure writes them: compared by `case_table` as
    paths that ignore case compare (Windows), and exactly without one. None
    when the extension is from before it."""
    made = engine()
    if made is None or not hasattr(made, "folder_order"):
        return None
    return made.folder_order(root, list(keys), case_table)


def _identifier_text(identifier: NodeIdentifier) -> str:
    label, key, value = identifier
    return f"{label}({key}={readable_name(str(value))})"


def row_lines(row: ContainedRow) -> list[str]:
    """A row as two lines: its node, with each property in order, then the
    edge from what contains it."""
    properties = "\t".join(
        f"{key}={readable_name(value)}" for key, value in row.node.properties
    )
    relationship = row.relationship
    return [
        f"node\t{row.node.label}\t{properties}",
        f"edge\t{_identifier_text(relationship.start)}\t{relationship.rel_type}\t{_identifier_text(relationship.end)}",
    ]


def structure_lines(structure: Structure) -> list[str]:
    """A structure as lines: each folder's map entry in order, then each
    row in the order it is written."""
    lines = [
        f"element\t{key}" if qn is None else f"element\t{key}\t{qn}"
        for key, qn in structure.elements
    ]
    lines.extend(line for row in structure.rows for line in row_lines(row))
    return lines


def structure_difference(python: Structure, frame: Structure) -> list[str]:
    """How the frame's structure differs from Python's, in order: `-` for a
    line only Python's holds, `+` for one only the frame's does."""
    # Equal structures spell the same lines.
    if python == frame:
        return []
    return _difference(structure_lines(python), structure_lines(frame))


def file_row_lines(
    paths: Sequence[Path], rows: Sequence[ContainedRow | None]
) -> list[str]:
    """Each path's File row as lines, in order, or a line naming a path
    that has none."""
    lines: list[str] = []
    for path, row in zip(paths, rows, strict=True):
        if row is None:
            lines.append(f"no row\t{readable_name(str(path))}")
        else:
            lines.extend(row_lines(row))
    return lines


def file_rows_difference(
    paths: Sequence[Path],
    python: Sequence[ContainedRow | None],
    frame: Sequence[ContainedRow | None],
) -> list[str]:
    """How the frame's File rows for `paths` differ from Python's, in order:
    `-` for a line only Python's hold, `+` for one only the frame's do."""
    # Equal rows, one to each path, spell the same lines.
    if len(python) == len(paths) and tuple(python) == tuple(frame):
        return []
    return _difference(file_row_lines(paths, python), file_row_lines(paths, frame))


def require_structure(
    repo_path: Path,
    project_name: str,
    markers: Iterable[str],
    exclude: frozenset[str] | None = None,
    unignore: frozenset[str] | None = None,
) -> Structure:
    """The frame's structure of the repository, raising when the frame is
    unavailable (#3766)."""
    found = frame_structure(repo_path, project_name, markers, exclude, unignore)
    if found is None:
        raise RuntimeError(ls.ENGINE_FRAME_UNAVAILABLE)
    return found


def require_file_rows(
    repo_path: Path,
    project_name: str,
    elements: Sequence[tuple[str, str | None]],
    paths: Sequence[Path],
) -> tuple[ContainedRow | None, ...]:
    """The frame's File rows for `paths`, raising when the frame is
    unavailable (#3766)."""
    rows = frame_file_rows(repo_path, project_name, elements, paths)
    if rows is None:
        raise RuntimeError(ls.ENGINE_FRAME_UNAVAILABLE)
    return rows


def modules_compared() -> bool:
    """Whether a run's module-name plan is compared: with the frame on or a
    check in place, unless the check cannot compare this run."""
    check = CHECK
    if check is None:
        return _asked_in_production()
    return check.compares_modules()


@cache
def naming_rules() -> ModuleNaming | None:
    """The language tables the frame names modules by, as the definition
    processor's naming reads them, or None when the extension is from before
    the merge: each extension's language, the families, the module
    extensions a stem drops whole and the prefix marking a declaration, the
    files named after their folder, and a notebook's suffix."""
    naming_type = getattr(rust_extension(), "ModuleNaming", None)
    if naming_type is None:
        return None
    languages = {
        extension: language
        for spec in LANGUAGE_SPECS.values()
        for extension in spec.file_extensions
        # A component keeps its full name (Card.vue and Card.ts can coexist).
        # Only suffixes stripped for naming belong in the native plan.
        if extension not in cs.COMPONENT_EXTENSIONS
        and (language := get_language_for_extension(extension)) is not None
    }
    return naming_type(
        sorted(languages.items()),
        [sorted(family) for family in cs.LANGUAGE_FAMILIES],
        list(cs.JS_TS_MODULE_EXTENSIONS),
        cs.DECLARATION_EXT_PREFIX,
        [*cs.PY_PACKAGE_INIT_FILES, cs.MOD_RS],
        cs.EXT_IPYNB,
    )


def frame_module_plan(
    repo_path: Path,
    project_name: str,
    claims: Sequence[ModuleClaim],
    exclude: frozenset[str] | None = None,
    unignore: frozenset[str] | None = None,
) -> tuple[PlannedModule, ...] | None:
    """The frame's module-name plan for the files a run parsed into the
    module map, by qualified name; None when the extension is from before
    the merge. Raises `ValueError` where Python raises on a pattern."""
    made = engine()
    naming = naming_rules()
    if made is None or naming is None or not hasattr(made, cs.EG_RUST_MODULE_PLAN):
        return None
    return tuple(
        made.module_plan(
            repo_path,
            project_name,
            naming,
            list(claims),
            DOT_SUFFIX,
            exclude,
            unignore,
        )
    )


def module_lines(modules: Iterable[tuple[str, str, str | None]]) -> list[str]:
    """Modules, each `(qualified name, path, language)`, as `index.txt`'s
    `module` lines, sorted as it writes them."""
    # Here, not at the top: the hand-off module reads the notebook rule from
    # the parsers, whose structure processor imports this module.
    from .handoff import module_line

    return sorted(module_line(qn, path, language) for qn, path, language in modules)


def python_modules(
    repo_path: Path, modules: Mapping[str, Path]
) -> list[tuple[str, str, str | None]]:
    """The definition processor's module map as the frame's plan holds its
    modules: each name, with its file's path from the root and language."""
    from .handoff import module_language

    return [
        (qn, cached_relative_path(path, repo_path).as_posix(), module_language(path))
        for qn, path in modules.items()
    ]


def modules_difference(
    repo_path: Path,
    python: Mapping[str, Path],
    frame: Iterable[tuple[str, str, str | None]],
) -> list[str]:
    """How the frame's module-name plan differs from Python's module map,
    line by line of `index.txt`: `-` for a line only Python's holds, `+` for
    one only the frame's does."""
    return _difference(
        module_lines(python_modules(repo_path, python)), module_lines(frame)
    )


class ModulePlan:
    """The frame's module-name plan for one run, which pass 2 names the
    run's modules by from phase 3's step 12 (docs/reports/PHASE3_GO.md,
    section 4), with Python's naming beside it.

    `answer` is the frame's plan for `claims`, or what the frame raised
    making it. The claims are the files the run is about to parse into the
    module map, and on a run that leaves files alone (a sync) every other
    file the walk holds that claims a module too, so the plan is a fresh
    index's; `parsed` then names the files the run parses, the ones whose
    names it compares. Pass 2 asks `name` for each module it parses, given
    the name Python's naming gives it, and uses the plan's wherever the two
    agree. Where they part, the run goes on with Python's names from that
    module on, as runs went on with Python's answers beside the frame's
    other parts (docs/reports/PHASE2_FRAME.md, section 4), and
    `modules_for_run` names the difference once pass 2 is done; a run a
    check compares keeps the plan's names while the frame is on, as `CHECK`
    says. Python's own names are kept in `python` for that comparison.
    """

    __slots__ = (
        "_keeps_planned",
        "_names",
        "_on_python",
        "_parsed",
        "answer",
        "claims",
        "python",
    )

    def __init__(
        self,
        claims: Sequence[ModuleClaim],
        answer: tuple[PlannedModule, ...] | BaseException,
        keeps_planned: bool,
        parsed: Collection[str] | None = None,
    ) -> None:
        self.claims = tuple(claims)
        self.answer = answer
        self._names = (
            {}
            if isinstance(answer, BaseException)
            else {path: qn for qn, path, _language in answer}
        )
        self._keeps_planned = keeps_planned
        self._parsed = None if parsed is None else frozenset(parsed)
        self._on_python = False
        self.python: dict[str, Path] = {}

    def name(self, rel_path: str, path: Path, python: str) -> str:
        """The name of the module of the file at `rel_path` (`path` as the
        walk spells it), which Python's naming calls `python`: the plan's
        while the two agree, Python's for a file the plan does not hold."""
        self.python[python] = path
        planned = self._names.get(rel_path)
        if planned is None or self._on_python:
            return python
        if planned != python and not self._keeps_planned:
            self._on_python = True
            return python
        return planned

    def answered(self) -> tuple[PlannedModule, ...]:
        """The frame's plan for the files the run parses, raising what the
        frame raised making it."""
        if isinstance(self.answer, BaseException):
            raise self.answer
        if self._parsed is None:
            return self.answer
        return tuple(module for module in self.answer if module[1] in self._parsed)


def module_plan_for_run(
    repo_path: Path,
    project_name: str,
    claims: Sequence[ModuleClaim],
    exclude: frozenset[str] | None,
    unignore: frozenset[str] | None,
    parsed: Collection[str] | None = None,
) -> ModulePlan | None:
    """The frame's module-name plan for a run's claims, for pass 2 to name
    the modules of the files it parses by (`parsed`, by their paths from the
    root, when the claims hold more); None on a run `modules_compared` says
    is not compared, which keeps Python's naming, or when the extension is
    from before the merge.

    Whatever the frame raises on the way (`_frame_failed`) leaves a plan
    with no names, so the run keeps Python's, and `modules_for_run` reports
    it as the difference it is.
    """
    if not modules_compared():
        return None
    keeps_planned = CHECK is not None and ENABLED
    try:
        answer = frame_module_plan(repo_path, project_name, claims, exclude, unignore)
    except BaseException as error:
        if not _frame_failed(error):
            raise
        return ModulePlan(claims, error, keeps_planned, parsed)
    if answer is None:
        return None
    return ModulePlan(claims, answer, keeps_planned, parsed)


def modules_for_run(
    repo_path: Path,
    project_name: str,
    claims: Sequence[ModuleClaim],
    exclude: frozenset[str] | None,
    unignore: frozenset[str] | None,
    python: Mapping[str, Path],
    planned: ModulePlan | None = None,
) -> None:
    """Compare the frame's module-name plan for a run's claims with the
    module map Python's pass 2 filled from the same files.

    For a run `modules_compared` says is compared. A run with no plan
    (`planned`) goes on with Python's map whatever the comparison finds
    (docs/reports/PHASE2_FRAME.md, section 3); one with a plan compares the
    plan pass 2 named its modules by, made for `claims`, with `python`, the
    names Python's naming gave the files the run parsed, and goes on with
    the names `ModulePlan.name` chose. A difference is told to the check,
    or, with no check, named in one warning.
    """
    check = CHECK
    compared = _compared(
        (
            (
                lambda: frame_module_plan(
                    repo_path, project_name, claims, exclude, unignore
                )
            )
            if planned is None
            else planned.answered
        ),
        lambda frame: modules_difference(repo_path, python, frame),
    )
    if compared is None:
        return
    _frame, difference = compared
    _warned(
        repo_path,
        difference,
        None if check is None else check.modules_differ,
        "The Rust engine's module names for {repo} differ from Python's, first at {first}; this run uses Python's",
    )
