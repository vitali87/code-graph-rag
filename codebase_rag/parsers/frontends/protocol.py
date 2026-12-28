"""The `LanguageFrontend` / `EmittingFrontend` contract and the `SemanticFacts`
bundle (issue #1178). Generalized from the proven Roslyn/C# integration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Protocol, runtime_checkable

from ...constants.graph import EdgeResolution
from ...constants.languages import SupportedLanguage
from ...services import IngestorProtocol
from ...types_defs import FunctionRegistryTrieProtocol, SimpleNameLookup, SiteSpan
from ..csharp_frontend.schemas import MemberFacts
from ..emissions import FrontendEmitResult
from ..scip.schema import GeneratedItem, Point

# Call-site join key: (rel_file, name_token_line, name_token_byte_col, simple_name).
# The NAME token, not the expression start: nested invocations (`Make().Handle(x)`)
# share a start position but their name tokens never collide. Columns are BYTE
# offsets so a compiler's UTF-16 columns must be re-measured in UTF-8 to match
# tree-sitter (issue #1178, faithful to the Roslyn contract).
CallSiteKey = tuple[str, int, int, str]

# A class's base-type kinds: (rel_file, type_start_line) -> {base_simple_name: kind}
# where kind is "class" (INHERITS) or "interface" (IMPLEMENTS).
BaseKindMap = dict[tuple[str, int], dict[str, str]]


@dataclass(frozen=True)
class ResolvedCallSite:
    """The declaration a call binds to, per the language's compiler (overloads by
    argument type, extension/receiver binding, interface dispatch)."""

    name: str
    target_file: str
    target_line: int
    target_col: int
    # Generated members join on their owning declaration and signature.
    generated_target: tuple[str, str] | None = None
    # For a call writing through arguments, indexed by the call-site
    # argument position. A negative slot denotes a non-output argument.
    output_ordinals: tuple[int, ...] = ()


@dataclass(frozen=True)
class QueryCall:
    """An implicit call keyed on the enclosing member (LINQ or Scala synthetics)."""

    caller_file: str
    caller_line: int
    caller_col: int
    target_file: str
    target_line: int
    target_col: int
    site: SiteSpan | None = None
    resolution: EdgeResolution = EdgeResolution.EXACT


@dataclass(frozen=True)
class ImplementsPair:
    """A compiler-proven IMPLEMENTS edge between two declarations.

    Join by relative path, line and byte column. Both sides supply the
    location their language indexes, such as a Go type identifier or
    the start of a Rust declaration. An impl block can live apart from
    either declaration.
    """

    impl_file: str
    impl_line: int
    impl_col: int
    iface_file: str
    iface_line: int
    iface_col: int


@dataclass
class SemanticFacts:
    """Everything one frontend run learned about the repo. Every family is OPTIONAL
    per language (a Phase-2 frontend fills only what its compiler models); the
    processors apply each non-empty family and fall back per-miss to the tree-sitter
    heuristics. A FRESH instance per run -- the maps are handed to mutable processor
    state, so a shared constant would alias across runs (issue #1178)."""

    # The two families every compiler frontend fills (Go/TS/Java/Rust-SCIP, #1179+).
    resolved_call_sites: dict[CallSiteKey, ResolvedCallSite] = field(
        default_factory=dict
    )
    # Sites the compiler resolved to a metadata/external declaration: proof the call
    # leaves the repo, so the name-trie fallback must not fabricate a first-party edge.
    external_sites: set[CallSiteKey] = field(default_factory=set)
    # Conflicting exports are invalid in TypeScript. Neither a checker
    # recovery symbol nor the fallback's first matching name proves a call.
    ambiguous_sites: set[CallSiteKey] = field(default_factory=set)
    # Calls through a member a type only declares (`store.set(1)` on an
    # interface), and the functions the checker saw assigned to that member:
    # the known ones, since a value typed `any` hides its own.
    member_sites: dict[CallSiteKey, tuple[ResolvedCallSite, ...]] = field(
        default_factory=dict
    )
    # Declared names in PHP lookup order, keyed by relative path, line
    # and byte column. The graph can also join inherited methods by name.
    php_names: dict[tuple[str, int, int], tuple[str, ...]] = field(default_factory=dict)
    # A missing key is unanalysed. None is a module outside the selected
    # files. An import and a require can select different package exports.
    module_resolutions: dict[tuple[str, str, bool], str | None] = field(
        default_factory=dict
    )
    expression_types: dict[tuple[str, int, int], ResolvedCallSite] = field(
        default_factory=dict
    )
    # One symbol can have multiple interface declarations.
    base_targets: dict[tuple[str, int, int], tuple[ResolvedCallSite, ...]] = field(
        default_factory=dict
    )
    base_kinds: BaseKindMap = field(default_factory=dict)
    partial_groups: list[list[tuple[str, int]]] = field(default_factory=list)
    query_calls: list[QueryCall] = field(default_factory=list)
    # IMPLEMENTS edges for a structurally-typed language with no syntactic base
    # list (Go #1179); languages with a base list use `base_kinds` instead.
    implements_pairs: list[ImplementsPair] = field(default_factory=list)
    # Repo-relative module roots (`.` for the repository's own) the compiler
    # analysed in full. A pair it did not report within one of them does not
    # hold (Go #2483); a root missing here was never analysed, or its run
    # failed. Not counted by `is_empty`: a run can analyse and find nothing.
    analysed_roots: tuple[str, ...] = ()
    # The module roots, spelled as `analysed_roots` is, whose analysis did not
    # finish this run (a timeout, a crash, a process the kernel killed for
    # memory), every root when the tool's build or the wait for its lock ran
    # out of time: the fallback answered for them, so the run marks their
    # files for the next one to read again (Go #1462).
    degraded_roots: tuple[str, ...] = ()
    # The repo-relative files those analyses type-checked: a build reads only
    # the files its GOOS and tags select, so a pair resting on any other file
    # was never compared, and the fallback keeps it (PR #3360 review).
    checked_files: frozenset[str] = frozenset()
    # The declarations (file, line, col) of the types and interfaces those
    # analyses compared: a pair resting on any other is the fallback's too.
    compared_types: frozenset[tuple[str, int, int]] = frozenset()
    # Pairs those analyses refused although the names match, where a pair's
    # absence alone does not say so: across two modules of the repository.
    refuted_pairs: tuple[ImplementsPair, ...] = ()
    # Per invocation argument, the locals/parameters the compiler proves
    # reach it (C# Roslyn today, issue #1187). The flow walk unions their
    # taint with its own syntactic evaluation, so an expression shape the
    # walker cannot thread still propagates.
    arg_flows: dict[CallSiteKey, dict[int, frozenset[str]]] = field(
        default_factory=dict
    )
    # Per local declarator (keyed at its name token), the locals/parameters
    # the compiler proves reach its initializer.
    bind_flows: dict[CallSiteKey, frozenset[str]] = field(default_factory=dict)

    # Per call site, the argument INDEX -> the local/parameter the callee writes
    # through an `out`/`ref` parameter: the mirror of arg_flows, so a variable
    # filled by the call carries what the call produced.
    out_writes: dict[CallSiteKey, dict[int, str]] = field(default_factory=dict)

    members: MemberFacts | None = None
    invisible_constructs: list[GeneratedItem] = field(default_factory=list)
    override_pairs: set[tuple[Point, Point]] = field(default_factory=set)

    def is_empty(self) -> bool:
        return not (
            self.resolved_call_sites
            or self.external_sites
            or self.ambiguous_sites
            or self.member_sites
            or self.php_names
            or self.module_resolutions
            or self.expression_types
            or self.base_targets
            or self.base_kinds
            or self.partial_groups
            or self.query_calls
            or self.implements_pairs
            or self.arg_flows
            or self.bind_flows
            or self.out_writes
            or self.members
            or self.invisible_constructs
            or self.override_pairs
        )


def empty_facts() -> SemanticFacts:
    """A fresh empty bundle -- the degradation result when a toolchain is absent."""
    return SemanticFacts()


@runtime_checkable
class LanguageFrontend(Protocol):
    """A compiler fact provider for one language. `available()` gates on the
    toolchain, `applies()` on the repo containing a discoverable project; a False
    from either degrades to the pure tree-sitter graph."""

    language: SupportedLanguage

    def available(self) -> bool: ...

    def applies(self, repo_path: Path) -> bool: ...

    # `rescued_files` are the repo-relative files the indexing walk keeps
    # although a default-excluded directory name is on their path; a
    # whole-repo tool that skips those names must still cover them, or they
    # reach the graph without compiler facts (review of PR 2490).
    def run(
        self,
        repo_path: Path,
        files: Sequence[Path],
        rescued_files: frozenset[str] = frozenset(),
    ) -> SemanticFacts: ...


class FrontendPhase(StrEnum):
    # Run before the tree-sitter definition pass (libclang LIBCLANG mode emits its
    # own Function nodes, and Pass 2 skips the files it covered).
    BEFORE_DEFINITIONS = "before_definitions"
    # Run after the definition pass (libclang HYBRID mode attributes macro calls to
    # the tree-sitter spans that already exist).
    AFTER_DEFINITIONS = "after_definitions"


@dataclass
class FrontendEmitContext:
    """The builder's file selection and module names for an emitting pass.

    Existing adapters can still use the sink. New ones return ordered facts
    so publication and source tracking happen together in the builder.
    """

    ingestor: IngestorProtocol
    repo_path: Path
    project_name: str
    compdb_dir: Path
    module_names: dict[str, str]
    function_registry: FunctionRegistryTrieProtocol | None = None
    simple_name_lookup: SimpleNameLookup | None = None
    structural_elements: dict[Path, str | None] | None = None
    exclude_paths: frozenset[str] | None = None
    unignore_paths: frozenset[str] | None = None
    state_dir: Path | None = None
    parser_fingerprint: str | None = None


@runtime_checkable
class EmittingFrontend(Protocol):
    """A frontend that also emits graph elements the backbone cannot produce, in a
    declared run phase (the C++ libclang integration)."""

    language: SupportedLanguage

    # Read-only: the C++ frontend derives it from the configured mode, and
    # the registry only reads it.
    @property
    def phase(self) -> FrontendPhase: ...

    def available(self) -> bool: ...

    def applies(self, repo_path: Path) -> bool: ...

    def emit(self, ctx: FrontendEmitContext) -> FrontendEmitResult: ...
