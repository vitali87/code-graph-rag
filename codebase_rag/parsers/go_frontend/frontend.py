# Go's semantic frontend (issue #1179): the facts of a go/packages + go/types
# run over the target module, which the tree-sitter name trie cannot derive (the
# exact first-party callee of every call expression, embedded-struct method
# promotion and scope shadowing resolved by the real type rules, and the sites
# where an external callee or a function value rules out a direct local target
# of the same name), and whether one can run. The Rust engine builds, runs and
# reads the bundled tool (`gotypes/`, `go_type_checker.py`). Every join key that
# misses falls back to the heuristics, and no go toolchain, no go.mod, or a
# build failure all leave the facts empty, so indexing stays pure tree-sitter.
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from ... import constants as cs
from ...config import settings
from ...go_sources import discover_go_module_paths
from ...utils.path_utils import program_on_path
from ..frontend_mode import resolve_frontend_mode

# Call-site join key: (rel_file, name_token_line, name_token_byte_col, simple_name).
# The NAME token, not the call-expression start: nested calls (`make().Handle(x)`
# wrap `make()`) share a start position, but their name tokens never collide.
# Columns are 0-based BYTE offsets on both sides, matching tree-sitter.
CallSiteKey = tuple[str, int, int, str]


class GoCallSite(NamedTuple):
    """Resolved target of one call: the first-party declaration cgr ingested."""

    name: str
    target_file: str
    target_line: int
    target_col: int


class GoImplements(NamedTuple):
    """A types.Implements-proven IMPLEMENTS edge: the implementer and the
    interface each as the declaring identifier's (file, line, col). A pure
    position-join -- Go reuses simple type names across packages, so the
    consumer resolves both ends by location, never by name."""

    impl_file: str
    impl_line: int
    impl_col: int
    iface_file: str
    iface_line: int
    iface_col: int


class GoSemanticFacts(NamedTuple):
    """Everything one gotypes run learned about the module."""

    call_sites: dict[CallSiteKey, GoCallSite]
    # The compiler found an external callee or a call through a variable.
    # Neither permits guessing a local declaration from the name.
    external_sites: set[CallSiteKey]
    # First-party concrete-type -> first-party interface pairs the compiler
    # proved. With them loaded they are the only Go IMPLEMENTS edges; without
    # them, the tree-sitter path matches method names and arities instead
    # (issue #2483), since there is no syntactic base list to read.
    implements: list[GoImplements]
    # Module anchors whose tool run FAILED (timeout, crash, unparseable
    # output), or every anchor, when the tool's build or the wait for its
    # lock ran out of time. A failed anchor drops only
    # its own module to the heuristics, which is deliberate -- one wedged
    # build must not blind a ten-module repo -- but the degradation has to
    # be recorded or it is invisible: a module the tool never analysed is
    # otherwise indistinguishable from one it analysed and found nothing in,
    # and the graph ends up compiler-accurate for some modules and heuristic
    # for others with nothing saying which (issue #1462). Empty on a fully
    # successful run, so a reader can trust it.
    #
    # A TUPLE, not a list, and that is why it can carry a default at all: a
    # NamedTuple default is one shared object, so a mutable `[]` would alias
    # across every run that omitted it. An empty tuple is immutable and safe
    # to share.
    degraded_modules: tuple[str, ...] = ()
    # Module anchors whose tool run SUCCEEDED, spelled as `degraded_modules`
    # is. Within one, the implements pairs above are the whole answer, even
    # an empty one; the name-and-arity fallback keeps to the rest (#2483).
    analysed_modules: tuple[str, ...] = ()
    # The repo-relative files those runs type-checked. A run sees only the
    # files the current build selects, so a file for another GOOS or build
    # tag, or one of a package that failed to type-check, was never compared:
    # the pairs above are the answer only where every file a pair rests on
    # is here (PR #3360 review).
    checked_files: frozenset[str] = frozenset()
    # The declarations (file, line, col) of the types and interfaces the
    # runs compared. A checked file can declare one they skip, a generic
    # type or interface, and no pair says anything of it.
    compared_types: frozenset[tuple[str, int, int]] = frozenset()
    # Pairs across two in-repo modules whose method names all match and that
    # the compiler refused. Within one module a pair's absence says so.
    refuted: tuple[GoImplements, ...] = ()


def go_frontend_available() -> bool:
    return program_on_path(cs.GO_TOOLCHAIN_COMMAND) is not None


def resolve_go_frontend() -> cs.GoFrontend:
    # The single source of truth for the EFFECTIVE frontend: without a go
    # toolchain every gotypes-backed mode (AUTO, and an explicit GOTYPES, which
    # the graph build degrades to tree-sitter with a warning) resolves to
    # TREESITTER; with one, AUTO means GOTYPES.
    return resolve_frontend_mode(
        settings.GO_FRONTEND,
        cs.GoFrontend.TREESITTER,
        go_frontend_available,
        auto=cs.GoFrontend.AUTO,
        auto_resolves_to=cs.GoFrontend.GOTYPES,
    )


def find_go_module(repo_path: Path) -> Path | None:
    # The root-most module's go.mod (shortest anchor path), or None when the
    # repo has no non-ignored go.mod. Applicability only needs its presence;
    # the path is used for logging.
    mappings = discover_go_module_paths(repo_path)
    if not mappings:
        return None
    anchor = min(
        (anchor_dir for _, _, anchor_dir in mappings), key=lambda p: len(str(p))
    )
    return anchor / cs.DEP_FILE_GOMOD


def go_module_roots(repo_path: Path) -> frozenset[str]:
    """The module roots a run of the type checker covers, as its facts name
    them (`.` for the repository's own): each is analysed or degraded by a run
    that builds the helper, so a root missing here is one no run will check
    again."""
    return frozenset(
        cs.PATH_CURRENT_DIR
        if anchor == repo_path
        else anchor.relative_to(repo_path).as_posix()
        for _module, _dotted, anchor in discover_go_module_paths(repo_path)
    )
