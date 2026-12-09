"""First-party unresolved references introduced by an edit (issue #3250).

Reports three classes of broken references added in touched files:
1. Named imports from a first-party module that does not define or export the
   name (`from a import gone`, TS `import { gone } from "./w"`), as well as
   missing relative JS/TS modules and missing first-party Python modules.
2. Attribute calls on a first-party module object (`a.nothing(2)`, TS
   `w.nothing()`), when the target module binds no such attribute.
3. Bare-name calls that bind to nothing in local, enclosing, module, import or
   builtin scope (`helperr(1)`, TS `padd("y")`), flagged as findings when
   evidence is complete and as hints (`finding=False`) under dynamic scope
   (`exec`, `eval`, `globals()`, unfollowed star imports, JS `with`).
"""

from __future__ import annotations

import ast
import builtins
import posixpath
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from difflib import SequenceMatcher, get_close_matches
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol, TypedDict

from tree_sitter import Node

from . import constants as cs
from .language_spec import get_language_for_extension
from .parser_loader import load_parsers
from .types_defs import JsonValue
from .utils.json_io import loads_json, strip_jsonc
from .utils.source_encoding import decode_source

if TYPE_CHECKING:
    from .structural_delta import ImportBinding, Snapshot, SymbolDelta


class UnresolvedReference(TypedDict):
    """A first-party reference introduced by the edit that resolves to nothing."""

    path: str
    line: int
    col: int
    kind: cs.UnresolvedRefKind
    name: str
    target: str | None
    finding: bool
    suggestion: str | None


class _ScopedRef(NamedTuple):
    """An unresolved reference tagged with its enclosing scope label."""

    scope: str
    ref: UnresolvedReference


class _BindingOracle(Protocol):
    def binds(
        self,
        module: str,
        path: str,
        name: str,
        seen: frozenset[tuple[str, str]] = frozenset(),
        *,
        for_callers: bool = False,
    ) -> bool: ...

    def source(self, path: str) -> str | None: ...


_PY_BUILTINS: frozenset[str] = frozenset(dir(builtins)) | frozenset(
    {
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__spec__",
        "__builtins__",
        "__annotations__",
        "__cached__",
        "__loader__",
        "__path__",
        "__all__",
        "__debug__",
    }
)
_PY_MODULE_DUNDERS: frozenset[str] = frozenset(
    {
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__spec__",
        "__path__",
        "__all__",
        "__dict__",
        "__loader__",
        "__cached__",
        "__annotations__",
    }
)
_PY_DYNAMIC_CALLS: frozenset[str] = frozenset(
    {"exec", "eval", "globals", "locals", "vars"}
)
_PY_MODULE_GETATTR = "__getattr__"
_PY_DUNDER_ALL = "__all__"

_JS_GLOBALS: frozenset[str] = (
    cs.JS_GLOBAL_VALUE_NAMES
    | cs.JS_TS_GLOBAL_RECEIVER_TYPES
    | frozenset(
        {
            "require",
            "fetch",
            "setImmediate",
            "clearImmediate",
            "structuredClone",
            "atob",
            "btoa",
            "eval",
            "escape",
            "unescape",
            "describe",
            "it",
            "test",
            "expect",
            "beforeEach",
            "afterEach",
            "beforeAll",
            "afterAll",
            "vi",
            "jest",
            "alert",
            "confirm",
            "prompt",
            "requestAnimationFrame",
            "cancelAnimationFrame",
            "super",
            "import",
            "process",
            "window",
            "document",
            "global",
            "self",
            "crypto",
            "performance",
            "navigator",
            "location",
            "localStorage",
            "sessionStorage",
            "CustomEvent",
            "WritableStream",
            "TransformStream",
            "WebAssembly",
            "Boolean",
            "Number",
            "String",
            "Array",
            "Object",
            "Function",
            "undefined",
            "NaN",
            "Infinity",
            "__dirname",
            "__filename",
            "module",
            "exports",
        }
    )
)


_EXT_ORIGIN_PREFIX = "\0ext:"


class _JsDirectExports(NamedTuple):
    """Direct exports and re-export targets of a single JS/TS file."""

    names: frozenset[str]
    dynamic: bool
    star_targets: tuple[tuple[str, str], ...]
    named_reexports: tuple[tuple[str, str, str], ...] = ()
    namespace_exports: tuple[tuple[str, str], ...] = ()
    local_imports: tuple[tuple[str, str, str], ...] = ()
    local_exports: tuple[tuple[str, str], ...] = ()
    external_reexports: tuple[tuple[str, str, str], ...] = ()
    default_local_name: str | None = None
    opaque: bool = False


class _JsExportStatus(Enum):
    FOUND = "found"
    NOT_FOUND = "not_found"
    AMBIGUOUS = "ambiguous"
    DYNAMIC = "dynamic"


class _TsPathRule(NamedTuple):
    """One `compilerOptions.paths` entry with its resolving base directories."""

    prefix: str
    suffix: str
    wildcard: bool
    targets: tuple[tuple[Path, str], ...]


class _JsModuleSurface(NamedTuple):
    """All names (values and TS types) a JS/TS module exports, plus dynamism."""

    names: frozenset[str]
    dynamic: bool


class _PyModuleSurface(NamedTuple):
    """Exported/bound names of a Python module, plus dynamism and `__all__`."""

    names: frozenset[str]
    has_getattr: bool
    has_unfollowed_star: bool
    dunder_all: frozenset[str] | None = None
    dunder_all_dynamic: bool = False


class _BaseBindingOracle:
    """Binding oracle backed by a pre-edit snapshot and `base_source`."""

    __slots__ = ("ctx",)

    def __init__(self, ctx: _AnalyzerContext) -> None:
        self.ctx = ctx

    def binds(
        self,
        module: str,
        path: str,
        name: str,
        seen: frozenset[tuple[str, str]] = frozenset(),
        *,
        for_callers: bool = False,
    ) -> bool:
        _ = (seen, for_callers)
        if path and Path(path).suffix in (".py", ".pyi"):
            if self.ctx.py_ast(path) is not None:
                surface = self.ctx.py_surface(module, path)
                return name in surface.names
        if f"{module}{cs.SEPARATOR_DOT}{name}" in self.ctx.snapshot.definitions:
            return True
        surface = self.ctx.py_surface(module, path)
        return name in surface.names

    def source(self, path: str) -> str | None:
        return self.ctx.read_text(path)


class _AnalyzerContext:
    """Shared caches across one snapshot's unresolved-reference pass."""

    __slots__ = (
        "snapshot",
        "still",
        "repo_root",
        "source_override",
        "overridden_paths",
        "module_paths",
        "path_to_module",
        "project_prefix",
        "py_source_roots",
        "first_party_py_tops",
        "_py_asts",
        "_py_surfaces",
        "_js_direct_exports",
        "_js_surfaces",
        "_js_export_cache",
        "_py_pkg_state",
        "_py_pkg_visiting",
        "_ts_rules_by_dir",
        "_bindings_by_path",
    )

    def __init__(
        self,
        snapshot: Snapshot,
        still: _BindingOracle | None,
        repo_root: Path | None,
        *,
        source_override: Callable[[str], bytes | None] | None = None,
        overridden_paths: frozenset[str] = frozenset(),
    ) -> None:
        self.snapshot = snapshot
        self.still: _BindingOracle = (
            still if still is not None else _BaseBindingOracle(self)
        )
        self.repo_root = repo_root
        self.source_override = source_override
        self.overridden_paths = overridden_paths
        module_paths = _collect_module_paths(snapshot)
        self.module_paths = module_paths
        self.path_to_module = {p: qn for qn, p in module_paths.items() if p}
        self.project_prefix = _detect_project_prefix(module_paths)
        if repo_root is not None:
            # Deferred so importing structural_delta does not pull the parser
            # package in at CLI start-up (test_cli_startup_imports).
            from .parsers.python_source_roots import discover_python_source_roots

            self.py_source_roots = discover_python_source_roots(repo_root)
        else:
            self.py_source_roots = {}
        self.first_party_py_tops = _collect_py_top_segments(
            module_paths, self.project_prefix
        ) | frozenset(self.py_source_roots.keys())
        self._py_asts: dict[str, ast.Module | None] = {}
        self._py_surfaces: dict[str, _PyModuleSurface] = {}
        self._js_direct_exports: dict[str, _JsDirectExports] = {}
        self._js_surfaces: dict[str, _JsModuleSurface] = {}
        self._js_export_cache: dict[tuple[str, str], _JsExportStatus] = {}
        self._py_pkg_state: dict[
            str, tuple[dict[str, tuple[str, str]], frozenset[str], bool]
        ] = {}
        self._py_pkg_visiting: set[str] = set()
        self._ts_rules_by_dir: dict[tuple[str, ...], tuple[_TsPathRule, ...]] = {}
        by_path: dict[str, list[ImportBinding]] = {}
        for binding in snapshot.bindings:
            by_path.setdefault(binding.importer_path, []).append(binding)
        self._bindings_by_path = by_path

    def _has_root_py_top(self, top_level: str) -> bool:
        """Match the indexer's root-first check (`import_processor._is_local_module`)."""
        if self.repo_root is None:
            return False
        if any(self.file_exists(init) for init in cs.PY_PACKAGE_INIT_FILES):
            return top_level == self.project_prefix
        if any(self.file_exists(f"{top_level}{ext}") for ext in cs.PY_EXTENSIONS):
            return True
        if self.project_prefix:
            root_top_qn = f"{self.project_prefix}{cs.SEPARATOR_DOT}{top_level}"
            if root_top_qn in self.module_paths and (
                self.source_override is None
                or self.file_exists(self.module_paths[root_top_qn])
            ):
                return True
        return (self.repo_root / top_level).is_dir()

    def resolve_py_absolute_qn(self, module_name: str, project_prefix: str) -> str:
        """Map an absolute Python import name: repo root first, then source roots."""
        root_qn = f"{project_prefix}{cs.SEPARATOR_DOT}{module_name}"
        if self.repo_root is not None and self.py_source_roots:
            top = module_name.split(cs.SEPARATOR_DOT, 1)[0]
            if self._has_root_py_top(top):
                return root_qn
            from .parsers.python_source_roots import resolve_via_source_roots

            mapped = resolve_via_source_roots(
                self.repo_root, self.py_source_roots, module_name
            )
            if mapped is not None:
                return f"{project_prefix}{cs.SEPARATOR_DOT}{mapped}"
        return root_qn

    def read_text(self, path: str) -> str | None:
        if self.source_override is not None and path in self.overridden_paths:
            raw = self.source_override(path)
            return None if raw is None else decode_source(raw, Path(path))
        if self.repo_root is None:
            return None
        file_path = self.repo_root / path
        if not file_path.is_file():
            return None
        try:
            return decode_source(file_path.read_bytes(), file_path)
        except OSError:
            return None

    def file_exists(self, rel_path: str) -> bool:
        if self.source_override is not None and rel_path in self.overridden_paths:
            return self.source_override(rel_path) is not None
        if self.repo_root is None:
            return False
        return (self.repo_root / rel_path).is_file()

    def _rel_if_exists(self, candidate: Path) -> str | None:
        if self.repo_root is None:
            return None
        try:
            rel = candidate.resolve().relative_to(self.repo_root.resolve()).as_posix()
        except ValueError:
            return None
        return rel if self.file_exists(rel) else None

    def py_submodule_path(self, pkg_qn: str, pkg_path: str, name: str) -> str | None:
        sub_qn = f"{pkg_qn}{cs.SEPARATOR_DOT}{name}"
        if sub_qn in self.module_paths:
            mod_path = self.module_paths[sub_qn]
            if self.source_override is None or self.file_exists(mod_path):
                return mod_path
        if (
            self.repo_root is None
            or Path(pkg_path).name not in cs.PY_PACKAGE_INIT_FILES
        ):
            return None
        pkg_dir = (self.repo_root / pkg_path).parent
        candidates = (
            pkg_dir / f"{name}.py",
            pkg_dir / f"{name}.pyi",
            pkg_dir / name / cs.INIT_PY,
            pkg_dir / name / "__init__.pyi",
        )
        for candidate in candidates:
            if (rel := self._rel_if_exists(candidate)) is not None:
                return rel
        subdir = pkg_dir / name
        if subdir.is_dir():
            return subdir.relative_to(self.repo_root).as_posix()
        return None

    def resolve_py_module_path(self, mod_qn: str) -> str | None:
        if mod_qn in self.module_paths:
            mod_path = self.module_paths[mod_qn]
            if self.source_override is None or self.file_exists(mod_path):
                return mod_path
        if self.repo_root is None or not self.project_prefix:
            return None
        prefix = f"{self.project_prefix}{cs.SEPARATOR_DOT}"
        if not mod_qn.startswith(prefix):
            return None
        rel_parts = mod_qn[len(prefix) :].split(cs.SEPARATOR_DOT)
        base = self.repo_root.joinpath(*rel_parts)
        candidates = (
            base.with_suffix(".py"),
            base.with_suffix(".pyi"),
            base / cs.INIT_PY,
            base / "__init__.pyi",
        )
        for candidate in candidates:
            if (rel := self._rel_if_exists(candidate)) is not None:
                return rel
        return None

    def py_namespace_dir_exists(self, mod_qn: str) -> bool:
        prefix = f"{mod_qn}{cs.SEPARATOR_DOT}"
        if any(
            qn.startswith(prefix)
            and (self.source_override is None or self.file_exists(p))
            for qn, p in self.module_paths.items()
        ):
            return True
        if self.repo_root is None or not self.project_prefix:
            return False
        proj_prefix = f"{self.project_prefix}{cs.SEPARATOR_DOT}"
        if not mod_qn.startswith(proj_prefix):
            return False
        rel_parts = mod_qn[len(proj_prefix) :].split(cs.SEPARATOR_DOT)
        return self.repo_root.joinpath(*rel_parts).is_dir()

    def resolve_js_relative_path(self, importer_path: str, spec: str) -> str | None:
        if self.repo_root is None or not spec.startswith("."):
            return None
        base = (self.repo_root / importer_path).parent / spec
        for candidate in _js_relative_candidates(base):
            if (rel := self._rel_if_exists(candidate)) is not None:
                return rel
        return None

    def _ts_rules_for(self, importer_path: str) -> tuple[_TsPathRule, ...]:
        if self.repo_root is None:
            return ()
        dir_parts = Path(importer_path).parent.parts
        dir_key = () if dir_parts == (".",) else dir_parts
        if dir_key in self._ts_rules_by_dir:
            return self._ts_rules_by_dir[dir_key]
        rules = _load_governing_ts_path_rules(self, dir_key)
        self._ts_rules_by_dir[dir_key] = rules
        return rules

    def resolve_js_ts_alias(
        self, importer_path: str, spec: str
    ) -> tuple[str, str | None]:
        """Match `spec` against governing tsconfig `paths`.

        Returns `("resolved", rel_path)`, `("missing", None)` when every mapped
        target stays inside the repository and none exists, or `("unmatched", None)`.
        """
        if self.repo_root is None or spec.startswith("."):
            return "unmatched", None
        rules = self._ts_rules_for(importer_path)
        matched = _best_ts_path_match(rules, spec)
        if matched is None:
            return "unmatched", None
        rule, star_text = matched
        repo_resolved = self.repo_root.resolve()
        saw_external = False
        for base_dir, target_pat in rule.targets:
            mapped = (
                target_pat.replace("*", star_text, 1) if rule.wildcard else target_pat
            )
            candidate_base = base_dir / mapped
            if not _is_in_repo_first_party(candidate_base, repo_resolved):
                saw_external = True
                continue
            for candidate in _js_relative_candidates(candidate_base):
                if (rel := self._rel_if_exists(candidate)) is not None:
                    return "resolved", rel
        if saw_external or _js_spec_allows_package_fallback(
            self, importer_path, spec, rule
        ):
            return "unmatched", None
        return "missing", None

    def resolve_js_import_path(self, importer_path: str, spec: str) -> str | None:
        if spec.startswith("."):
            return self.resolve_js_relative_path(importer_path, spec)
        status, rel_path = self.resolve_js_ts_alias(importer_path, spec)
        return rel_path if status == "resolved" else None

    def py_ast(self, path: str) -> ast.Module | None:
        if path in self._py_asts:
            return self._py_asts[path]
        if self.source_override is not None and path in self.overridden_paths:
            text = self.read_text(path)
        else:
            text = self.still.source(path) or self.read_text(path)
        if text is None:
            self._py_asts[path] = None
            return None
        try:
            tree = ast.parse(text)
        except SyntaxError:
            tree = None
        self._py_asts[path] = tree
        return tree

    def py_surface(self, module_qn: str, path: str) -> _PyModuleSurface:
        if path in self._py_surfaces:
            return self._py_surfaces[path]
        tree = self.py_ast(path)
        if tree is None:
            surface = _PyModuleSurface(frozenset(), False, True)
            self._py_surfaces[path] = surface
            return surface
        own, imported, stars = _py_module_names(tree)
        has_getattr = _PY_MODULE_GETATTR in own
        dunder_all, dunder_all_dynamic = _py_extract_dunder_all(tree)
        all_names = set(own) | set(imported)
        # Include any direct submodules of this package so suggestions help.
        all_names.update(self._py_package_submodules(module_qn, path))
        has_unfollowed_star = bool(star_targets := stars)
        _ = star_targets
        surface = _PyModuleSurface(
            frozenset(all_names),
            has_getattr,
            has_unfollowed_star,
            dunder_all=dunder_all,
            dunder_all_dynamic=dunder_all_dynamic,
        )
        self._py_surfaces[path] = surface
        return surface

    def _py_package_submodules(self, module_qn: str, path: str) -> set[str]:
        found: set[str] = set()
        prefix = f"{module_qn}{cs.SEPARATOR_DOT}"
        for mod_qn in self.module_paths:
            if mod_qn.startswith(prefix):
                tail = mod_qn[len(prefix) :]
                if cs.SEPARATOR_DOT not in tail:
                    found.add(tail)
        if self.repo_root is None or Path(path).name not in cs.PY_PACKAGE_INIT_FILES:
            return found
        pkg_dir = (self.repo_root / path).parent
        if not pkg_dir.is_dir():
            return found
        for child in pkg_dir.iterdir():
            if (
                child.suffix in (".py", ".pyi")
                and child.name not in cs.PY_PACKAGE_INIT_FILES
            ):
                found.add(child.stem)
            elif child.is_dir() and not child.name.startswith((".", "__")):
                found.add(child.name)
        return found

    def js_direct_exports(self, path: str) -> _JsDirectExports:
        if path in self._js_direct_exports:
            return self._js_direct_exports[path]
        language = get_language_for_extension(Path(path).suffix)
        text = self.read_text(path)
        if language is None or text is None:
            direct = _JsDirectExports(frozenset(), True, (), opaque=True)
            self._js_direct_exports[path] = direct
            return direct
        direct = _parse_js_direct_exports(self, path, text, language)
        self._js_direct_exports[path] = direct
        return direct

    @staticmethod
    def _js_reexport_step(
        direct: _JsDirectExports, name: str
    ) -> tuple[bool, tuple[str, str] | None, list[tuple[str, str]]]:
        for exported, orig, ext_origin in direct.external_reexports:
            if exported == name:
                return True, (ext_origin, orig), []
        for exported, target_path in direct.namespace_exports:
            if exported == name:
                return True, (target_path, cs.IMPORTED_NAME_WILDCARD), []
        for exported, orig, target_path in direct.named_reexports:
            if exported == name:
                return True, None, [(target_path, orig)]
        return False, None, []

    def _js_explicit_export_step(
        self, direct: _JsDirectExports, path: str, name: str
    ) -> tuple[bool, tuple[str, str] | None, list[tuple[str, str]]]:
        """Check explicit exports of `path` for `name`; returns `(matched, leaf, nexts)`."""
        if name in direct.names:
            if name == cs.JS_DEFAULT_EXPORT_NAME and direct.default_local_name:
                return True, (path, direct.default_local_name), []
            return True, (path, name), []
        local_imports = {loc: (tgt, orig) for loc, orig, tgt in direct.local_imports}
        local_exports = dict(direct.local_exports)
        if (local := local_exports.get(name)) is not None:
            if (imp := local_imports.get(local)) is not None:
                if imp[0].startswith(_EXT_ORIGIN_PREFIX):
                    return True, imp, []
                return True, None, [imp]
            return True, (path, local), []
        return self._js_reexport_step(direct, name)

    def _js_step_export(
        self, path: str, name: str
    ) -> tuple[tuple[str, str] | None, list[tuple[str, str]], bool]:
        """Single ECMAScript ResolveExport step for `(path, name)`."""
        direct = self.js_direct_exports(path)
        matched, leaf, next_nodes = self._js_explicit_export_step(direct, path, name)
        if matched:
            return leaf, next_nodes, False
        if direct.opaque:
            return None, [], True
        if name == cs.JS_DEFAULT_EXPORT_NAME:
            return None, [], False
        star_nodes = [(tgt, name) for _mod, tgt in direct.star_targets]
        return None, star_nodes, direct.dynamic

    @staticmethod
    def _classify_js_export_origins(
        origins: set[tuple[str, str]], saw_dynamic: bool
    ) -> _JsExportStatus:
        if len(origins) > 1:
            return _JsExportStatus.AMBIGUOUS
        if len(origins) == 1:
            return _JsExportStatus.FOUND
        return _JsExportStatus.DYNAMIC if saw_dynamic else _JsExportStatus.NOT_FOUND

    def _resolve_js_export(self, path: str, name: str) -> _JsExportStatus:
        """Order-independent, O(V+E) ECMAScript ResolveExport for `(path, name)`."""
        key = (path, name)
        if key in self._js_export_cache:
            return self._js_export_cache[key]
        visited: set[tuple[str, str]] = {key}
        queue: deque[tuple[str, str]] = deque([key])
        origins: set[tuple[str, str]] = set()
        saw_dynamic = False
        while queue:
            cur_path, cur_name = queue.popleft()
            leaf, next_nodes, is_dyn = self._js_step_export(cur_path, cur_name)
            saw_dynamic = saw_dynamic or is_dyn
            if leaf is not None:
                origins.add(leaf)
                if len(origins) > 1:
                    self._js_export_cache[key] = _JsExportStatus.AMBIGUOUS
                    return _JsExportStatus.AMBIGUOUS
                continue
            unseen = [nxt for nxt in next_nodes if nxt not in visited]
            visited.update(unseen)
            queue.extend(unseen)
        status = self._classify_js_export_origins(origins, saw_dynamic)
        self._js_export_cache[key] = status
        return status

    def _collect_js_star_component(self, path: str) -> tuple[set[str], bool]:
        """Collect all candidate export names reachable via `export *` in O(V+E)."""
        visited: set[str] = {path}
        queue: deque[str] = deque([path])
        candidates: set[str] = set()
        dynamic = False
        while queue:
            cur = queue.popleft()
            direct = self.js_direct_exports(cur)
            dynamic = dynamic or direct.dynamic
            explicit = _js_direct_explicit_names(direct)
            if cur == path:
                candidates.update(explicit)
            else:
                candidates.update(n for n in explicit if n != cs.JS_DEFAULT_EXPORT_NAME)
            for _mod, tgt in direct.star_targets:
                if tgt not in visited:
                    visited.add(tgt)
                    queue.append(tgt)
        return candidates, dynamic

    def js_surface(self, module_qn: str, path: str) -> _JsModuleSurface:
        """Complete export surface preserving binding identity across `export *`."""
        _ = module_qn
        if path in self._js_surfaces:
            return self._js_surfaces[path]
        candidates, dynamic = self._collect_js_star_component(path)
        if dynamic:
            surface = _JsModuleSurface(frozenset(candidates), True)
            self._js_surfaces[path] = surface
            return surface
        resolved = frozenset(
            name
            for name in candidates
            if self._resolve_js_export(path, name)
            in (_JsExportStatus.FOUND, _JsExportStatus.DYNAMIC)
        )
        surface = _JsModuleSurface(resolved, False)
        self._js_surfaces[path] = surface
        return surface


def _js_direct_explicit_names(direct: _JsDirectExports) -> set[str]:
    names = set(direct.names)
    names.update(exported for exported, _local in direct.local_exports)
    names.update(exported for exported, _tgt in direct.namespace_exports)
    names.update(exported for exported, _orig, _tgt in direct.named_reexports)
    names.update(exported for exported, _orig, _ext in direct.external_reexports)
    return names


_PKG_DEP_FIELDS: tuple[str, ...] = (
    "dependencies",
    "devDependencies",
    "peerDependencies",
    "optionalDependencies",
)


def _js_package_name(spec: str) -> str:
    parts = spec.split("/")
    if spec.startswith("@") and len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return parts[0]


def _pkg_json_declares_dep(ctx: _AnalyzerContext, pkg_rel: str, pkg_name: str) -> bool:
    data = _read_jsonc_object(ctx, pkg_rel)
    if data is None:
        return False
    for field in _PKG_DEP_FIELDS:
        deps = data.get(field)
        if isinstance(deps, dict) and pkg_name in deps:
            return True
    return False


def _dir_has_js_package(
    ctx: _AnalyzerContext, repo_root: Path, cur: tuple[str, ...], pkg_name: str
) -> bool:
    base_dir = repo_root.joinpath(*cur) if cur else repo_root
    if (base_dir / "node_modules" / pkg_name).exists():
        return True
    pkg_rel = "/".join((*cur, "package.json")) if cur else "package.json"
    return ctx.file_exists(pkg_rel) and _pkg_json_declares_dep(ctx, pkg_rel, pkg_name)


def _js_spec_allows_package_fallback(
    ctx: _AnalyzerContext, importer_path: str, spec: str, rule: _TsPathRule
) -> bool:
    """True when TS can fall back to an external/installed package for `spec`."""
    if (rule.wildcard and not rule.prefix and not rule.suffix) or ":" in spec:
        return True
    if ctx.repo_root is None:
        return False
    pkg_name = _js_package_name(spec)
    dir_parts = Path(importer_path).parent.parts
    cur = () if dir_parts == (".",) else dir_parts
    while True:
        if _dir_has_js_package(ctx, ctx.repo_root, cur, pkg_name):
            return True
        if not cur:
            return False
        cur = cur[:-1]


def _is_in_repo_first_party(candidate: Path, repo_resolved: Path) -> bool:
    try:
        rel = candidate.resolve().relative_to(repo_resolved)
    except ValueError:
        return False
    return "node_modules" not in rel.parts


def _match_ts_wildcard_rule(
    rule: _TsPathRule, spec: str
) -> tuple[tuple[int, int], str] | None:
    if (
        not spec.startswith(rule.prefix)
        or not spec.endswith(rule.suffix)
        or len(spec) < len(rule.prefix) + len(rule.suffix)
    ):
        return None
    end = len(spec) - len(rule.suffix) if rule.suffix else len(spec)
    return (len(rule.prefix), len(rule.suffix)), spec[len(rule.prefix) : end]


def _best_ts_path_match(
    rules: tuple[_TsPathRule, ...], spec: str
) -> tuple[_TsPathRule, str] | None:
    best: tuple[_TsPathRule, str] | None = None
    best_score = (-1, -1)
    for rule in rules:
        if not rule.wildcard:
            if spec == rule.prefix:
                return rule, ""
            continue
        matched = _match_ts_wildcard_rule(rule, spec)
        if matched is not None and matched[0] > best_score:
            best_score, best = matched[0], (rule, matched[1])
    return best


def _read_jsonc_object(
    ctx: _AnalyzerContext, rel_path: str
) -> dict[str, JsonValue] | None:
    text = ctx.read_text(rel_path)
    if text is None:
        return None
    try:
        raw = loads_json(strip_jsonc(text))
    except ValueError:
        return None
    return raw if isinstance(raw, dict) else None


def _ts_extends_entries(extends_val: JsonValue) -> list[str]:
    if isinstance(extends_val, str):
        return [extends_val]
    if isinstance(extends_val, list):
        return [e for e in extends_val if isinstance(e, str)]
    return []


def _resolve_ts_extends_paths(
    ctx: _AnalyzerContext, cfg_rel: str, extends_val: JsonValue
) -> list[str]:
    if ctx.repo_root is None:
        return []
    entries = _ts_extends_entries(extends_val)
    repo_resolved = ctx.repo_root.resolve()
    cfg_dir = (ctx.repo_root / cfg_rel).parent
    out: list[str] = []
    for entry in reversed(entries):
        if not entry.startswith("."):
            continue
        cand = cfg_dir / entry
        if cand.suffix != ".json":
            cand = Path(f"{cand}.json")
        try:
            rel = cand.resolve().relative_to(repo_resolved).as_posix()
        except ValueError:
            continue
        if ctx.file_exists(rel):
            out.append(rel)
    return out


def _inherit_ts_config_rules(
    ctx: _AnalyzerContext,
    cfg_rel: str,
    extends_val: JsonValue,
    next_seen: frozenset[str],
) -> tuple[list[_TsPathRule] | None, Path | None]:
    inherited_rules: list[_TsPathRule] | None = None
    inherited_base: Path | None = None
    for parent_rel in _resolve_ts_extends_paths(ctx, cfg_rel, extends_val):
        p_rules, p_base = _extract_ts_rules_from_config(ctx, parent_rel, next_seen)
        if inherited_rules is None and p_rules is not None:
            inherited_rules = p_rules
        if inherited_base is None and p_base is not None:
            inherited_base = p_base
    return inherited_rules, inherited_base


def _extract_ts_rules_from_config(
    ctx: _AnalyzerContext,
    cfg_rel: str,
    seen: frozenset[str],
) -> tuple[list[_TsPathRule] | None, Path | None]:
    if ctx.repo_root is None or cfg_rel in seen:
        return None, None
    data = _read_jsonc_object(ctx, cfg_rel)
    if data is None:
        return None, None
    options = data.get(cs.TS_COMPILER_OPTIONS_KEY)
    opts = options if isinstance(options, dict) else {}
    cfg_dir = (ctx.repo_root / cfg_rel).parent
    own_base_raw = opts.get(cs.TS_BASE_URL_KEY)
    own_base = (cfg_dir / own_base_raw) if isinstance(own_base_raw, str) else None
    inherited_rules, inherited_base = _inherit_ts_config_rules(
        ctx, cfg_rel, data.get("extends"), seen | {cfg_rel}
    )
    effective_base = own_base or inherited_base
    paths_raw = opts.get(cs.TS_PATHS_KEY)
    if isinstance(paths_raw, dict):
        paths_base = effective_base if effective_base is not None else cfg_dir
        return _parse_ts_path_rules(paths_raw, paths_base), effective_base
    return inherited_rules, effective_base


def _parse_ts_path_rules(paths_raw: JsonValue, base_dir: Path) -> list[_TsPathRule]:
    if not isinstance(paths_raw, dict):
        return []
    rules: list[_TsPathRule] = []
    for pattern, targets_raw in paths_raw.items():
        if not isinstance(pattern, str) or not isinstance(targets_raw, list):
            continue
        targets = tuple(
            (base_dir, posixpath.normpath(t) if t else ".")
            for t in targets_raw
            if isinstance(t, str) and t
        )
        if not targets:
            continue
        if "*" in pattern:
            prefix, _, suffix = pattern.partition("*")
            rules.append(_TsPathRule(prefix, suffix, True, targets))
        else:
            rules.append(_TsPathRule(pattern, "", False, targets))
    return rules


def _load_governing_ts_path_rules(
    ctx: _AnalyzerContext, dir_parts: tuple[str, ...]
) -> tuple[_TsPathRule, ...]:
    if ctx.repo_root is None:
        return ()
    cur = dir_parts
    while True:
        prefix = "/".join(cur)
        found_cfgs = [
            f"{prefix}/{name}" if prefix else name
            for name in cs.TSCONFIG_FILENAMES
            if ctx.file_exists(f"{prefix}/{name}" if prefix else name)
        ]
        if found_cfgs:
            rules: list[_TsPathRule] = []
            for cfg_rel in found_cfgs:
                cfg_rules, _ = _extract_ts_rules_from_config(ctx, cfg_rel, frozenset())
                rules.extend(cfg_rules or [])
            return tuple(rules)
        if not cur:
            return ()
        cur = cur[:-1]


def _collect_module_paths(snapshot: Snapshot) -> dict[str, str]:
    module_paths = dict(snapshot.module_paths)
    for mod_qn, mod_path in snapshot.modules:
        if mod_qn and mod_path:
            module_paths.setdefault(mod_qn, mod_path)
    for binding in snapshot.bindings:
        if binding.module and binding.module_path:
            module_paths.setdefault(binding.module, binding.module_path)
        if binding.importer and binding.importer_path:
            module_paths.setdefault(binding.importer, binding.importer_path)
    return module_paths


def _detect_project_prefix(module_paths: Mapping[str, str]) -> str:
    for mod_qn in module_paths:
        if cs.SEPARATOR_DOT in mod_qn:
            return mod_qn.split(cs.SEPARATOR_DOT, 1)[0]
    return ""


def _collect_py_top_segments(
    module_paths: Mapping[str, str], project_prefix: str
) -> frozenset[str]:
    if not project_prefix:
        return frozenset()
    prefix = f"{project_prefix}{cs.SEPARATOR_DOT}"
    tops: set[str] = set()
    for mod_qn, mod_path in module_paths.items():
        if mod_qn.startswith(prefix) and Path(mod_path).suffix in (".py", ".pyi"):
            rest = mod_qn[len(prefix) :]
            tops.add(rest.split(cs.SEPARATOR_DOT, 1)[0])
    return frozenset(tops)


def _suggest(name: str, candidates: Iterable[str]) -> str | None:
    pool = sorted({c for c in candidates if c and c != name and not c.startswith("__")})
    if not pool:
        return None
    matches = get_close_matches(name, pool, n=1, cutoff=0.6)
    return matches[0] if matches else None


# --- Python AST scope & name helpers ------------------------------------------


def _py_is_type_checking(test: ast.expr) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


def _py_type_checking_runtime_branch(stmt: ast.If) -> list[ast.stmt] | None:
    """Return the runtime-executed branch of a `TYPE_CHECKING` guard, or None."""
    if _py_is_type_checking(stmt.test):
        return stmt.orelse
    if isinstance(stmt.test, ast.UnaryOp) and isinstance(stmt.test.op, ast.Not):
        if _py_is_type_checking(stmt.test.operand):
            return stmt.body
    return None


def _py_target_names(node: ast.AST) -> Iterator[str]:
    if isinstance(node, ast.Name):
        yield node.id
    elif isinstance(node, (ast.Tuple, ast.List, ast.Starred)):
        for child in ast.iter_child_nodes(node):
            yield from _py_target_names(child)


def _py_pattern_names(pattern: ast.pattern) -> Iterator[str]:
    if isinstance(pattern, ast.MatchAs):
        if pattern.name:
            yield pattern.name
        if pattern.pattern is not None:
            yield from _py_pattern_names(pattern.pattern)
        return
    if isinstance(pattern, ast.MatchStar):
        if pattern.name:
            yield pattern.name
        return
    if isinstance(pattern, ast.MatchMapping) and pattern.rest:
        yield pattern.rest
    for sub in _py_sub_patterns(pattern):
        yield from _py_pattern_names(sub)


def _py_sub_patterns(pattern: ast.pattern) -> Iterable[ast.pattern]:
    if isinstance(pattern, ast.MatchMapping):
        return pattern.patterns
    if isinstance(pattern, (ast.MatchSequence, ast.MatchOr)):
        return pattern.patterns
    if isinstance(pattern, ast.MatchClass):
        return (*pattern.patterns, *pattern.kwd_patterns)
    return ()


def _py_def_header_walrus(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, own: set[str]
) -> None:
    """Collect `:=` bindings evaluated in the enclosing scope of a def/class."""
    if isinstance(node, ast.ClassDef):
        evaluated: list[ast.expr] = [
            *node.decorator_list,
            *node.bases,
            *(kw.value for kw in node.keywords),
        ]
    else:
        evaluated = [
            *node.decorator_list,
            *node.args.defaults,
            *(d for d in node.args.kw_defaults if d is not None),
        ]
    for expr in evaluated:
        _py_collect_walrus(expr, own)


def _py_record_import_bindings(
    node: ast.Import | ast.ImportFrom,
    imported: set[str],
    stars: list[tuple[str | None, int]],
) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            imported.add(alias.asname or alias.name.split(".", 1)[0])
        return
    for alias in node.names:
        if alias.name == cs.IMPORTED_NAME_WILDCARD:
            stars.append((node.module, node.level))
        else:
            imported.add(alias.asname or alias.name)


def _py_collect_bindings(
    stmts: Sequence[ast.stmt], *, include_nested_globals: bool = False
) -> tuple[set[str], set[str], list[tuple[str | None, int]]]:
    """Collect (own_bound, imported_bound, star_imports) in one Python scope."""
    own: set[str] = set()
    imported: set[str] = set()
    stars: list[tuple[str | None, int]] = []
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            own.add(node.name)
            _py_def_header_walrus(node, own)
            if include_nested_globals:
                _py_collect_global_decls(node.body, own)
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _py_record_import_bindings(node, imported, stars)
            continue
        _py_record_stmt_bindings(node, own, stack)
    return own, imported, stars


def _py_collect_global_decls(stmts: Sequence[ast.stmt], own: set[str]) -> None:
    for node in ast.walk(ast.Module(body=list(stmts), type_ignores=[])):
        if isinstance(node, ast.Global):
            own.update(node.names)


def _py_record_stmt_bindings(
    node: ast.AST, own: set[str], stack: list[ast.AST]
) -> None:
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.TypeAlias)):
        _py_record_assign_bindings(node, own)
        return
    if isinstance(node, (ast.For, ast.AsyncFor, ast.With, ast.AsyncWith)):
        _py_record_compound_targets(node, own, stack)
        return
    if isinstance(node, ast.ExceptHandler):
        if node.name:
            own.add(node.name)
        stack.extend(node.body)
        return
    if isinstance(node, ast.Match):
        for case in node.cases:
            own.update(_py_pattern_names(case.pattern))
            stack.extend(case.body)
        return
    _py_record_control_bindings(node, own, stack)


def _py_record_assign_bindings(
    node: ast.Assign | ast.AnnAssign | ast.AugAssign | ast.TypeAlias, own: set[str]
) -> None:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            own.update(_py_target_names(target))
        _py_collect_walrus(node.value, own)
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        own.update(_py_target_names(node.target))
        if node.value is not None:
            _py_collect_walrus(node.value, own)
    else:
        own.add(node.name.id)


def _py_record_compound_targets(
    node: ast.For | ast.AsyncFor | ast.With | ast.AsyncWith,
    own: set[str],
    stack: list[ast.AST],
) -> None:
    if isinstance(node, (ast.For, ast.AsyncFor)):
        own.update(_py_target_names(node.target))
        _py_collect_walrus(node.iter, own)
        stack.extend(node.body)
        stack.extend(node.orelse)
        return
    for item in node.items:
        _py_collect_walrus(item.context_expr, own)
        if item.optional_vars is not None:
            own.update(_py_target_names(item.optional_vars))
    stack.extend(node.body)


def _py_record_control_bindings(
    node: ast.AST, own: set[str], stack: list[ast.AST]
) -> None:
    if isinstance(node, ast.If):
        if (runtime_branch := _py_type_checking_runtime_branch(node)) is not None:
            stack.extend(runtime_branch)
            return
        _py_collect_walrus(node.test, own)
        stack.extend(node.body)
        stack.extend(node.orelse)
    elif isinstance(node, ast.While):
        _py_collect_walrus(node.test, own)
        stack.extend(node.body)
        stack.extend(node.orelse)
    elif isinstance(node, (ast.Try, ast.TryStar)):
        stack.extend(node.body)
        stack.extend(node.handlers)
        stack.extend(node.orelse)
        stack.extend(node.finalbody)
    elif isinstance(node, (ast.Expr, ast.Return, ast.Assert, ast.Delete, ast.Raise)):
        _py_collect_walrus(node, own)


def _py_collect_walrus(expr: ast.AST, own: set[str]) -> None:
    stack: list[ast.AST] = [expr]
    while stack:
        node = stack.pop()
        if isinstance(
            node, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            continue
        if isinstance(node, ast.NamedExpr):
            own.add(node.target.id)
        stack.extend(ast.iter_child_nodes(node))


def _py_module_names(
    tree: ast.Module,
) -> tuple[frozenset[str], frozenset[str], list[tuple[str | None, int]]]:
    own, imported, stars = _py_collect_bindings(tree.body, include_nested_globals=True)
    return frozenset(own), frozenset(imported), stars


def _py_literal_str_sequence(expr: ast.expr) -> list[str] | None:
    if not isinstance(expr, (ast.List, ast.Tuple)):
        return None
    items: list[str] = []
    for elt in expr.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            items.append(elt.value)
        else:
            return None
    return items


def _py_dunder_all_assigned_value(stmt: ast.stmt) -> ast.expr | None:
    if isinstance(stmt, ast.Assign) and any(
        _PY_DUNDER_ALL in _py_target_names(t) for t in stmt.targets
    ):
        return stmt.value
    if isinstance(stmt, ast.AnnAssign) and _PY_DUNDER_ALL in _py_target_names(
        stmt.target
    ):
        return stmt.value
    return None


def _py_apply_dunder_all_aug_assign(
    stmt: ast.AugAssign, exports: list[str] | None
) -> tuple[list[str] | None, bool]:
    if _PY_DUNDER_ALL not in _py_target_names(stmt.target):
        return exports, False
    seq = _py_literal_str_sequence(stmt.value)
    if exports is not None and seq is not None and isinstance(stmt.op, ast.Add):
        return [*exports, *seq], False
    return None, True


def _py_apply_dunder_all_stmt(
    stmt: ast.stmt, exports: list[str] | None
) -> tuple[list[str] | None, bool]:
    """Update static `__all__` state for one statement; returns `(exports, dynamic)`."""
    if (assigned := _py_dunder_all_assigned_value(stmt)) is not None:
        seq = _py_literal_str_sequence(assigned)
        return (seq, False) if seq is not None else (None, True)
    if isinstance(stmt, ast.AugAssign):
        return _py_apply_dunder_all_aug_assign(stmt, exports)
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        return _py_apply_dunder_all_call(stmt.value, exports)
    return exports, False


def _py_apply_dunder_all_call(
    call: ast.Call, exports: list[str] | None
) -> tuple[list[str] | None, bool]:
    if not (
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == _PY_DUNDER_ALL
    ):
        return exports, False
    if (
        call.func.attr == "append"
        and len(call.args) == 1
        and isinstance(call.args[0], ast.Constant)
        and isinstance(call.args[0].value, str)
        and exports is not None
    ):
        return [*exports, call.args[0].value], False
    if (
        call.func.attr == "extend"
        and len(call.args) == 1
        and (seq := _py_literal_str_sequence(call.args[0])) is not None
        and exports is not None
    ):
        return [*exports, *seq], False
    return None, True


def _py_stmt_references_dunder_all(stmt: ast.stmt) -> bool:
    for node in ast.walk(stmt):
        if isinstance(node, ast.Name) and node.id == _PY_DUNDER_ALL:
            return True
    return False


def _py_extract_dunder_all_if(
    stmt: ast.If, exports: list[str] | None
) -> tuple[list[str] | None, bool]:
    if (runtime_branch := _py_type_checking_runtime_branch(stmt)) is not None:
        return _py_extract_dunder_all_stmts(runtime_branch, exports)
    if _py_stmt_references_dunder_all(stmt):
        return None, True
    return exports, False


def _py_extract_dunder_all_stmts(
    stmts: Sequence[ast.stmt], exports: list[str] | None
) -> tuple[list[str] | None, bool]:
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            exports, dynamic = _py_extract_dunder_all_if(stmt, exports)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            dynamic = _py_stmt_references_dunder_all(stmt)
        else:
            exports, dynamic = _py_apply_dunder_all_stmt(stmt, exports)
        if dynamic:
            return None, True
    return exports, False


def _py_extract_dunder_all(tree: ast.Module) -> tuple[frozenset[str] | None, bool]:
    """Parse a static module-level `__all__`, or flag dynamic mutation."""
    exports, dynamic = _py_extract_dunder_all_stmts(tree.body, None)
    if dynamic:
        return None, True
    return (frozenset(exports), False) if exports is not None else (None, False)


def _py_param_names(args: ast.arguments) -> set[str]:
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _py_scope_has_dynamic(stmts: Sequence[ast.stmt]) -> bool:
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.If):
            if (runtime_branch := _py_type_checking_runtime_branch(node)) is not None:
                stack.extend(runtime_branch)
                continue
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _PY_DYNAMIC_CALLS
        ):
            return True
        stack.extend(ast.iter_child_nodes(node))
    return False


class _PySelfImportContext(NamedTuple):
    """Current module/scope bindings used when `pkg/__init__.py` self-imports."""

    aliases: Mapping[str, tuple[str, str]]
    non_module: frozenset[str]
    in_function: bool
    dynamic: bool


class _PyModuleExecState:
    """Mutable abstract state while simulating Python module top-level statements."""

    __slots__ = ("aliases", "loaded_subs", "non_module", "dynamic")

    def __init__(
        self,
        aliases: dict[str, tuple[str, str]],
        loaded_subs: set[tuple[str, str]],
        non_module: set[str],
        dynamic: bool = False,
    ) -> None:
        self.aliases = aliases
        self.loaded_subs = loaded_subs
        self.non_module = non_module
        self.dynamic = dynamic

    def copy(self) -> _PyModuleExecState:
        return _PyModuleExecState(
            dict(self.aliases),
            set(self.loaded_subs),
            set(self.non_module),
            self.dynamic,
        )


def _py_collect_written_step(
    node: ast.AST, written: set[str], stack: list[ast.AST]
) -> None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return
    if isinstance(node, ast.Delete):
        for target in node.targets:
            written.update(_py_target_names(target))
    elif isinstance(node, ast.Match):
        for case in node.cases:
            if case.guard is not None:
                _py_collect_walrus(case.guard, written)
            stack.extend(case.body)
    elif isinstance(node, ast.If):
        if (rt := _py_type_checking_runtime_branch(node)) is not None:
            stack.extend(rt)
        else:
            stack.extend(node.body)
            stack.extend(node.orelse)
    else:
        stack.extend(ast.iter_child_nodes(node))


def _py_stmts_written_names(stmts: Sequence[ast.stmt]) -> set[str]:
    """Every name bound, imported, or deleted in `stmts` within the same scope."""
    own, imported, _ = _py_collect_bindings(stmts)
    written = own | imported
    stack: list[ast.AST] = list(stmts)
    while stack:
        _py_collect_written_step(stack.pop(), written, stack)
    return written


def _py_try_inner_written_names(stmt: ast.Try | ast.TryStar) -> set[str]:
    stmts: list[ast.stmt] = [*stmt.body, *stmt.orelse]
    written: set[str] = set()
    for handler in stmt.handlers:
        if handler.name:
            written.add(handler.name)
        stmts.extend(handler.body)
    written.update(_py_stmts_written_names(stmts))
    return written


class _PyClosureWriteTracker:
    """Counts local writes in a function body to spot rebound closure cells."""

    __slots__ = ("counts", "loop_written", "nonlocals")

    def __init__(self, params: set[str]) -> None:
        self.counts: Counter[str] = Counter(params)
        self.loop_written: set[str] = set()
        self.nonlocals: set[str] = set()

    def bump(self, names: Iterable[str], *, in_loop: bool) -> None:
        for name in names:
            self.counts[name] += 1
            if in_loop:
                self.loop_written.add(name)

    def record_block(self, stmts: Sequence[ast.stmt], *, in_loop: bool) -> None:
        for stmt in stmts:
            self._record_stmt(stmt, in_loop=in_loop)

    def _record_stmt(self, stmt: ast.stmt, *, in_loop: bool) -> None:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            self._record_def(stmt, in_loop=in_loop)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            self.bump(_py_import_local_targets(stmt), in_loop=in_loop)
        elif isinstance(stmt, ast.If):
            self._record_if(stmt, in_loop=in_loop)
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            self._record_loop(stmt, in_loop=in_loop)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            self._record_with(stmt, in_loop=in_loop)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            self._record_try(stmt, in_loop=in_loop)
        elif isinstance(stmt, ast.Match):
            self._record_match(stmt, in_loop=in_loop)
        else:
            self.bump(_py_simple_stmt_writes(stmt), in_loop=in_loop)

    def _record_def(
        self,
        stmt: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
        *,
        in_loop: bool,
    ) -> None:
        hdr: set[str] = {stmt.name}
        _py_def_header_walrus(stmt, hdr)
        self.bump(hdr, in_loop=in_loop)
        for node in ast.walk(stmt):
            if isinstance(node, ast.Nonlocal):
                self.nonlocals.update(node.names)

    def _record_if(self, stmt: ast.If, *, in_loop: bool) -> None:
        if (rt := _py_type_checking_runtime_branch(stmt)) is not None:
            self.record_block(rt, in_loop=in_loop)
            return
        wal: set[str] = set()
        _py_collect_walrus(stmt.test, wal)
        self.bump(wal, in_loop=in_loop)
        self.record_block(stmt.body, in_loop=in_loop)
        self.record_block(stmt.orelse, in_loop=in_loop)

    def _record_loop(
        self, stmt: ast.For | ast.AsyncFor | ast.While, *, in_loop: bool
    ) -> None:
        names: set[str] = set()
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            names.update(_py_target_names(stmt.target))
            _py_collect_walrus(stmt.iter, names)
        else:
            _py_collect_walrus(stmt.test, names)
        self.bump(names, in_loop=True)
        self.record_block(stmt.body, in_loop=True)
        self.record_block(stmt.orelse, in_loop=in_loop)

    def _record_with(self, stmt: ast.With | ast.AsyncWith, *, in_loop: bool) -> None:
        names: set[str] = set()
        for item in stmt.items:
            _py_collect_walrus(item.context_expr, names)
            if item.optional_vars is not None:
                names.update(_py_target_names(item.optional_vars))
        self.bump(names, in_loop=in_loop)
        self.record_block(stmt.body, in_loop=in_loop)

    def _record_try(self, stmt: ast.Try | ast.TryStar, *, in_loop: bool) -> None:
        for block in (stmt.body, stmt.orelse, stmt.finalbody):
            self.record_block(block, in_loop=in_loop)
        for handler in stmt.handlers:
            if handler.name:
                self.bump((handler.name,), in_loop=in_loop)
            self.record_block(handler.body, in_loop=in_loop)

    def _record_match(self, stmt: ast.Match, *, in_loop: bool) -> None:
        subj_wal: set[str] = set()
        _py_collect_walrus(stmt.subject, subj_wal)
        self.bump(subj_wal, in_loop=in_loop)
        for case in stmt.cases:
            cnames = set(_py_pattern_names(case.pattern))
            if case.guard is not None:
                _py_collect_walrus(case.guard, cnames)
            self.bump(cnames, in_loop=in_loop)
            self.record_block(case.body, in_loop=in_loop)


def _py_simple_stmt_writes(stmt: ast.stmt) -> set[str]:
    if isinstance(stmt, ast.Delete):
        names: set[str] = set()
        for target in stmt.targets:
            names.update(_py_target_names(target))
        _py_collect_walrus(stmt, names)
        return names
    return _py_stmt_bound_names(stmt)


def _py_mutable_closure_names(
    stmts: Sequence[ast.stmt], params: set[str]
) -> frozenset[str]:
    """Names in a function that may be rebound before a nested closure runs."""
    tracker = _PyClosureWriteTracker(params)
    tracker.record_block(stmts, in_loop=False)
    return frozenset(
        {n for n, c in tracker.counts.items() if c > 1}
        | tracker.loop_written
        | tracker.nonlocals
    )


def _py_pattern_is_irrefutable(pattern: ast.pattern) -> bool:
    if isinstance(pattern, ast.MatchAs):
        return pattern.pattern is None or _py_pattern_is_irrefutable(pattern.pattern)
    if isinstance(pattern, ast.MatchOr):
        return any(_py_pattern_is_irrefutable(sub) for sub in pattern.patterns)
    return False


def _py_package_shadows_submodule(
    base_qn: str,
    base_path: str,
    name: str,
    sub_qn: str,
    ctx: _AnalyzerContext,
) -> bool:
    """True when `pkg/__init__.py` binds `name` to something other than `sub_qn`."""
    tree = ctx.py_ast(base_path)
    if tree is None:
        return True
    if base_path not in ctx._py_pkg_state:
        if base_path in ctx._py_pkg_visiting:
            return True
        ctx._py_pkg_visiting.add(base_path)
        try:
            ctx._py_pkg_state[base_path] = _py_final_module_state(
                tree, base_qn, base_path, ctx
            )
        finally:
            ctx._py_pkg_visiting.discard(base_path)
    pkg_aliases, pkg_non_mod, pkg_dynamic = ctx._py_pkg_state[base_path]
    if pkg_dynamic or _PY_MODULE_GETATTR in pkg_non_mod or name in pkg_non_mod:
        return True
    if (target := pkg_aliases.get(name)) is not None:
        return target[0] != sub_qn
    return False


def _py_resolve_self_import_alias(
    alias_name: str, self_ctx: _PySelfImportContext
) -> tuple[bool, tuple[str, str] | None]:
    if self_ctx.dynamic or alias_name in self_ctx.non_module:
        return True, None
    if (existing := self_ctx.aliases.get(alias_name)) is not None:
        return True, existing
    return False, None


def _py_resolve_import_from_alias(
    alias: ast.alias,
    base_qn: str,
    base_path: str | None,
    path: str,
    ctx: _AnalyzerContext,
    self_ctx: _PySelfImportContext | None,
) -> tuple[tuple[str, str] | None, tuple[str, str] | None]:
    """Resolve one `from base import alias` item to `(mod_target, loaded_sub)`."""
    sub_qn = f"{base_qn}{cs.SEPARATOR_DOT}{alias.name}"
    if (
        base_path
        and base_path == path
        and self_ctx is not None
        and not self_ctx.in_function
    ):
        handled, resolved = _py_resolve_self_import_alias(alias.name, self_ctx)
        if handled:
            return resolved, None
    elif base_path and _py_package_shadows_submodule(
        base_qn, base_path, alias.name, sub_qn, ctx
    ):
        return None, None
    sub_path = (
        ctx.py_submodule_path(base_qn, base_path, alias.name)
        if base_path
        else ctx.resolve_py_module_path(sub_qn)
    )
    if sub_path and Path(sub_path).suffix in (".py", ".pyi"):
        return (sub_qn, sub_path), (base_qn, alias.name)
    return None, None


def _py_plain_import_aliases(
    stmt: ast.Import, project_prefix: str, ctx: _AnalyzerContext
) -> tuple[dict[str, tuple[str, str]], set[tuple[str, str]]]:
    aliases: dict[str, tuple[str, str]] = {}
    loaded_subs: set[tuple[str, str]] = set()
    for alias in stmt.names:
        parts = alias.name.split(cs.SEPARATOR_DOT)
        local = alias.asname or parts[0]
        target_name = alias.name if alias.asname else local
        candidate = ctx.resolve_py_absolute_qn(target_name, project_prefix)
        if (mod_path := ctx.resolve_py_module_path(candidate)) is not None:
            aliases[local] = (candidate, mod_path)
        for idx in range(1, len(parts)):
            parent = ctx.resolve_py_absolute_qn(
                cs.SEPARATOR_DOT.join(parts[:idx]), project_prefix
            )
            loaded_subs.add((parent, parts[idx]))
    return aliases, loaded_subs


def _py_stmt_module_aliases(
    stmt: ast.Import | ast.ImportFrom,
    importer_qn: str,
    path: str,
    ctx: _AnalyzerContext,
    self_ctx: _PySelfImportContext | None = None,
) -> tuple[dict[str, tuple[str, str]], set[tuple[str, str]]]:
    """Module aliases and loaded `(pkg_qn, sub_name)` pairs bound by one import."""
    project_prefix = (
        importer_qn.split(cs.SEPARATOR_DOT, 1)[0] if importer_qn else ctx.project_prefix
    )
    if not project_prefix:
        return {}, set()
    if isinstance(stmt, ast.Import):
        return _py_plain_import_aliases(stmt, project_prefix, ctx)
    is_package = Path(path).name in cs.PY_PACKAGE_INIT_FILES
    base_qn = (
        _resolve_py_import_from(
            importer_qn, stmt, project_prefix, is_package=is_package, ctx=ctx
        )
        if importer_qn
        else None
    )
    if base_qn is None:
        return {}, set()
    aliases: dict[str, tuple[str, str]] = {}
    loaded_subs: set[tuple[str, str]] = set()
    base_path = ctx.resolve_py_module_path(base_qn)
    for alias in stmt.names:
        if alias.name == cs.IMPORTED_NAME_WILDCARD:
            continue
        local = alias.asname or alias.name
        target, loaded = _py_resolve_import_from_alias(
            alias, base_qn, base_path, path, ctx, self_ctx
        )
        if target is not None:
            aliases[local] = target
        if loaded is not None:
            loaded_subs.add(loaded)
    return aliases, loaded_subs


def _branch_always_exits(stmts: Sequence[ast.stmt]) -> bool:
    return bool(stmts) and isinstance(
        stmts[-1], (ast.Return, ast.Raise, ast.Break, ast.Continue)
    )


def _join_alias_maps(
    maps: Sequence[dict[str, tuple[str, str]]],
) -> dict[str, tuple[str, str]]:
    """Keep only aliases that every reachable outgoing path maps identically."""
    if not maps:
        return {}
    first = maps[0]
    return {
        name: target
        for name, target in first.items()
        if all(other.get(name) == target for other in maps[1:])
    }


def _py_apply_import_to_state(
    stmt: ast.Import | ast.ImportFrom,
    new_aliases: Mapping[str, tuple[str, str]],
    new_subs: set[tuple[str, str]],
    aliases: dict[str, tuple[str, str]],
    loaded_subs: set[tuple[str, str]],
    non_module: set[str],
) -> bool:
    """Apply an import statement's bindings; returns True if it is a star import."""
    for bound in _py_import_local_targets(stmt):
        if bound in new_aliases:
            aliases[bound] = new_aliases[bound]
            non_module.discard(bound)
        else:
            aliases.pop(bound, None)
            non_module.add(bound)
    loaded_subs.update(new_subs)
    return isinstance(stmt, ast.ImportFrom) and any(
        a.name == cs.IMPORTED_NAME_WILDCARD for a in stmt.names
    )


def _py_apply_delete_to_state(
    stmt: ast.Delete,
    aliases: dict[str, tuple[str, str]],
    non_module: set[str],
) -> None:
    for target in stmt.targets:
        for name in _py_target_names(target):
            aliases.pop(name, None)
            non_module.discard(name)
    wal: set[str] = set()
    _py_collect_walrus(stmt, wal)
    for name in wal:
        aliases.pop(name, None)
        non_module.add(name)


def _py_exec_single_stmt(
    stmt: ast.stmt,
    importer_qn: str,
    path: str,
    ctx: _AnalyzerContext,
    exec_state: _PyModuleExecState,
) -> None:
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        self_ctx = _PySelfImportContext(
            exec_state.aliases,
            frozenset(exec_state.non_module),
            False,
            exec_state.dynamic,
        )
        new_aliases, new_subs = _py_stmt_module_aliases(
            stmt, importer_qn, path, ctx, self_ctx
        )
        if _py_apply_import_to_state(
            stmt,
            new_aliases,
            new_subs,
            exec_state.aliases,
            exec_state.loaded_subs,
            exec_state.non_module,
        ):
            exec_state.dynamic = True
        return
    if isinstance(stmt, ast.If):
        if (runtime_branch := _py_type_checking_runtime_branch(stmt)) is not None:
            _py_exec_module_aliases(runtime_branch, importer_qn, path, ctx, exec_state)
        else:
            _py_exec_branch_aliases(
                (stmt.body, stmt.orelse), importer_qn, path, ctx, exec_state
            )
        return
    if isinstance(stmt, (ast.Try, ast.TryStar)):
        _py_exec_try_aliases(stmt, importer_qn, path, ctx, exec_state)
        return
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        header_bound: set[str] = {stmt.name}
        _py_def_header_walrus(stmt, header_bound)
        for name in header_bound:
            exec_state.aliases.pop(name, None)
            exec_state.non_module.add(name)
        return
    if isinstance(stmt, ast.Delete):
        _py_apply_delete_to_state(stmt, exec_state.aliases, exec_state.non_module)
        return
    for name in _py_stmt_bound_names(stmt):
        exec_state.aliases.pop(name, None)
        exec_state.non_module.add(name)


def _py_exec_module_aliases(
    stmts: Sequence[ast.stmt],
    importer_qn: str,
    path: str,
    ctx: _AnalyzerContext,
    exec_state: _PyModuleExecState,
) -> None:
    for stmt in stmts:
        _py_exec_single_stmt(stmt, importer_qn, path, ctx, exec_state)


def _branch_always_exits_without_exhaustion(stmts: Sequence[ast.stmt]) -> bool:
    """Whether `stmts` cannot fall through to loop `else` (`return`/`raise`/`break`)."""
    return bool(stmts) and isinstance(stmts[-1], (ast.Return, ast.Raise, ast.Break))


def _block_has_loop_break(stmts: Sequence[ast.stmt]) -> bool:
    """Whether `stmts` contains a `break` targeting the enclosing loop."""
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Break):
            return True
        if isinstance(
            node,
            (
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def _is_provably_nonempty_iter(expr: ast.expr) -> bool:
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        return any(not isinstance(elt, ast.Starred) for elt in expr.elts)
    if isinstance(expr, ast.Dict):
        return any(key is not None for key in expr.keys)
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (str, bytes)):
        return bool(expr.value)
    return False


def _disagreeing_alias_names(
    maps: Sequence[dict[str, tuple[str, str]]],
    joined: Mapping[str, tuple[str, str]],
) -> set[str]:
    """Names bound to an alias on at least one branch that did not survive join."""
    return {name for m in maps for name in m} - set(joined)


def _py_exec_branch_aliases(
    branches: Sequence[Sequence[ast.stmt]],
    importer_qn: str,
    path: str,
    ctx: _AnalyzerContext,
    exec_state: _PyModuleExecState,
) -> None:
    outgoing: list[dict[str, tuple[str, str]]] = []
    out_non_mod: set[str] = set()
    for branch in branches:
        branch_state = exec_state.copy()
        _py_exec_module_aliases(branch, importer_qn, path, ctx, branch_state)
        exec_state.loaded_subs.update(branch_state.loaded_subs)
        exec_state.dynamic = exec_state.dynamic or branch_state.dynamic
        if not _branch_always_exits(branch):
            outgoing.append(branch_state.aliases)
            out_non_mod.update(branch_state.non_module)
    joined = _join_alias_maps(outgoing)
    out_non_mod.update(_disagreeing_alias_names(outgoing, joined))
    exec_state.aliases.clear()
    exec_state.aliases.update(joined)
    exec_state.non_module.clear()
    exec_state.non_module.update(out_non_mod)


def _py_exec_try_handlers(
    stmt: ast.Try | ast.TryStar,
    importer_qn: str,
    path: str,
    ctx: _AnalyzerContext,
    exec_state: _PyModuleExecState,
    pre_aliases: dict[str, tuple[str, str]],
    pre_non_mod: set[str],
) -> tuple[list[dict[str, tuple[str, str]]], set[str]]:
    try_written = _py_stmts_written_names(stmt.body)
    handler_base = {k: v for k, v in pre_aliases.items() if k not in try_written}
    handler_non_mod = pre_non_mod | try_written
    is_star = isinstance(stmt, ast.TryStar)
    outgoing: list[dict[str, tuple[str, str]]] = []
    out_non_mod: set[str] = set()
    for handler in stmt.handlers:
        h_aliases = {k: v for k, v in handler_base.items() if k != handler.name}
        h_non_mod = handler_non_mod | ({handler.name} if handler.name else set())
        h_state = _PyModuleExecState(
            h_aliases, set(exec_state.loaded_subs), h_non_mod, exec_state.dynamic
        )
        _py_exec_module_aliases(handler.body, importer_qn, path, ctx, h_state)
        exec_state.loaded_subs.update(h_state.loaded_subs)
        exec_state.dynamic = exec_state.dynamic or h_state.dynamic
        if not _branch_always_exits(handler.body):
            outgoing.append(h_state.aliases)
            out_non_mod.update(h_state.non_module)
        if is_star:
            h_written = _py_stmts_written_names(handler.body) | (
                {handler.name} if handler.name else set()
            )
            handler_base = {k: v for k, v in handler_base.items() if k not in h_written}
            handler_non_mod |= h_written
    return outgoing, out_non_mod


def _py_exec_try_aliases(
    stmt: ast.Try | ast.TryStar,
    importer_qn: str,
    path: str,
    ctx: _AnalyzerContext,
    exec_state: _PyModuleExecState,
) -> None:
    pre_aliases = dict(exec_state.aliases)
    pre_non_mod = set(exec_state.non_module)
    try_state = exec_state.copy()
    _py_exec_module_aliases(stmt.body, importer_qn, path, ctx, try_state)
    exec_state.loaded_subs.update(try_state.loaded_subs)
    exec_state.dynamic = exec_state.dynamic or try_state.dynamic
    else_state = try_state.copy()
    _py_exec_module_aliases(stmt.orelse, importer_qn, path, ctx, else_state)
    exec_state.loaded_subs.update(else_state.loaded_subs)
    exec_state.dynamic = exec_state.dynamic or else_state.dynamic
    outgoing, out_non_mod = _py_exec_try_handlers(
        stmt, importer_qn, path, ctx, exec_state, pre_aliases, pre_non_mod
    )
    if not _branch_always_exits(stmt.body) and not _branch_always_exits(stmt.orelse):
        outgoing.insert(0, else_state.aliases)
        out_non_mod.update(else_state.non_module)
    joined = _join_alias_maps(outgoing)
    out_non_mod.update(_disagreeing_alias_names(outgoing, joined))
    exec_state.aliases.clear()
    exec_state.aliases.update(joined)
    exec_state.non_module.clear()
    exec_state.non_module.update(out_non_mod)
    if stmt.finalbody:
        _py_exec_try_finally(
            stmt, pre_aliases, pre_non_mod, importer_qn, path, ctx, exec_state
        )


def _py_exec_try_finally(
    stmt: ast.Try | ast.TryStar,
    pre_aliases: dict[str, tuple[str, str]],
    pre_non_mod: set[str],
    importer_qn: str,
    path: str,
    ctx: _AnalyzerContext,
    exec_state: _PyModuleExecState,
) -> None:
    all_written = _py_try_inner_written_names(stmt)
    abrupt = {k: v for k, v in pre_aliases.items() if k not in all_written}
    fin_in = _join_alias_maps(
        (exec_state.aliases, abrupt) if exec_state.aliases else (abrupt,)
    )
    fin_state = _PyModuleExecState(
        dict(fin_in),
        set(exec_state.loaded_subs),
        set(exec_state.non_module) | pre_non_mod | all_written,
        exec_state.dynamic,
    )
    _py_exec_module_aliases(stmt.finalbody, importer_qn, path, ctx, fin_state)
    exec_state.loaded_subs.update(fin_state.loaded_subs)
    exec_state.dynamic = exec_state.dynamic or fin_state.dynamic
    fin_written = _py_stmts_written_names(stmt.finalbody)
    for name in fin_written:
        if name in fin_state.aliases:
            exec_state.aliases[name] = fin_state.aliases[name]
            exec_state.non_module.discard(name)
        else:
            exec_state.aliases.pop(name, None)
            if name in fin_state.non_module:
                exec_state.non_module.add(name)


def _py_nested_global_names(stmts: Sequence[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for node in ast.walk(stmt):
                if isinstance(node, ast.Global):
                    names.update(node.names)
    return names


def _py_final_module_state(
    tree: ast.Module, importer_qn: str, path: str, ctx: _AnalyzerContext
) -> tuple[dict[str, tuple[str, str]], frozenset[str], bool]:
    """Final `(aliases, non_module, dynamic)` after module top-level runs."""
    exec_state = _PyModuleExecState({}, set(), set(), _py_scope_has_dynamic(tree.body))
    _py_exec_module_aliases(tree.body, importer_qn, path, ctx, exec_state)
    for name in _py_nested_global_names(tree.body):
        exec_state.aliases.pop(name, None)
        exec_state.non_module.add(name)
    return exec_state.aliases, frozenset(exec_state.non_module), exec_state.dynamic


def _py_final_module_aliases(
    tree: ast.Module, importer_qn: str, path: str, ctx: _AnalyzerContext
) -> tuple[dict[str, tuple[str, str]], set[tuple[str, str]]]:
    """Module aliases valid inside functions/classes after module top-level runs."""
    exec_state = _PyModuleExecState({}, set(), set(), _py_scope_has_dynamic(tree.body))
    _py_exec_module_aliases(tree.body, importer_qn, path, ctx, exec_state)
    for name in _py_nested_global_names(tree.body):
        exec_state.aliases.pop(name, None)
    return exec_state.aliases, exec_state.loaded_subs


def _resolve_py_import_from(
    importer_qn: str,
    stmt: ast.ImportFrom,
    project_prefix: str,
    *,
    is_package: bool = False,
    ctx: _AnalyzerContext | None = None,
) -> str | None:
    if stmt.level == 0:
        if not stmt.module:
            return None
        if ctx is not None:
            return ctx.resolve_py_absolute_qn(stmt.module, project_prefix)
        return f"{project_prefix}{cs.SEPARATOR_DOT}{stmt.module}"
    parts = importer_qn.split(cs.SEPARATOR_DOT)
    # Package `__init__.py` already sits at its package segment, so `level=1`
    # drops 0 segments instead of 1.
    drop = stmt.level - 1 if is_package else stmt.level
    if drop >= len(parts):
        return None
    base_parts = parts if drop == 0 else parts[:-drop]
    base = cs.SEPARATOR_DOT.join(base_parts)
    return f"{base}{cs.SEPARATOR_DOT}{stmt.module}" if stmt.module else base


def _py_stmt_bound_names(stmt: ast.stmt) -> set[str]:
    """Non-import names bound by a single statement (for alias invalidation)."""
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        return set()
    own, imported, _ = _py_collect_bindings([stmt])
    return own | imported


class _PyWalkState(NamedTuple):
    """Per-scope walking state for `_PyFileWalker`."""

    enclosing: frozenset[str]
    aliases: dict[str, tuple[str, str]]
    loaded_subs: set[tuple[str, str]]
    dynamic: bool
    scope: str
    in_function: bool = False
    non_module: set[str] | None = None
    mutable_enclosing: frozenset[str] = frozenset()


class _PyFileWalker:
    """Walks one Python AST checking module-attribute, bare-name, and import sites."""

    __slots__ = (
        "path",
        "importer_qn",
        "ctx",
        "fn_module_aliases",
        "fn_loaded_subs",
        "findings",
    )

    def __init__(
        self,
        path: str,
        importer_qn: str,
        ctx: _AnalyzerContext,
        fn_module_aliases: dict[str, tuple[str, str]],
        fn_loaded_subs: set[tuple[str, str]],
    ) -> None:
        self.path = path
        self.importer_qn = importer_qn
        self.ctx = ctx
        self.fn_module_aliases = fn_module_aliases
        self.fn_loaded_subs = fn_loaded_subs
        self.findings: list[_ScopedRef] = []

    @staticmethod
    def _non_mod(state: _PyWalkState) -> set[str]:
        return state.non_module if state.non_module is not None else set()

    def walk_block(self, stmts: Sequence[ast.stmt], state: _PyWalkState) -> None:
        for stmt in stmts:
            self._walk_stmt(stmt, state)

    def _walk_stmt(self, stmt: ast.stmt, state: _PyWalkState) -> None:
        non_mod = self._non_mod(state)
        if isinstance(stmt, ast.If):
            if (runtime_branch := _py_type_checking_runtime_branch(stmt)) is not None:
                self.walk_block(runtime_branch, state)
                return
            self._walk_expr(stmt.test, state)
            self._walk_branches((stmt.body, stmt.orelse), state)
            return
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            self._check_py_source_import(stmt, state.scope)
            self_ctx = _PySelfImportContext(
                state.aliases,
                frozenset(non_mod),
                state.in_function,
                state.dynamic,
            )
            new_aliases, new_subs = _py_stmt_module_aliases(
                stmt, self.importer_qn, self.path, self.ctx, self_ctx
            )
            _py_apply_import_to_state(
                stmt,
                new_aliases,
                new_subs,
                state.aliases,
                state.loaded_subs,
                non_mod,
            )
            return
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._walk_func(stmt, state)
            header_bound: set[str] = {stmt.name}
            _py_def_header_walrus(stmt, header_bound)
            for name in header_bound:
                state.aliases.pop(name, None)
                non_mod.add(name)
            return
        if isinstance(stmt, ast.ClassDef):
            self._walk_class(stmt, state)
            header_bound = {stmt.name}
            _py_def_header_walrus(stmt, header_bound)
            for name in header_bound:
                state.aliases.pop(name, None)
                non_mod.add(name)
            return
        if isinstance(stmt, (ast.Try, ast.TryStar)):
            self._walk_try(stmt, state)
            return
        self._walk_simple_or_loop_stmt(stmt, state)

    def _walk_branches(
        self, branches: Sequence[Sequence[ast.stmt]], state: _PyWalkState
    ) -> None:
        non_mod = self._non_mod(state)
        outgoing: list[dict[str, tuple[str, str]]] = []
        out_non_mod: set[str] = set()
        for branch in branches:
            branch_non_mod = set(non_mod)
            branch_state = state._replace(
                aliases=dict(state.aliases),
                loaded_subs=set(state.loaded_subs),
                non_module=branch_non_mod,
            )
            self.walk_block(branch, branch_state)
            state.loaded_subs.update(branch_state.loaded_subs)
            if not _branch_always_exits(branch):
                outgoing.append(branch_state.aliases)
                out_non_mod.update(branch_non_mod)
        joined = _join_alias_maps(outgoing)
        out_non_mod.update(_disagreeing_alias_names(outgoing, joined))
        state.aliases.clear()
        state.aliases.update(joined)
        non_mod.clear()
        non_mod.update(out_non_mod)

    def _walk_try(self, stmt: ast.Try | ast.TryStar, state: _PyWalkState) -> None:
        non_mod = self._non_mod(state)
        pre_aliases = dict(state.aliases)
        pre_non_mod = set(non_mod)
        try_non_mod = set(pre_non_mod)
        try_state = state._replace(
            aliases=dict(pre_aliases),
            loaded_subs=set(state.loaded_subs),
            non_module=try_non_mod,
        )
        self.walk_block(stmt.body, try_state)
        state.loaded_subs.update(try_state.loaded_subs)
        else_non_mod = set(try_non_mod)
        else_state = state._replace(
            aliases=dict(try_state.aliases),
            loaded_subs=set(try_state.loaded_subs),
            non_module=else_non_mod,
        )
        self.walk_block(stmt.orelse, else_state)
        state.loaded_subs.update(else_state.loaded_subs)
        outgoing: list[dict[str, tuple[str, str]]] = []
        out_non_mod: set[str] = set()
        if not _branch_always_exits(stmt.body) and not _branch_always_exits(
            stmt.orelse
        ):
            outgoing.append(else_state.aliases)
            out_non_mod.update(else_non_mod)
        try_written = _py_stmts_written_names(stmt.body)
        handler_base = {k: v for k, v in pre_aliases.items() if k not in try_written}
        handler_non_mod = pre_non_mod | try_written
        is_star = isinstance(stmt, ast.TryStar)
        for handler in stmt.handlers:
            if handler.type is not None:
                handler_type_state = state._replace(
                    aliases=handler_base,
                    non_module=set(handler_non_mod),
                )
                self._walk_expr(handler.type, handler_type_state)
            h_aliases = {k: v for k, v in handler_base.items() if k != handler.name}
            h_non_mod = set(handler_non_mod)
            if handler.name:
                h_non_mod.add(handler.name)
            h_state = state._replace(
                aliases=h_aliases,
                loaded_subs=set(state.loaded_subs),
                non_module=h_non_mod,
            )
            self.walk_block(handler.body, h_state)
            state.loaded_subs.update(h_state.loaded_subs)
            if not _branch_always_exits(handler.body):
                outgoing.append(h_state.aliases)
                out_non_mod.update(h_non_mod)
            if is_star:
                h_written = _py_stmts_written_names(handler.body)
                if handler.name:
                    h_written.add(handler.name)
                handler_base = {
                    k: v for k, v in handler_base.items() if k not in h_written
                }
                handler_non_mod |= h_written
        joined = _join_alias_maps(outgoing)
        out_non_mod.update(_disagreeing_alias_names(outgoing, joined))
        state.aliases.clear()
        state.aliases.update(joined)
        non_mod.clear()
        non_mod.update(out_non_mod)
        if stmt.finalbody:
            self._walk_finally(stmt, pre_aliases, pre_non_mod, state)

    def _walk_finally(
        self,
        stmt: ast.Try | ast.TryStar,
        pre_aliases: dict[str, tuple[str, str]],
        pre_non_mod: set[str],
        state: _PyWalkState,
    ) -> None:
        non_mod = self._non_mod(state)
        all_written = _py_try_inner_written_names(stmt)
        abrupt = {k: v for k, v in pre_aliases.items() if k not in all_written}
        fin_in = _join_alias_maps(
            (state.aliases, abrupt) if state.aliases else (abrupt,)
        )
        fin_non_mod = set(non_mod) | pre_non_mod | all_written
        fin_state = state._replace(
            aliases=dict(fin_in),
            loaded_subs=set(state.loaded_subs),
            non_module=fin_non_mod,
        )
        self.walk_block(stmt.finalbody, fin_state)
        state.loaded_subs.update(fin_state.loaded_subs)
        fin_written = _py_stmts_written_names(stmt.finalbody)
        for name in fin_written:
            if name in fin_state.aliases:
                state.aliases[name] = fin_state.aliases[name]
                non_mod.discard(name)
            else:
                state.aliases.pop(name, None)
                if name in fin_non_mod:
                    non_mod.add(name)

    def _walk_loop(
        self,
        body: Sequence[ast.stmt],
        orelse: Sequence[ast.stmt],
        state: _PyWalkState,
        *,
        can_skip_zero: bool,
    ) -> None:
        non_mod = self._non_mod(state)
        pre_aliases = dict(state.aliases)
        pre_non_mod = set(non_mod)
        body_non_mod = set(pre_non_mod)
        body_state = state._replace(
            aliases=dict(pre_aliases),
            loaded_subs=set(state.loaded_subs),
            non_module=body_non_mod,
        )
        self.walk_block(body, body_state)
        state.loaded_subs.update(body_state.loaded_subs)
        exhaust_aliases: list[dict[str, tuple[str, str]]] = []
        exhaust_non_mod: set[str] = set()
        if can_skip_zero:
            exhaust_aliases.append(pre_aliases)
            exhaust_non_mod.update(pre_non_mod)
        if not _branch_always_exits_without_exhaustion(body):
            exhaust_aliases.append(body_state.aliases)
            exhaust_non_mod.update(body_non_mod)
        else_in_aliases = _join_alias_maps(exhaust_aliases)
        exhaust_non_mod.update(
            _disagreeing_alias_names(exhaust_aliases, else_in_aliases)
        )
        outgoing: list[dict[str, tuple[str, str]]] = []
        out_non_mod: set[str] = set()
        if orelse and exhaust_aliases:
            else_non_mod = set(exhaust_non_mod)
            else_state = state._replace(
                aliases=dict(else_in_aliases),
                loaded_subs=set(state.loaded_subs),
                non_module=else_non_mod,
            )
            self.walk_block(orelse, else_state)
            state.loaded_subs.update(else_state.loaded_subs)
            if not _branch_always_exits(orelse):
                outgoing.append(else_state.aliases)
                out_non_mod.update(else_non_mod)
        elif exhaust_aliases:
            outgoing.append(else_in_aliases)
            out_non_mod.update(exhaust_non_mod)
        if _block_has_loop_break(body):
            written = _py_stmts_written_names(body)
            break_aliases = {k: v for k, v in pre_aliases.items() if k not in written}
            outgoing.append(break_aliases)
            out_non_mod.update(pre_non_mod | written)
        joined = _join_alias_maps(outgoing)
        out_non_mod.update(_disagreeing_alias_names(outgoing, joined))
        state.aliases.clear()
        state.aliases.update(joined)
        non_mod.clear()
        non_mod.update(out_non_mod)

    def _walk_for(self, stmt: ast.For | ast.AsyncFor, state: _PyWalkState) -> None:
        non_mod = self._non_mod(state)
        self._walk_expr(stmt.iter, state)
        for name in _py_target_names(stmt.target):
            state.aliases.pop(name, None)
            non_mod.add(name)
        self._walk_loop(
            stmt.body,
            stmt.orelse,
            state,
            can_skip_zero=not _is_provably_nonempty_iter(stmt.iter),
        )

    def _walk_while(self, stmt: ast.While, state: _PyWalkState) -> None:
        self._walk_expr(stmt.test, state)
        self._walk_loop(stmt.body, stmt.orelse, state, can_skip_zero=True)

    def _walk_with(self, stmt: ast.With | ast.AsyncWith, state: _PyWalkState) -> None:
        non_mod = self._non_mod(state)
        for item in stmt.items:
            self._walk_expr(item.context_expr, state)
            if item.optional_vars is not None:
                for name in _py_target_names(item.optional_vars):
                    state.aliases.pop(name, None)
                    non_mod.add(name)
        self.walk_block(stmt.body, state)

    def _walk_simple_or_loop_stmt(self, stmt: ast.stmt, state: _PyWalkState) -> None:
        non_mod = self._non_mod(state)
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            self._walk_for(stmt, state)
            return
        if isinstance(stmt, ast.While):
            self._walk_while(stmt, state)
            return
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            self._walk_with(stmt, state)
            return
        if isinstance(stmt, ast.Match):
            self._walk_match(stmt, state)
            return
        if isinstance(stmt, ast.Delete):
            for child in ast.iter_child_nodes(stmt):
                self._walk_expr(child, state)
            _py_apply_delete_to_state(stmt, state.aliases, non_mod)
            return
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.stmt):
                self._walk_stmt(child, state)
            else:
                self._walk_expr(child, state)
        for name in _py_stmt_bound_names(stmt):
            state.aliases.pop(name, None)
            non_mod.add(name)

    def _walk_match(self, stmt: ast.Match, state: _PyWalkState) -> None:
        non_mod = self._non_mod(state)
        self._walk_expr(stmt.subject, state)
        outgoing: list[dict[str, tuple[str, str]]] = []
        out_non_mod: set[str] = set()
        fall_aliases = dict(state.aliases)
        fall_non_mod = set(non_mod)
        has_irrefutable = False
        for case in stmt.cases:
            pat_names = set(_py_pattern_names(case.pattern))
            case_aliases = {k: v for k, v in fall_aliases.items() if k not in pat_names}
            case_non_mod = fall_non_mod | pat_names
            case_state = state._replace(
                aliases=case_aliases,
                loaded_subs=set(state.loaded_subs),
                non_module=case_non_mod,
            )
            if case.guard is not None:
                self._walk_expr(case.guard, case_state)
                guard_wal: set[str] = set()
                _py_collect_walrus(case.guard, guard_wal)
                # Pattern captures and guard walrus persist when a guard fails.
                fall_aliases = {
                    k: v
                    for k, v in fall_aliases.items()
                    if k not in pat_names and k not in guard_wal
                }
                fall_non_mod = fall_non_mod | pat_names | guard_wal
            elif _py_pattern_is_irrefutable(case.pattern):
                has_irrefutable = True
            self.walk_block(case.body, case_state)
            state.loaded_subs.update(case_state.loaded_subs)
            if not _branch_always_exits(case.body):
                outgoing.append(case_state.aliases)
                out_non_mod.update(case_non_mod)
        if not has_irrefutable:
            outgoing.append(fall_aliases)
            out_non_mod.update(fall_non_mod)
        joined = _join_alias_maps(outgoing)
        state.aliases.clear()
        state.aliases.update(joined)
        non_mod.clear()
        non_mod.update(out_non_mod)

    def _walk_func(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        state: _PyWalkState,
        *,
        header_state: _PyWalkState | None = None,
    ) -> None:
        hdr = header_state if header_state is not None else state
        for dec in node.decorator_list:
            self._walk_expr(dec, hdr)
        for default in (*node.args.defaults, *(d for d in node.args.kw_defaults if d)):
            self._walk_expr(default, hdr)
        own, imported, stars = _py_collect_bindings(node.body)
        params = _py_param_names(node.args)
        fn_locals = params | own | imported
        fn_dynamic = state.dynamic or bool(stars) or _py_scope_has_dynamic(node.body)
        if not state.in_function:
            base_aliases = self.fn_module_aliases
            base_subs = self.fn_loaded_subs
        else:
            # Drop captured aliases that an enclosing function can rebind before call.
            base_aliases = {
                k: v
                for k, v in state.aliases.items()
                if k not in state.mutable_enclosing
            }
            base_subs = state.loaded_subs
        fn_aliases = {k: v for k, v in base_aliases.items() if k not in fn_locals}
        fn_mutable = state.mutable_enclosing | _py_mutable_closure_names(
            node.body, params
        )
        child_scope = f"{state.scope}.{node.name}" if state.scope else node.name
        body_state = _PyWalkState(
            enclosing=state.enclosing | fn_locals,
            aliases=fn_aliases,
            loaded_subs=set(base_subs),
            dynamic=fn_dynamic,
            scope=child_scope,
            in_function=True,
            non_module=set(params),
            mutable_enclosing=fn_mutable,
        )
        self.walk_block(node.body, body_state)

    def _walk_class(self, node: ast.ClassDef, state: _PyWalkState) -> None:
        for dec in node.decorator_list:
            self._walk_expr(dec, state)
        for base in node.bases:
            self._walk_expr(base, state)
        for kw in node.keywords:
            self._walk_expr(kw.value, state)
        own, imported, stars = _py_collect_bindings(node.body)
        class_locals = frozenset(own | imported)
        cls_dynamic = state.dynamic or bool(stars) or _py_scope_has_dynamic(node.body)
        child_scope = f"{state.scope}.{node.name}" if state.scope else node.name
        cls_non_mod = set(self._non_mod(state))
        cls_state = _PyWalkState(
            enclosing=state.enclosing | class_locals,
            aliases=dict(state.aliases),
            loaded_subs=set(state.loaded_subs),
            dynamic=cls_dynamic,
            scope=child_scope,
            in_function=state.in_function,
            non_module=cls_non_mod,
            mutable_enclosing=state.mutable_enclosing,
        )
        method_lexical = _PyWalkState(
            enclosing=state.enclosing,
            aliases=state.aliases,
            loaded_subs=state.loaded_subs,
            dynamic=cls_dynamic,
            scope=child_scope,
            in_function=state.in_function,
            non_module=set(self._non_mod(state)),
            mutable_enclosing=state.mutable_enclosing,
        )
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._walk_func(stmt, method_lexical, header_state=cls_state)
                cls_state.aliases.pop(stmt.name, None)
                cls_non_mod.add(stmt.name)
            else:
                self._walk_stmt(stmt, cls_state)

    def _walk_expr(self, node: ast.AST, state: _PyWalkState) -> None:
        if isinstance(node, ast.Lambda):
            params = _py_param_names(node.args)
            for default in (
                *node.args.defaults,
                *(d for d in node.args.kw_defaults if d),
            ):
                self._walk_expr(default, state)
            excluded = params | (
                state.mutable_enclosing if state.in_function else frozenset()
            )
            lam_state = state._replace(
                enclosing=state.enclosing | params,
                aliases={k: v for k, v in state.aliases.items() if k not in excluded},
            )
            self._walk_expr(node.body, lam_state)
            return
        if isinstance(
            node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
            self._walk_comp(node, state)
            return
        if isinstance(node, ast.Call):
            self._check_call(node, state)
        for child in ast.iter_child_nodes(node):
            self._walk_expr(child, state)

    def _walk_comp(
        self,
        node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
        state: _PyWalkState,
    ) -> None:
        comp_locals: set[str] = set()
        for gen in node.generators:
            step_state = state._replace(
                enclosing=state.enclosing | comp_locals,
                aliases={
                    k: v for k, v in state.aliases.items() if k not in comp_locals
                },
            )
            self._walk_expr(gen.iter, step_state)
            comp_locals.update(_py_target_names(gen.target))
            cond_state = state._replace(
                enclosing=state.enclosing | comp_locals,
                aliases={
                    k: v for k, v in state.aliases.items() if k not in comp_locals
                },
            )
            for cond in gen.ifs:
                self._walk_expr(cond, cond_state)
        body_state = state._replace(
            enclosing=state.enclosing | comp_locals,
            aliases={k: v for k, v in state.aliases.items() if k not in comp_locals},
        )
        if isinstance(node, ast.DictComp):
            self._walk_expr(node.key, body_state)
            self._walk_expr(node.value, body_state)
        else:
            self._walk_expr(node.elt, body_state)

    def _check_call(self, call: ast.Call, state: _PyWalkState) -> None:
        if isinstance(call.func, ast.Name):
            name = call.func.id
            if name not in state.enclosing and name not in _PY_BUILTINS:
                self.findings.append(
                    _ScopedRef(
                        state.scope,
                        UnresolvedReference(
                            path=self.path,
                            line=call.lineno,
                            col=call.col_offset,
                            kind=cs.UnresolvedRefKind.UNKNOWN_NAME,
                            name=name,
                            target=None,
                            finding=not state.dynamic,
                            suggestion=_suggest(name, state.enclosing),
                        ),
                    )
                )
            return
        if isinstance(call.func, ast.Attribute) and isinstance(
            call.func.value, ast.Name
        ):
            self._check_attr_call(call, call.func.value.id, call.func.attr, state)

    def _check_attr_call(
        self, call: ast.Call, alias: str, attr: str, state: _PyWalkState
    ) -> None:
        if alias not in state.aliases or attr in _PY_MODULE_DUNDERS:
            return
        target_mod, target_path = state.aliases[alias]
        surface = self.ctx.py_surface(target_mod, target_path)
        if surface.has_getattr:
            return
        if self.ctx.still.binds(target_mod, target_path, attr, for_callers=False):
            return
        if (target_mod, attr) in state.loaded_subs:
            return
        unloaded_sub = (
            self.ctx.py_submodule_path(target_mod, target_path, attr) is not None
        )
        self.findings.append(
            _ScopedRef(
                state.scope,
                UnresolvedReference(
                    path=self.path,
                    line=call.lineno,
                    col=call.col_offset,
                    kind=cs.UnresolvedRefKind.MISSING_ATTRIBUTE,
                    name=f"{alias}.{attr}",
                    target=target_mod,
                    finding=(not surface.has_unfollowed_star) and (not unloaded_sub),
                    suggestion=_suggest(attr, surface.names),
                ),
            )
        )

    def _check_py_source_import(
        self, stmt: ast.Import | ast.ImportFrom, scope: str
    ) -> None:
        """Report missing first-party Python modules/names even without graph edges."""
        project_prefix = (
            self.importer_qn.split(cs.SEPARATOR_DOT, 1)[0]
            if self.importer_qn
            else self.ctx.project_prefix
        )
        if not project_prefix:
            return
        if isinstance(stmt, ast.Import):
            self._check_py_plain_import(stmt, project_prefix, scope)
            return
        self._check_py_import_from(stmt, project_prefix, scope)

    def _check_py_plain_import(
        self, stmt: ast.Import, project_prefix: str, scope: str
    ) -> None:
        for alias in stmt.names:
            if cs.SEPARATOR_DOT not in alias.name:
                continue
            top = alias.name.split(cs.SEPARATOR_DOT, 1)[0]
            if top not in self.ctx.first_party_py_tops:
                continue
            target_qn = self.ctx.resolve_py_absolute_qn(alias.name, project_prefix)
            if self.ctx.resolve_py_module_path(target_qn) is not None:
                continue
            if self.ctx.py_namespace_dir_exists(target_qn):
                continue
            if _py_parent_has_dynamic_surface(self.ctx, target_qn):
                continue
            self.findings.append(
                _ScopedRef(
                    scope,
                    UnresolvedReference(
                        path=self.path,
                        line=stmt.lineno,
                        col=stmt.col_offset,
                        kind=cs.UnresolvedRefKind.IMPORT,
                        name=alias.name,
                        target=target_qn,
                        finding=True,
                        suggestion=None,
                    ),
                )
            )

    def _is_first_party_py_import_from(self, stmt: ast.ImportFrom) -> bool:
        if stmt.level > 0:
            return True
        if not stmt.module or stmt.module == "__future__":
            return False
        top = stmt.module.split(cs.SEPARATOR_DOT, 1)[0]
        return top in self.ctx.first_party_py_tops

    def _check_missing_py_base(
        self, stmt: ast.ImportFrom, base_qn: str, scope: str
    ) -> None:
        if self.ctx.py_namespace_dir_exists(base_qn):
            self._check_py_namespace_from_names(stmt, base_qn, scope)
            return
        if not _py_parent_has_dynamic_surface(self.ctx, base_qn):
            self._emit_missing_py_module_import(stmt, base_qn, scope)

    def _check_py_import_from(
        self, stmt: ast.ImportFrom, project_prefix: str, scope: str
    ) -> None:
        if not self._is_first_party_py_import_from(stmt):
            return
        is_package = Path(self.path).name in cs.PY_PACKAGE_INIT_FILES
        base_qn = (
            _resolve_py_import_from(
                self.importer_qn,
                stmt,
                project_prefix,
                is_package=is_package,
                ctx=self.ctx,
            )
            if self.importer_qn
            else None
        )
        if base_qn is None:
            if stmt.level > 0:
                self._emit_missing_py_module_import(stmt, stmt.module or ".", scope)
            return
        base_path = self.ctx.resolve_py_module_path(base_qn)
        if base_path is None:
            self._check_missing_py_base(stmt, base_qn, scope)
            return
        self._check_py_existing_from_names(stmt, base_qn, base_path, scope)

    def _emit_missing_py_module_import(
        self, stmt: ast.ImportFrom, target_qn: str, scope: str
    ) -> None:
        for alias in stmt.names:
            name = (
                (stmt.module or ".")
                if alias.name == cs.IMPORTED_NAME_WILDCARD
                else alias.name
            )
            self.findings.append(
                _ScopedRef(
                    scope,
                    UnresolvedReference(
                        path=self.path,
                        line=stmt.lineno,
                        col=stmt.col_offset,
                        kind=cs.UnresolvedRefKind.IMPORT,
                        name=name,
                        target=target_qn,
                        finding=True,
                        suggestion=None,
                    ),
                )
            )

    def _check_py_namespace_from_names(
        self, stmt: ast.ImportFrom, base_qn: str, scope: str
    ) -> None:
        for alias in stmt.names:
            if alias.name == cs.IMPORTED_NAME_WILDCARD:
                continue
            sub_qn = f"{base_qn}{cs.SEPARATOR_DOT}{alias.name}"
            if self.ctx.resolve_py_module_path(
                sub_qn
            ) is not None or self.ctx.py_namespace_dir_exists(sub_qn):
                continue
            self.findings.append(
                _ScopedRef(
                    scope,
                    UnresolvedReference(
                        path=self.path,
                        line=stmt.lineno,
                        col=stmt.col_offset,
                        kind=cs.UnresolvedRefKind.IMPORT,
                        name=alias.name,
                        target=base_qn,
                        finding=True,
                        suggestion=None,
                    ),
                )
            )

    def _check_py_existing_from_names(
        self, stmt: ast.ImportFrom, base_qn: str, base_path: str, scope: str
    ) -> None:
        surface = self.ctx.py_surface(base_qn, base_path)
        if surface.has_getattr or surface.has_unfollowed_star:
            return
        for alias in stmt.names:
            if alias.name == cs.IMPORTED_NAME_WILDCARD:
                continue
            if self.ctx.py_submodule_path(base_qn, base_path, alias.name) is not None:
                continue
            if self.ctx.still.binds(base_qn, base_path, alias.name, for_callers=False):
                continue
            self.findings.append(
                _ScopedRef(
                    scope,
                    UnresolvedReference(
                        path=self.path,
                        line=stmt.lineno,
                        col=stmt.col_offset,
                        kind=cs.UnresolvedRefKind.IMPORT,
                        name=alias.name,
                        target=base_qn,
                        finding=True,
                        suggestion=_suggest(alias.name, surface.names),
                    ),
                )
            )


def _py_import_local_targets(stmt: ast.Import | ast.ImportFrom) -> Iterator[str]:
    if isinstance(stmt, ast.Import):
        for alias in stmt.names:
            yield alias.asname or alias.name.split(".", 1)[0]
    else:
        for alias in stmt.names:
            if alias.name != cs.IMPORTED_NAME_WILDCARD:
                yield alias.asname or alias.name


def _py_parent_has_dynamic_surface(ctx: _AnalyzerContext, mod_qn: str) -> bool:
    parent_qn, sep, _ = mod_qn.rpartition(cs.SEPARATOR_DOT)
    if not sep or not parent_qn:
        return False
    parent_path = ctx.resolve_py_module_path(parent_qn)
    if parent_path is None:
        return False
    surface = ctx.py_surface(parent_qn, parent_path)
    return surface.has_getattr or surface.has_unfollowed_star


def _analyze_python_source(
    path: str, text: str, ctx: _AnalyzerContext
) -> list[_ScopedRef]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    own, imported, stars = _py_module_names(tree)
    importer_qn = ctx.path_to_module.get(path) or _infer_py_module_qn(path, ctx)
    fn_aliases, fn_subs = (
        _py_final_module_aliases(tree, importer_qn, path, ctx)
        if importer_qn
        else ({}, set())
    )
    star_names, dynamic_star = _resolve_py_stars(stars, importer_qn, path, ctx)
    visible = own | imported | star_names
    dynamic = dynamic_star or _py_scope_has_dynamic(tree.body)
    walker = _PyFileWalker(path, importer_qn, ctx, fn_aliases, fn_subs)
    walker.walk_block(
        tree.body,
        _PyWalkState(
            enclosing=visible,
            aliases={},
            loaded_subs=set(),
            dynamic=dynamic,
            scope="",
            in_function=False,
            non_module=set(),
        ),
    )
    return walker.findings


def _infer_py_module_qn(path: str, ctx: _AnalyzerContext) -> str:
    if not ctx.project_prefix:
        return ""
    p = Path(path)
    parts = list(p.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return ctx.project_prefix
    return cs.SEPARATOR_DOT.join((ctx.project_prefix, *parts))


def _resolve_single_py_star(
    mod: str | None,
    level: int,
    importer_qn: str,
    project_prefix: str,
    is_package: bool,
    ctx: _AnalyzerContext,
) -> tuple[set[str], bool]:
    stmt = ast.ImportFrom(module=mod, names=[], level=level)
    target_qn = (
        _resolve_py_import_from(
            importer_qn, stmt, project_prefix, is_package=is_package, ctx=ctx
        )
        if importer_qn
        else None
    )
    target_path = ctx.resolve_py_module_path(target_qn) if target_qn else None
    if target_qn is None or target_path is None:
        return set(), True
    surface = ctx.py_surface(target_qn, target_path)
    is_dynamic = (
        surface.has_getattr or surface.has_unfollowed_star or surface.dunder_all_dynamic
    )
    if surface.dunder_all is not None:
        return set(surface.dunder_all), is_dynamic
    if surface.dunder_all_dynamic:
        return set(), is_dynamic
    return {n for n in surface.names if not n.startswith("_")}, is_dynamic


def _resolve_py_stars(
    stars: list[tuple[str | None, int]],
    importer_qn: str,
    path: str,
    ctx: _AnalyzerContext,
) -> tuple[frozenset[str], bool]:
    if not stars:
        return frozenset(), False
    project_prefix = (
        importer_qn.split(cs.SEPARATOR_DOT, 1)[0] if importer_qn else ctx.project_prefix
    )
    is_package = Path(path).name in cs.PY_PACKAGE_INIT_FILES
    extra: set[str] = set()
    dynamic = False
    for mod, level in stars:
        star_names, star_dyn = _resolve_single_py_star(
            mod, level, importer_qn, project_prefix, is_package, ctx
        )
        extra.update(star_names)
        dynamic = dynamic or star_dyn
    return frozenset(extra), dynamic


# --- JS / TS export & scope helpers -------------------------------------------


def _node_text(node: Node | None) -> str:
    if node is None or node.text is None:
        return ""
    return node.text.decode(cs.ENCODING_UTF8, errors=cs.DECODE_ERRORS_REPLACE)


def _js_parse(text: str, language: cs.SupportedLanguage) -> Node | None:
    parser = load_parsers()[0].get(language)
    if parser is None:
        return None
    root = parser.parse(text.encode(cs.ENCODING_UTF8)).root_node
    return None if root.has_error else root


def _js_pattern_names(node: Node | None) -> Iterator[str]:
    if node is None:
        return
    if node.type in (
        cs.TS_IDENTIFIER,
        "shorthand_property_identifier_pattern",
        "shorthand_property_identifier",
    ):
        if name := _node_text(node):
            yield name
        return
    if node.type == "pair_pattern":
        yield from _js_pattern_names(node.child_by_field_name(cs.FIELD_VALUE))
        return
    if node.type in ("assignment_pattern", "required_parameter", "optional_parameter"):
        pattern = node.child_by_field_name("pattern") or node.child_by_field_name(
            cs.FIELD_LEFT
        )
        yield from _js_pattern_names(pattern)
        return
    if node.type in ("object_pattern", "array_pattern", "rest_pattern"):
        for child in node.named_children:
            yield from _js_pattern_names(child)


def _js_decl_names(node: Node) -> Iterator[str]:
    if node.type in (
        cs.TS_FUNCTION_DECLARATION,
        "generator_function_declaration",
        cs.TS_CLASS_DECLARATION,
        cs.TS_ABSTRACT_CLASS_DECLARATION,
        "interface_declaration",
        "type_alias_declaration",
        "enum_declaration",
        "internal_module",
        "module",
    ):
        if name := _node_text(node.child_by_field_name(cs.FIELD_NAME)):
            yield name
        return
    if node.type in ("lexical_declaration", "variable_declaration"):
        for child in node.named_children:
            if child.type == "variable_declarator":
                yield from _js_pattern_names(child.child_by_field_name(cs.FIELD_NAME))
        return
    if node.type == "ambient_declaration":
        for child in node.named_children:
            yield from _js_decl_names(child)


def _js_import_clause_names(clause: Node) -> Iterator[str]:
    for part in clause.named_children:
        if part.type == cs.TS_IDENTIFIER:
            if name := _node_text(part):
                yield name
        elif part.type == "namespace_import":
            yield from (
                name
                for sub in part.named_children
                if sub.type == cs.TS_IDENTIFIER and (name := _node_text(sub))
            )
        elif part.type == cs.TS_NAMED_IMPORTS:
            yield from _js_named_import_bounds(part)


def _js_named_import_bounds(named_imports: Node) -> Iterator[str]:
    for spec in named_imports.named_children:
        alias = _node_text(spec.child_by_field_name(cs.FIELD_ALIAS))
        orig = _node_text(spec.child_by_field_name(cs.FIELD_NAME))
        if bound := alias or orig:
            yield bound


def _js_import_local_names(statement: Node) -> Iterator[str]:
    for child in statement.named_children:
        if child.type == cs.TS_IMPORT_CLAUSE:
            yield from _js_import_clause_names(child)


_JS_RESOLVE_EXTS: tuple[str, ...] = (
    ".ts",
    ".tsx",
    ".d.ts",
    ".mts",
    ".d.mts",
    ".cts",
    ".d.cts",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".json",
)


_JS_EXPLICIT_FILE_EXTS: frozenset[str] = frozenset(_JS_RESOLVE_EXTS)


def _js_relative_candidates(base: Path) -> list[Path]:
    candidates: list[Path] = []
    explicit_file = base.suffix in _JS_EXPLICIT_FILE_EXTS
    if base.suffix:
        candidates.append(base)
        # TypeScript ESM lets `.ts` files import siblings as `./foo.js`.
        if base.suffix in (".js", ".mjs", ".cjs"):
            ts_ext = base.suffix.replace("j", "t")
            candidates.append(base.with_suffix(ts_ext))
            candidates.append(base.with_suffix(f".d{ts_ext}"))
            if base.suffix == ".js":
                candidates.append(base.with_suffix(".tsx"))
    if explicit_file:
        return candidates
    # Extensionless or non-JS dotted basenames like `./app.config`: try
    # appending extensions and directory index files.
    base_str = str(base)
    candidates.extend(Path(f"{base_str}{ext}") for ext in _JS_RESOLVE_EXTS)
    candidates.extend(base / f"index{ext}" for ext in _JS_RESOLVE_EXTS)
    return candidates


def _collect_js_clause_local_imports(
    clause: Node, target_path: str, found: list[tuple[str, str, str]]
) -> None:
    for part in clause.named_children:
        if part.type == cs.TS_IDENTIFIER and (local := _node_text(part)):
            found.append((local, cs.JS_DEFAULT_EXPORT_NAME, target_path))
        elif part.type == cs.TS_NAMED_IMPORTS:
            for spec_node in part.named_children:
                orig = _node_text(spec_node.child_by_field_name(cs.FIELD_NAME))
                alias = _node_text(spec_node.child_by_field_name(cs.FIELD_ALIAS))
                if orig:
                    found.append((alias or orig, orig, target_path))


def _collect_js_local_imports(
    ctx: _AnalyzerContext,
    path: str,
    stmt: Node,
    reexports: Mapping[tuple[int | None, int | None], tuple[str, str]],
) -> list[tuple[str, str, str]]:
    """Collect `(local_name, orig_name, target_path)` for `import` statements."""
    target = _resolve_js_star_target(ctx, path, stmt, reexports)
    if target is not None:
        target_path = target[1]
    else:
        spec = _node_text(stmt.child_by_field_name(cs.FIELD_SOURCE)).strip("\"'`")
        if not spec:
            return []
        target_path = f"{_EXT_ORIGIN_PREFIX}{spec}"
    found: list[tuple[str, str, str]] = []
    for child in stmt.named_children:
        if child.type == cs.TS_IMPORT_CLAUSE:
            _collect_js_clause_local_imports(child, target_path, found)
    return found


class _JsExportDraft(NamedTuple):
    names: set[str]
    named_reexports: list[tuple[str, str, str]]
    namespace_exports: list[tuple[str, str]]
    local_exports: list[tuple[str, str]]
    external_reexports: list[tuple[str, str, str]]


_JS_NAMED_DEFAULT_DECL_TYPES = frozenset(
    {
        cs.TS_FUNCTION_DECLARATION,
        "generator_function_declaration",
        cs.TS_CLASS_DECLARATION,
        cs.TS_ABSTRACT_CLASS_DECLARATION,
    }
)


def _js_default_decl_local_name(stmt: Node) -> str | None:
    decl = stmt.child_by_field_name(cs.FIELD_DECLARATION)
    if decl is None or decl.type not in _JS_NAMED_DEFAULT_DECL_TYPES:
        return None
    name = _node_text(decl.child_by_field_name(cs.FIELD_NAME))
    return name or None


def _record_js_export_decl(stmt: Node, draft: _JsExportDraft) -> str | None:
    if any(c.type == cs.JS_DEFAULT_EXPORT_NAME for c in stmt.children):
        draft.names.add(cs.JS_DEFAULT_EXPORT_NAME)
        return _js_default_decl_local_name(stmt)
    if decl := stmt.child_by_field_name(cs.FIELD_DECLARATION):
        draft.names.update(_js_decl_names(decl))
    return None


def _parse_js_direct_exports(
    ctx: _AnalyzerContext,
    path: str,
    text: str,
    language: cs.SupportedLanguage,
) -> _JsDirectExports:
    from .parsers.js_ts.commonjs_exports import is_commonjs_module

    root = _js_parse(text, language)
    if root is None or is_commonjs_module(root):
        return _JsDirectExports(frozenset(), True, (), opaque=True)
    draft = _JsExportDraft(set(), [], [], [], [])
    dynamic = False
    default_local_name: str | None = None
    star_targets: list[tuple[str, str]] = []
    local_imports: list[tuple[str, str, str]] = []
    reexports = {
        (b.line, b.col): (b.module, b.module_path)
        for b in ctx._bindings_by_path.get(path, ())
        if b.module_path
    }
    for stmt in root.children:
        if stmt.type == cs.TS_IMPORT_STATEMENT:
            local_imports.extend(_collect_js_local_imports(ctx, path, stmt, reexports))
            continue
        if stmt.type != cs.TS_EXPORT_STATEMENT:
            continue
        if local_name := _record_js_export_decl(stmt, draft):
            default_local_name = local_name
        stmt_dyn, target = _collect_js_direct_clauses(ctx, path, stmt, reexports, draft)
        dynamic = dynamic or stmt_dyn
        if target is not None:
            star_targets.append(target)
    return _JsDirectExports(
        frozenset(draft.names),
        dynamic,
        tuple(star_targets),
        named_reexports=tuple(draft.named_reexports),
        namespace_exports=tuple(draft.namespace_exports),
        local_imports=tuple(local_imports),
        local_exports=tuple(draft.local_exports),
        external_reexports=tuple(draft.external_reexports),
        default_local_name=default_local_name,
    )


def _collect_js_namespace_export_clause(
    child: Node,
    reexport_target: tuple[str, str] | None,
    ext_spec: str,
    draft: _JsExportDraft,
) -> bool:
    dynamic = False
    for sub in child.named_children:
        if sub.type != cs.TS_IDENTIFIER or not (exported := _node_text(sub)):
            continue
        if reexport_target is not None:
            draft.namespace_exports.append((exported, reexport_target[1]))
        elif ext_spec:
            draft.external_reexports.append(
                (
                    exported,
                    cs.IMPORTED_NAME_WILDCARD,
                    f"{_EXT_ORIGIN_PREFIX}{ext_spec}",
                )
            )
        else:
            dynamic = True
    return dynamic


def _collect_js_export_clause(
    child: Node,
    reexport_target: tuple[str, str] | None,
    has_source: bool,
    ext_spec: str,
    draft: _JsExportDraft,
) -> bool:
    if reexport_target is not None:
        _collect_js_named_reexports(child, reexport_target[1], draft.named_reexports)
        return False
    if has_source and ext_spec:
        _collect_js_external_reexport_names(
            child, f"{_EXT_ORIGIN_PREFIX}{ext_spec}", draft.external_reexports
        )
        return False
    if has_source:
        return True
    _collect_js_local_export_specifiers(child, draft.local_exports)
    return False


def _collect_js_direct_clauses(
    ctx: _AnalyzerContext,
    path: str,
    stmt: Node,
    reexports: Mapping[tuple[int | None, int | None], tuple[str, str]],
    draft: _JsExportDraft,
) -> tuple[bool, tuple[str, str] | None]:
    source = stmt.child_by_field_name(cs.FIELD_SOURCE)
    has_source = source is not None
    ext_spec = _node_text(source).strip("\"'`") if has_source else ""
    reexport_target = (
        _resolve_js_star_target(ctx, path, stmt, reexports) if has_source else None
    )
    clause_dynamic = False
    for child in stmt.named_children:
        if child.type == cs.TS_EXPORT_CLAUSE:
            clause_dynamic = clause_dynamic or _collect_js_export_clause(
                child, reexport_target, has_source, ext_spec, draft
            )
        elif child.type == "namespace_export":
            clause_dynamic = clause_dynamic or _collect_js_namespace_export_clause(
                child, reexport_target, ext_spec, draft
            )
    if not _is_js_star_reexport(stmt):
        return clause_dynamic, None
    return (
        (True, None) if reexport_target is None else (clause_dynamic, reexport_target)
    )


def _collect_js_external_reexport_names(
    clause: Node, ext_origin: str, out: list[tuple[str, str, str]]
) -> None:
    for spec in clause.named_children:
        alias = _node_text(spec.child_by_field_name(cs.FIELD_ALIAS))
        orig = _node_text(spec.child_by_field_name(cs.FIELD_NAME))
        if orig:
            out.append((alias or orig, orig, ext_origin))


def _collect_js_named_reexports(
    clause: Node, target_path: str, out: list[tuple[str, str, str]]
) -> None:
    for spec in clause.named_children:
        alias = _node_text(spec.child_by_field_name(cs.FIELD_ALIAS))
        orig = _node_text(spec.child_by_field_name(cs.FIELD_NAME))
        if orig:
            out.append((alias or orig, orig, target_path))


def _collect_js_local_export_specifiers(
    clause: Node, out: list[tuple[str, str]]
) -> None:
    for spec in clause.named_children:
        alias = _node_text(spec.child_by_field_name(cs.FIELD_ALIAS))
        orig = _node_text(spec.child_by_field_name(cs.FIELD_NAME))
        if orig:
            out.append((alias or orig, orig))


def _is_js_star_reexport(stmt: Node) -> bool:
    return any(c.type == "*" for c in stmt.children) and not any(
        c.type == "namespace_export" for c in stmt.named_children
    )


def _resolve_js_star_target(
    ctx: _AnalyzerContext,
    path: str,
    stmt: Node,
    reexports: Mapping[tuple[int | None, int | None], tuple[str, str]],
) -> tuple[str, str] | None:
    target = reexports.get((stmt.start_point[0] + 1, stmt.start_point[1]))
    if target is not None and (ctx.repo_root is None or ctx.file_exists(target[1])):
        return target
    source = stmt.child_by_field_name(cs.FIELD_SOURCE)
    spec = _node_text(source).strip("\"'`")
    if not spec:
        return None
    rel_path = ctx.resolve_js_import_path(path, spec)
    if rel_path is None:
        return None
    return ctx.path_to_module.get(rel_path, ""), rel_path


_JS_FUNCTION_TYPES = frozenset(
    {
        cs.TS_FUNCTION_DECLARATION,
        "function_expression",
        "arrow_function",
        "method_definition",
        "generator_function",
        "generator_function_declaration",
    }
)
_JS_CLASS_TYPES = frozenset(
    {cs.TS_CLASS_DECLARATION, cs.TS_ABSTRACT_CLASS_DECLARATION, "class"}
)


def _js_scope_bindings(container: Node) -> set[str]:
    names: set[str] = set()
    for child in container.named_children:
        if child.type == cs.TS_EXPORT_STATEMENT:
            if decl := child.child_by_field_name(cs.FIELD_DECLARATION):
                names.update(_js_decl_names(decl))
        elif child.type == cs.TS_IMPORT_STATEMENT:
            names.update(_js_import_local_names(child))
        else:
            names.update(_js_decl_names(child))
    return names


def _js_hoisted_var_names(container: Node) -> set[str]:
    """Collect function-scoped `var` bindings from nested blocks (not nested fns)."""
    names: set[str] = set()
    stack: list[Node] = list(container.named_children)
    while stack:
        node = stack.pop()
        if node.type in _JS_FUNCTION_TYPES or node.type in _JS_CLASS_TYPES:
            continue
        if node.type == "variable_declaration":
            names.update(_js_decl_names(node))
            continue
        if node.type == "for_in_statement" and any(
            c.type == "var" for c in node.children
        ):
            names.update(_js_pattern_names(node.child_by_field_name(cs.FIELD_LEFT)))
        stack.extend(node.named_children)
    return names


def _js_scope_has_direct_eval(container: Node) -> bool:
    """True when `container` invokes direct `eval(...)` outside nested functions."""
    stack: list[Node] = list(container.named_children)
    while stack:
        node = stack.pop()
        if node.type in _JS_FUNCTION_TYPES:
            continue
        if node.type == cs.TS_CALL_EXPRESSION:
            func = node.child_by_field_name(cs.FIELD_FUNCTION)
            if (
                func is not None
                and func.type == cs.TS_IDENTIFIER
                and _node_text(func) == "eval"
            ):
                return True
        stack.extend(node.named_children)
    return False


def _js_function_own_name(func_node: Node) -> str:
    if func_node.type in ("function_expression", "generator_function"):
        return _node_text(func_node.child_by_field_name(cs.FIELD_NAME))
    return ""


def _js_param_nodes(func_node: Node) -> list[Node]:
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is not None:
        return list(params.named_children)
    single = func_node.child_by_field_name("parameter")
    return [single] if single is not None else []


def _js_namespace_part_names(part: Node) -> Iterator[str]:
    for sub in part.named_children:
        if sub.type == cs.TS_IDENTIFIER and (alias := _node_text(sub)):
            yield alias


def _js_namespace_import_names(stmt: Node) -> Iterator[str]:
    for child in stmt.named_children:
        if child.type != cs.TS_IMPORT_CLAUSE:
            continue
        for part in child.named_children:
            if part.type == "namespace_import":
                yield from _js_namespace_part_names(part)


def _js_ast_namespace_aliases(
    root: Node, path: str, ctx: _AnalyzerContext
) -> dict[str, tuple[str, str]]:
    """Resolve `import * as ns from ...` using the snapshot's own bindings + AST."""
    aliases = {
        b.bound: (b.module, b.module_path)
        for b in ctx._bindings_by_path.get(path, ())
        if b.imported_name == cs.IMPORTED_NAME_WILDCARD
        and b.bound
        and b.module_path
        and (ctx.repo_root is None or ctx.file_exists(b.module_path))
    }
    for stmt in root.named_children:
        if stmt.type != cs.TS_IMPORT_STATEMENT:
            continue
        source = stmt.child_by_field_name(cs.FIELD_SOURCE)
        spec = _node_text(source).strip("\"'`")
        if not spec:
            continue
        rel_path = ctx.resolve_js_import_path(path, spec)
        target_mod = (
            ctx.path_to_module.get(rel_path, "") if rel_path is not None else ""
        )
        for alias in _js_namespace_import_names(stmt):
            if rel_path is not None:
                aliases[alias] = (target_mod, rel_path)
            elif ctx.source_override is not None:
                aliases.pop(alias, None)
    return aliases


def _js_missing_resolved_specifiers(
    stmt: Node, path: str, spec: str, target_rel: str, ctx: _AnalyzerContext
) -> list[_ScopedRef]:
    target_mod = ctx.path_to_module.get(target_rel, "")
    surface = ctx.js_surface(target_mod, target_rel)
    if surface.dynamic:
        return []
    found: list[_ScopedRef] = []
    for name, node in _js_imported_specifier_names(stmt):
        if name not in surface.names:
            found.append(
                _ScopedRef(
                    "",
                    UnresolvedReference(
                        path=path,
                        line=node.start_point[0] + 1,
                        col=node.start_point[1],
                        kind=cs.UnresolvedRefKind.IMPORT,
                        name=name,
                        target=target_mod or spec,
                        finding=True,
                        suggestion=_suggest(name, surface.names),
                    ),
                )
            )
    return found


def _js_check_unresolved_stmt(
    stmt: Node, path: str, spec: str, ctx: _AnalyzerContext
) -> list[_ScopedRef]:
    if spec.startswith("."):
        rel_target = ctx.resolve_js_relative_path(path, spec)
        if rel_target is None:
            return _js_missing_module_refs(stmt, path, spec)
        return _js_missing_resolved_specifiers(stmt, path, spec, rel_target, ctx)
    alias_status, alias_target = ctx.resolve_js_ts_alias(path, spec)
    if alias_status == "missing":
        return _js_missing_module_refs(stmt, path, spec)
    if alias_status == "resolved" and alias_target is not None:
        return _js_missing_resolved_specifiers(stmt, path, spec, alias_target, ctx)
    return []


def _js_unresolved_relative_imports(
    root: Node, path: str, ctx: _AnalyzerContext
) -> list[_ScopedRef]:
    """Report broken relative and tsconfig-aliased JS/TS imports/re-exports."""
    if ctx.repo_root is None:
        return []
    resolved_positions = {
        (b.line, b.col)
        for b in ctx._bindings_by_path.get(path, ())
        if b.module_path
        and b.line is not None
        and b.col is not None
        and ctx.file_exists(b.module_path)
    }
    found: list[_ScopedRef] = []
    for stmt in root.named_children:
        if stmt.type not in (cs.TS_IMPORT_STATEMENT, cs.TS_EXPORT_STATEMENT):
            continue
        source = stmt.child_by_field_name(cs.FIELD_SOURCE)
        if source is None:
            continue
        spec = _node_text(source).strip("\"'`")
        if (
            not spec
            or (stmt.start_point[0] + 1, stmt.start_point[1]) in resolved_positions
        ):
            continue
        found.extend(_js_check_unresolved_stmt(stmt, path, spec, ctx))
    return found


def _js_missing_module_refs(stmt: Node, path: str, spec: str) -> list[_ScopedRef]:
    names = list(_js_imported_specifier_names(stmt))
    if not names:
        return [
            _ScopedRef(
                "",
                UnresolvedReference(
                    path=path,
                    line=stmt.start_point[0] + 1,
                    col=stmt.start_point[1],
                    kind=cs.UnresolvedRefKind.IMPORT,
                    name=spec,
                    target=spec,
                    finding=True,
                    suggestion=None,
                ),
            )
        ]
    return [
        _ScopedRef(
            "",
            UnresolvedReference(
                path=path,
                line=node.start_point[0] + 1,
                col=node.start_point[1],
                kind=cs.UnresolvedRefKind.IMPORT,
                name=name,
                target=spec,
                finding=True,
                suggestion=None,
            ),
        )
        for name, node in names
    ]


def _js_specifier_nodes(container: Node) -> Iterator[tuple[str, Node]]:
    for spec in container.named_children:
        name_node = spec.child_by_field_name(cs.FIELD_NAME)
        if name_node is not None and (name := _node_text(name_node)):
            yield name, name_node


def _js_imported_specifier_names(stmt: Node) -> Iterator[tuple[str, Node]]:
    for child in stmt.named_children:
        if child.type == cs.TS_IMPORT_CLAUSE:
            for part in child.named_children:
                if part.type == cs.TS_NAMED_IMPORTS:
                    yield from _js_specifier_nodes(part)
        elif child.type == cs.TS_EXPORT_CLAUSE:
            yield from _js_specifier_nodes(child)


class _JsFileWalker:
    """Walks one JS/TS tree-sitter AST checking module-attribute and bare calls."""

    __slots__ = ("path", "ctx", "ns_aliases", "findings")

    def __init__(
        self,
        path: str,
        ctx: _AnalyzerContext,
        ns_aliases: dict[str, tuple[str, str]],
    ) -> None:
        self.path = path
        self.ctx = ctx
        self.ns_aliases = ns_aliases
        self.findings: list[_ScopedRef] = []

    def walk(
        self,
        node: Node,
        visible: frozenset[str],
        local_shadow: frozenset[str],
        dynamic: bool,
        scope: str,
    ) -> None:
        if node.type == "with_statement":
            dynamic = True
        elif node.type in _JS_FUNCTION_TYPES:
            self._walk_function(node, visible, local_shadow, dynamic, scope)
            return
        elif node.type == "statement_block":
            added = _js_scope_bindings(node)
            visible = visible | added
            local_shadow = local_shadow | added
        elif node.type == "catch_clause":
            added = set(_js_pattern_names(node.child_by_field_name("parameter")))
            visible = visible | added
            local_shadow = local_shadow | added
        elif node.type in ("for_statement", "for_in_statement"):
            added = self._for_bindings(node)
            visible = visible | added
            local_shadow = local_shadow | added
        elif node.type == cs.TS_CALL_EXPRESSION:
            self._check_call(node, visible, local_shadow, dynamic, scope)
        for child in node.named_children:
            self.walk(child, visible, local_shadow, dynamic, scope)

    def _walk_function(
        self,
        node: Node,
        visible: frozenset[str],
        local_shadow: frozenset[str],
        dynamic: bool,
        scope: str,
    ) -> None:
        fn_label = _node_text(node.child_by_field_name(cs.FIELD_NAME))
        child_scope = (
            f"{scope}.{fn_label}" if (scope and fn_label) else (fn_label or scope)
        )
        body = node.child_by_field_name(cs.FIELD_BODY)
        param_nodes = _js_param_nodes(node)
        fn_dynamic = dynamic or any(_js_scope_has_direct_eval(p) for p in param_nodes)
        if body is not None and _js_scope_has_direct_eval(body):
            fn_dynamic = True
        seen_params: set[str] = set()
        if own_name := _js_function_own_name(node):
            seen_params.add(own_name)
        for param in param_nodes:
            self._walk_param_defaults(
                param,
                visible | seen_params,
                local_shadow | seen_params,
                fn_dynamic,
                child_scope,
            )
            seen_params.update(_js_pattern_names(param))
        if body is None:
            return
        body_names = _js_scope_bindings(body) | _js_hoisted_var_names(body)
        added = seen_params | body_names
        self.walk(body, visible | added, local_shadow | added, fn_dynamic, child_scope)

    def _walk_param_defaults(
        self,
        param: Node,
        visible: frozenset[str],
        local_shadow: frozenset[str],
        dynamic: bool,
        scope: str,
    ) -> None:
        for child in param.named_children:
            if child.type in ("type_annotation", "type_arguments"):
                continue
            self.walk(child, visible, local_shadow, dynamic, scope)

    @staticmethod
    def _for_bindings(node: Node) -> set[str]:
        names: set[str] = set()
        if init := node.child_by_field_name("initializer"):
            names.update(_js_decl_names(init))
        if left := node.child_by_field_name(cs.FIELD_LEFT):
            names.update(_js_pattern_names(left))
            names.update(_js_decl_names(left))
        return names

    def _check_call(
        self,
        call: Node,
        visible: frozenset[str],
        local_shadow: frozenset[str],
        dynamic: bool,
        scope: str,
    ) -> None:
        func = call.child_by_field_name(cs.FIELD_FUNCTION)
        if func is None:
            return
        if func.type == cs.TS_IDENTIFIER:
            name = _node_text(func)
            if (
                name
                and name != "eval"
                and name not in visible
                and name not in _JS_GLOBALS
            ):
                self.findings.append(
                    _ScopedRef(
                        scope,
                        UnresolvedReference(
                            path=self.path,
                            line=call.start_point[0] + 1,
                            col=call.start_point[1],
                            kind=cs.UnresolvedRefKind.UNKNOWN_NAME,
                            name=name,
                            target=None,
                            finding=not dynamic,
                            suggestion=_suggest(name, visible),
                        ),
                    )
                )
            return
        if func.type == "member_expression":
            self._check_member_call(call, func, local_shadow, scope)

    def _check_member_call(
        self,
        call: Node,
        func: Node,
        local_shadow: frozenset[str],
        scope: str,
    ) -> None:
        obj = func.child_by_field_name("object")
        prop = func.child_by_field_name("property")
        if obj is None or prop is None or obj.type != cs.TS_IDENTIFIER:
            return
        alias = _node_text(obj)
        attr = _node_text(prop)
        if (
            not alias
            or not attr
            or alias in local_shadow
            or alias not in self.ns_aliases
        ):
            return
        target_mod, target_path = self.ns_aliases[alias]
        surface = self.ctx.js_surface(target_mod, target_path)
        if surface.dynamic or attr in surface.names:
            return
        self.findings.append(
            _ScopedRef(
                scope,
                UnresolvedReference(
                    path=self.path,
                    line=call.start_point[0] + 1,
                    col=call.start_point[1],
                    kind=cs.UnresolvedRefKind.MISSING_ATTRIBUTE,
                    name=f"{alias}.{attr}",
                    target=target_mod,
                    finding=True,
                    suggestion=_suggest(attr, surface.names),
                ),
            )
        )


def _analyze_js_ts_source(
    path: str, text: str, language: cs.SupportedLanguage, ctx: _AnalyzerContext
) -> list[_ScopedRef]:
    root = _js_parse(text, language)
    if root is None:
        return []
    ns_aliases = _js_ast_namespace_aliases(root, path, ctx)
    top_names = frozenset(_js_scope_bindings(root) | _js_hoisted_var_names(root))
    top_dynamic = _js_scope_has_direct_eval(root)
    walker = _JsFileWalker(path, ctx, ns_aliases)
    for child in root.named_children:
        walker.walk(child, top_names, frozenset(), top_dynamic, "")
    return [*_js_unresolved_relative_imports(root, path, ctx), *walker.findings]


# --- Orchestration & before/after diffing -------------------------------------


def _line_correspondence(
    old_text: str, new_text: str
) -> tuple[dict[int, int], list[tuple[int, int, int, int]]]:
    """Return `(equal_new_to_old_line, replace_hunks)` with 1-based inclusive spans."""
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    equal_map: dict[int, int] = {}
    replaces: list[tuple[int, int, int, int]] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(
        None, old_lines, new_lines
    ).get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                equal_map[j1 + offset + 1] = i1 + offset + 1
        elif tag == "replace":
            replaces.append((i1 + 1, i2, j1 + 1, j2))
    return equal_map, replaces


type _ExactRefKey = tuple[str, int, cs.UnresolvedRefKind, str, str | None, bool]
type _HunkRefKey = tuple[str, cs.UnresolvedRefKind, str, str | None, bool]


def _consume_matching_ref(
    budget: Counter[_ExactRefKey],
    scope: str,
    old_line: int,
    ref: UnresolvedReference,
) -> bool:
    """Consume a compatible before-record: a definite finding only cancels
    against a definite before-record, never against a hint (`finding=False`)."""
    base = (scope, old_line, ref["kind"], ref["name"], ref["target"])
    if ref["finding"]:
        key = (*base, True)
        if budget[key] > 0:
            budget[key] -= 1
            return True
        return False
    for flag in (False, True):
        key = (*base, flag)
        if budget[key] > 0:
            budget[key] -= 1
            return True
    return False


def _consume_hunk_ref(
    budget: Counter[_HunkRefKey], scope: str, ref: UnresolvedReference
) -> bool:
    base = (scope, ref["kind"], ref["name"], ref["target"])
    if ref["finding"]:
        key = (*base, True)
        if budget[key] > 0:
            budget[key] -= 1
            return True
        return False
    for flag in (False, True):
        key = (*base, flag)
        if budget[key] > 0:
            budget[key] -= 1
            return True
    return False


def _subtract_by_correspondence(
    after_refs: list[_ScopedRef],
    before_refs: list[_ScopedRef],
    old_text: str,
    new_text: str,
) -> list[UnresolvedReference]:
    """Drop after-edit refs already present in the same scope on matching lines
    or within the corresponding `"replace"` hunk."""
    equal_map, replaces = _line_correspondence(old_text, new_text)
    preexisting_exact: Counter[_ExactRefKey] = Counter(
        (scope, r["line"], r["kind"], r["name"], r["target"], r["finding"])
        for scope, r in before_refs
    )
    remaining_after: list[_ScopedRef] = []
    for scope, ref in after_refs:
        if (old_line := equal_map.get(ref["line"])) is not None:
            if _consume_matching_ref(preexisting_exact, scope, old_line, ref):
                continue
        remaining_after.append(_ScopedRef(scope, ref))
    if not remaining_after or not replaces:
        return [ref for _scope, ref in remaining_after]
    return _subtract_replace_hunks(remaining_after, preexisting_exact, replaces)


def _subtract_replace_hunks(
    remaining_after: list[_ScopedRef],
    remaining_before: Counter[_ExactRefKey],
    replaces: list[tuple[int, int, int, int]],
) -> list[UnresolvedReference]:
    hunk_budgets: list[Counter[_HunkRefKey]] = []
    for old_start, old_end, _new_start, _new_end in replaces:
        budget: Counter[_HunkRefKey] = Counter()
        for (
            scope,
            old_line,
            kind,
            name,
            target,
            flag,
        ), count in remaining_before.items():
            if count > 0 and old_start <= old_line <= old_end:
                budget[(scope, kind, name, target, flag)] += count
        hunk_budgets.append(budget)
    introduced: list[UnresolvedReference] = []
    for scope, ref in remaining_after:
        hunk_idx = next(
            (
                idx
                for idx, (_os, _oe, ns, ne) in enumerate(replaces)
                if ns <= ref["line"] <= ne
            ),
            None,
        )
        if hunk_idx is not None and _consume_hunk_ref(
            hunk_budgets[hunk_idx], scope, ref
        ):
            continue
        introduced.append(ref)
    return introduced


class _BaseImport(NamedTuple):
    """Import binding parsed directly from `base_source`."""

    importer: str
    importer_path: str
    module: str
    module_path: str
    imported_name: str
    line: int
    col: int


def _py_base_imports_for_stmt(
    node: ast.ImportFrom,
    importer_qn: str,
    path: str,
    project_prefix: str,
    is_package: bool,
    before_ctx: _AnalyzerContext,
) -> list[_BaseImport]:
    base_qn = _resolve_py_import_from(
        importer_qn,
        node,
        project_prefix,
        is_package=is_package,
        ctx=before_ctx,
    )
    base_path = before_ctx.resolve_py_module_path(base_qn) if base_qn else None
    if base_qn is None or base_path is None:
        return []
    return [
        _BaseImport(
            importer=importer_qn,
            importer_path=path,
            module=base_qn,
            module_path=base_path,
            imported_name=alias.name,
            line=node.lineno,
            col=node.col_offset,
        )
        for alias in node.names
        if alias.name != cs.IMPORTED_NAME_WILDCARD
    ]


def _extract_py_base_imports(
    path: str, old_text: str, before_ctx: _AnalyzerContext
) -> list[_BaseImport]:
    try:
        tree = ast.parse(old_text)
    except SyntaxError:
        return []
    importer_qn = before_ctx.path_to_module.get(path) or _infer_py_module_qn(
        path, before_ctx
    )
    project_prefix = (
        importer_qn.split(cs.SEPARATOR_DOT, 1)[0]
        if importer_qn
        else before_ctx.project_prefix
    )
    if not importer_qn or not project_prefix:
        return []
    is_package = Path(path).name in cs.PY_PACKAGE_INIT_FILES
    found: list[_BaseImport] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            found.extend(
                _py_base_imports_for_stmt(
                    node, importer_qn, path, project_prefix, is_package, before_ctx
                )
            )
    return found


def _js_clause_specifier_names(clause: Node) -> list[str]:
    return [
        orig
        for spec in clause.named_children
        if (orig := _node_text(spec.child_by_field_name(cs.FIELD_NAME)))
    ]


def _js_stmt_imported_names(stmt: Node) -> list[str]:
    names: list[str] = []
    for child in stmt.named_children:
        if child.type == cs.TS_IMPORT_CLAUSE:
            for part in child.named_children:
                if part.type == cs.TS_IDENTIFIER:
                    names.append(cs.JS_DEFAULT_EXPORT_NAME)
                elif part.type == cs.TS_NAMED_IMPORTS:
                    names.extend(_js_clause_specifier_names(part))
        elif child.type == cs.TS_EXPORT_CLAUSE:
            names.extend(_js_clause_specifier_names(child))
    return names


def _extract_js_base_imports(
    path: str,
    old_text: str,
    language: cs.SupportedLanguage,
    before_ctx: _AnalyzerContext,
) -> list[_BaseImport]:
    root = _js_parse(old_text, language)
    if root is None:
        return []
    importer_qn = before_ctx.path_to_module.get(path, "")
    by_line_name = {
        (b.line, b.imported_name): (b.module, b.module_path)
        for b in before_ctx._bindings_by_path.get(path, ())
        if b.module_path
    }
    found: list[_BaseImport] = []
    for stmt in root.named_children:
        if stmt.type not in (cs.TS_IMPORT_STATEMENT, cs.TS_EXPORT_STATEMENT):
            continue
        source = stmt.child_by_field_name(cs.FIELD_SOURCE)
        if source is None:
            continue
        spec = _node_text(source).strip("\"'`")
        line = stmt.start_point[0] + 1
        col = stmt.start_point[1]
        rel_target = before_ctx.resolve_js_import_path(path, spec)
        for imported_name in _js_stmt_imported_names(stmt):
            if rel_target is not None:
                mod_qn = before_ctx.path_to_module.get(rel_target, "")
                mod_path = rel_target
            elif (mapped := by_line_name.get((line, imported_name))) is not None and (
                before_ctx.repo_root is None or before_ctx.file_exists(mapped[1])
            ):
                mod_qn, mod_path = mapped
            else:
                continue
            found.append(
                _BaseImport(
                    importer=importer_qn,
                    importer_path=path,
                    module=mod_qn,
                    module_path=mod_path,
                    imported_name=imported_name,
                    line=line,
                    col=col,
                )
            )
    return found


def _extract_base_unresolved_imports(
    path: str, old_text: str, before_ctx: _AnalyzerContext
) -> list[_ScopedRef]:
    language = get_language_for_extension(Path(path).suffix)
    if language == cs.SupportedLanguage.PYTHON:
        bindings = _extract_py_base_imports(path, old_text, before_ctx)
    elif language in cs.JS_TS_LANGUAGES:
        bindings = _extract_js_base_imports(path, old_text, language, before_ctx)
    else:
        return []
    unresolved: list[_ScopedRef] = []
    for binding in bindings:
        if (ref := _check_import_binding(binding, before_ctx)) is not None:
            unresolved.append(_ScopedRef("", ref))
    return unresolved


def _is_checkable_import_binding(
    binding: ImportBinding,
    after_paths: frozenset[str],
    skipped: frozenset[str],
    ctx: _AnalyzerContext,
) -> bool:
    if (
        binding.importer_path in skipped
        or not binding.module_path
        or not binding.imported_name
        or binding.imported_name == cs.IMPORTED_NAME_WILDCARD
    ):
        return False
    if binding.importer_path not in after_paths and ctx.repo_root is not None:
        return ctx.file_exists(binding.importer_path)
    return True


def _subtract_edited_import_refs(
    edited_by_path: Mapping[str, list[UnresolvedReference]],
    ctx: _AnalyzerContext,
    before_ctx: _AnalyzerContext,
    base_source: Callable[[str], bytes | None],
) -> list[UnresolvedReference]:
    found: list[UnresolvedReference] = []
    for path, refs in edited_by_path.items():
        old_raw = base_source(path)
        new_text = ctx.read_text(path)
        if old_raw is None or new_text is None:
            found.extend(refs)
            continue
        old_text = decode_source(old_raw, Path(path))
        before_refs = _extract_base_unresolved_imports(path, old_text, before_ctx)
        found.extend(
            _subtract_by_correspondence(
                [_ScopedRef("", r) for r in refs], before_refs, old_text, new_text
            )
        )
    return found


def _js_barrel_reexports_any(
    barrel_path: str, target_paths: set[str], ctx: _AnalyzerContext
) -> bool:
    direct = ctx.js_direct_exports(barrel_path)
    if any(tgt in target_paths for _mod, tgt in direct.star_targets):
        return True
    if any(tgt in target_paths for _exp, _orig, tgt in direct.named_reexports):
        return True
    exported_locals = {local for _exp, local in direct.local_exports}
    return any(
        local in exported_locals and tgt in target_paths
        for local, _orig, tgt in direct.local_imports
    )


def _is_unchanged_js_file(
    imp_path: str,
    after_paths: frozenset[str],
    skipped: frozenset[str],
    ctx: _AnalyzerContext,
) -> bool:
    return bool(
        imp_path
        and imp_path not in after_paths
        and imp_path not in skipped
        and get_language_for_extension(Path(imp_path).suffix) in cs.JS_TS_LANGUAGES
        and ctx.file_exists(imp_path)
    )


def _reverse_import_graph(
    before: Snapshot, after: Snapshot
) -> tuple[dict[str, set[str]], dict[str, str]]:
    rev_imports: dict[str, set[str]] = {}
    for importer_qn, targets in before.imports.items():
        for target_qn in targets:
            rev_imports.setdefault(target_qn, set()).add(importer_qn)
    mod_paths = dict(before.module_paths)
    mod_paths.update(after.module_paths)
    for mod_qn, mod_path in (*before.modules, *after.modules):
        if mod_qn and mod_path:
            mod_paths[mod_qn] = mod_path
    return rev_imports, mod_paths


def _find_affected_js_barrels(
    rev_imports: Mapping[str, set[str]],
    mod_paths: Mapping[str, str],
    after_paths: frozenset[str],
    skipped: frozenset[str],
    ctx: _AnalyzerContext,
) -> set[str]:
    seed_mods = {
        mod_qn for mod_qn, mod_path in mod_paths.items() if mod_path in after_paths
    }
    affected_paths: set[str] = set(after_paths)
    barrel_mods: set[str] = set()
    queue: deque[str] = deque(seed_mods)
    seen_mods: set[str] = set(seed_mods)
    while queue:
        cur_mod = queue.popleft()
        for importer_qn in rev_imports.get(cur_mod, ()):
            if importer_qn in seen_mods:
                continue
            imp_path = mod_paths.get(importer_qn, "")
            if not _is_unchanged_js_file(imp_path, after_paths, skipped, ctx):
                continue
            if _js_barrel_reexports_any(imp_path, affected_paths, ctx):
                seen_mods.add(importer_qn)
                barrel_mods.add(importer_qn)
                affected_paths.add(imp_path)
                queue.append(importer_qn)
    return barrel_mods


def _unchanged_consumer_barrel_refs(
    consumer_path: str,
    barrel_paths: set[str],
    ctx: _AnalyzerContext,
    before_ctx: _AnalyzerContext,
) -> list[UnresolvedReference]:
    lang = get_language_for_extension(Path(consumer_path).suffix)
    text = ctx.read_text(consumer_path)
    if lang is None or text is None:
        return []
    found: list[UnresolvedReference] = []
    for binding in _extract_js_base_imports(consumer_path, text, lang, ctx):
        if binding.module_path not in barrel_paths:
            continue
        ref = _check_import_binding(binding, ctx)
        if ref is None:
            continue
        before_surface = before_ctx.js_surface(binding.module, binding.module_path)
        if (
            not before_surface.dynamic
            and binding.imported_name in before_surface.names
            and _check_import_binding(binding, before_ctx) is None
        ):
            found.append(ref)
    return found


def _check_unchanged_barrel_consumers(
    consumer_paths: set[str],
    barrel_paths: set[str],
    ctx: _AnalyzerContext,
    before_ctx: _AnalyzerContext,
) -> list[UnresolvedReference]:
    found: list[UnresolvedReference] = []
    for consumer_path in sorted(consumer_paths):
        found.extend(
            _unchanged_consumer_barrel_refs(
                consumer_path, barrel_paths, ctx, before_ctx
            )
        )
    return found


def _unchanged_js_barrel_consumer_refs(
    before: Snapshot,
    after: Snapshot,
    ctx: _AnalyzerContext,
    before_ctx: _AnalyzerContext | None,
    skipped: frozenset[str],
) -> list[UnresolvedReference]:
    """Check unchanged JS/TS consumers importing through `export *` barrels of edited files."""
    if ctx.repo_root is None or before_ctx is None:
        return []
    rev_imports, mod_paths = _reverse_import_graph(before, after)
    barrel_mods = _find_affected_js_barrels(
        rev_imports, mod_paths, after.paths, skipped, ctx
    )
    if not barrel_mods:
        return []
    barrel_paths = {mod_paths[m] for m in barrel_mods if m in mod_paths}
    consumer_paths = {
        imp_path
        for barrel_mod in barrel_mods
        for importer_qn in rev_imports.get(barrel_mod, ())
        if _is_unchanged_js_file(
            imp_path := mod_paths.get(importer_qn, ""), after.paths, skipped, ctx
        )
    }
    return _check_unchanged_barrel_consumers(
        consumer_paths, barrel_paths, ctx, before_ctx
    )


def _consume_preexisting_import_count(
    binding: ImportBinding,
    before_ctx: _AnalyzerContext | None,
    base_source: Callable[[str], bytes | None] | None,
    before_counts: Counter[tuple[str, str, str]],
) -> bool:
    if base_source is not None and before_ctx is not None:
        return False
    count_key = (binding.importer_path, binding.module, binding.imported_name)
    if before_counts[count_key] > 0:
        before_counts[count_key] -= 1
        return True
    return False


def _finalize_missing_import_refs(
    unchanged_found: list[UnresolvedReference],
    edited_by_path: dict[str, list[UnresolvedReference]],
    ctx: _AnalyzerContext,
    before_ctx: _AnalyzerContext | None,
    base_source: Callable[[str], bytes | None] | None,
) -> list[UnresolvedReference]:
    if base_source is None or before_ctx is None:
        return [
            *unchanged_found,
            *(ref for refs in edited_by_path.values() for ref in refs),
        ]
    return [
        *unchanged_found,
        *_subtract_edited_import_refs(edited_by_path, ctx, before_ctx, base_source),
    ]


def _missing_import_refs(
    before: Snapshot,
    after: Snapshot,
    ctx: _AnalyzerContext,
    before_ctx: _AnalyzerContext | None,
    skipped: frozenset[str],
    base_source: Callable[[str], bytes | None] | None,
) -> list[UnresolvedReference]:
    before_counts = Counter(
        (b.importer_path, b.module, b.imported_name) for b in before.bindings
    )
    # Unchanged importers keep the bindings from the pre-edit graph even when
    # the provider edit drops an export; edited importers use `after.bindings`.
    candidates = [
        *(
            b
            for b in before.bindings
            if b.importer_path not in after.paths and b.module_path in after.paths
        ),
        *(b for b in after.bindings if b.importer_path in after.paths),
    ]
    edited_by_path: dict[str, list[UnresolvedReference]] = {}
    unchanged_found: list[UnresolvedReference] = []
    for binding in candidates:
        if not _is_checkable_import_binding(binding, after.paths, skipped, ctx):
            continue
        ref = _check_import_binding(binding, ctx)
        if ref is None:
            continue
        if binding.importer_path not in after.paths:
            if _unchanged_importer_was_valid_before(binding, before, before_ctx):
                unchanged_found.append(ref)
            continue
        if _consume_preexisting_import_count(
            binding, before_ctx, base_source, before_counts
        ):
            continue
        edited_by_path.setdefault(binding.importer_path, []).append(ref)
    unchanged_found.extend(
        _unchanged_js_barrel_consumer_refs(before, after, ctx, before_ctx, skipped)
    )
    return _finalize_missing_import_refs(
        unchanged_found, edited_by_path, ctx, before_ctx, base_source
    )


_JS_TOP_LEVEL_NODE_TYPES = frozenset(
    {
        "function_declaration",
        "generator_function_declaration",
        "class_declaration",
        "abstract_class_declaration",
        "interface_declaration",
        "type_alias_declaration",
        "enum_declaration",
    }
)


def _js_defines_top_level_node(
    text: str, language: cs.SupportedLanguage, name: str
) -> bool:
    parsers, _queries = load_parsers()
    parser = parsers.get(language)
    if parser is None:
        return False
    root = parser.parse(text.encode(cs.ENCODING_UTF8)).root_node
    for child in root.named_children:
        target = (
            child.child_by_field_name("declaration")
            if child.type == "export_statement"
            else child
        )
        if target is None or target.type not in _JS_TOP_LEVEL_NODE_TYPES:
            continue
        ident = target.child_by_field_name(cs.FIELD_NAME)
        if ident is not None and _node_text(ident) == name:
            return True
    return False


def _base_defines_graph_node(
    module_path: str, name: str, before_ctx: _AnalyzerContext
) -> bool:
    """True when `base_source(module_path)` defines `name` as a top-level
    function/class node that a matching `before` snapshot holds in
    `before.definitions`."""
    lang = get_language_for_extension(Path(module_path).suffix)
    if lang == cs.SupportedLanguage.PYTHON:
        tree = before_ctx.py_ast(module_path)
        if tree is None:
            return False
        return any(
            isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and stmt.name == name
            for stmt in tree.body
        )
    if lang in cs.JS_TS_LANGUAGES:
        text = before_ctx.read_text(module_path)
        return (
            _js_defines_top_level_node(text, lang, name) if text is not None else False
        )
    return False


def _unchanged_importer_was_valid_before(
    binding: ImportBinding,
    before: Snapshot,
    before_ctx: _AnalyzerContext | None,
) -> bool:
    if before_ctx is None:
        return (
            f"{binding.module}{cs.SEPARATOR_DOT}{binding.imported_name}"
            in before.definitions
        )
    if _check_import_binding(binding, before_ctx) is not None:
        return False
    if (
        f"{binding.module}{cs.SEPARATOR_DOT}{binding.imported_name}"
        in before.definitions
    ):
        return True
    # If base defines this exact name as a top-level graph node (def/class),
    # a graph indexed at base holds it in `before.definitions`; its absence
    # when the module is indexed in `before` means `before` already reflects
    # the post-rename/post-delete state, whereas an assignment/re-export never
    # appears in `before.definitions` and stays checked against base bytes.
    module_indexed = any(qn == binding.module for qn, _path in before.modules)
    if module_indexed and _base_defines_graph_node(
        binding.module_path, binding.imported_name, before_ctx
    ):
        return False
    return True


def _is_py_submodule_import(
    binding: ImportBinding | _BaseImport, ctx: _AnalyzerContext
) -> bool:
    """True when `from pkg import sub` resolved directly to module `pkg.sub`."""
    if binding.module.rsplit(cs.SEPARATOR_DOT, 1)[-1] != binding.imported_name:
        return False
    tree = ctx.py_ast(binding.importer_path)
    if tree is None:
        return False
    project_prefix = binding.importer.split(cs.SEPARATOR_DOT, 1)[0]
    is_package = Path(binding.importer_path).name in cs.PY_PACKAGE_INIT_FILES
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if not _stmt_covers_line(node, binding.line):
            continue
        if _py_import_targets_submodule(
            node, binding, project_prefix, is_package=is_package, ctx=ctx
        ):
            return True
    return False


def _stmt_covers_line(node: ast.stmt, line: int | None) -> bool:
    if line is None:
        return True
    end_line = node.end_lineno or node.lineno
    return node.lineno <= line <= end_line


def _py_import_targets_submodule(
    node: ast.Import | ast.ImportFrom,
    binding: ImportBinding | _BaseImport,
    project_prefix: str,
    *,
    is_package: bool,
    ctx: _AnalyzerContext | None = None,
) -> bool:
    if isinstance(node, ast.Import):
        return any(
            alias.name == binding.imported_name
            or alias.name.endswith(f".{binding.imported_name}")
            for alias in node.names
        )
    base_qn = _resolve_py_import_from(
        binding.importer, node, project_prefix, is_package=is_package, ctx=ctx
    )
    if base_qn is None:
        return False
    if f"{base_qn}{cs.SEPARATOR_DOT}{binding.imported_name}" != binding.module:
        return False
    return any(alias.name == binding.imported_name for alias in node.names)


def _check_py_import_binding(
    binding: ImportBinding | _BaseImport, ctx: _AnalyzerContext
) -> UnresolvedReference | None:
    if ctx.py_submodule_path(
        binding.module, binding.module_path, binding.imported_name
    ) is not None or _is_py_submodule_import(binding, ctx):
        return None
    surface = ctx.py_surface(binding.module, binding.module_path)
    if surface.has_getattr or surface.has_unfollowed_star:
        return None
    if ctx.still.binds(
        binding.module,
        binding.module_path,
        binding.imported_name,
        for_callers=False,
    ):
        return None
    return UnresolvedReference(
        path=binding.importer_path,
        line=binding.line or 1,
        col=binding.col or 0,
        kind=cs.UnresolvedRefKind.IMPORT,
        name=binding.imported_name,
        target=binding.module,
        finding=True,
        suggestion=_suggest(binding.imported_name, surface.names),
    )


def _check_js_import_binding(
    binding: ImportBinding | _BaseImport, ctx: _AnalyzerContext
) -> UnresolvedReference | None:
    surface = ctx.js_surface(binding.module, binding.module_path)
    if surface.dynamic or binding.imported_name in surface.names:
        return None
    return UnresolvedReference(
        path=binding.importer_path,
        line=binding.line or 1,
        col=binding.col or 0,
        kind=cs.UnresolvedRefKind.IMPORT,
        name=binding.imported_name,
        target=binding.module,
        finding=True,
        suggestion=_suggest(binding.imported_name, surface.names),
    )


def _check_import_binding(
    binding: ImportBinding | _BaseImport, ctx: _AnalyzerContext
) -> UnresolvedReference | None:
    language = get_language_for_extension(Path(binding.importer_path).suffix)
    if language == cs.SupportedLanguage.PYTHON:
        return _check_py_import_binding(binding, ctx)
    if language in cs.JS_TS_LANGUAGES:
        return _check_js_import_binding(binding, ctx)
    return None


def _analyze_file_refs(path: str, text: str, ctx: _AnalyzerContext) -> list[_ScopedRef]:
    language = get_language_for_extension(Path(path).suffix)
    if language == cs.SupportedLanguage.PYTHON:
        return _analyze_python_source(path, text, ctx)
    if language in cs.JS_TS_LANGUAGES:
        return _analyze_js_ts_source(path, text, language, ctx)
    return []


def _added_line_ranges(
    after: Snapshot, symbols: SymbolDelta
) -> dict[str, list[tuple[int, int]]]:
    ranges: dict[str, list[tuple[int, int]]] = {}
    for qn in symbols["added"]:
        defn = after.definitions.get(qn)
        if defn is not None and defn.path:
            ranges.setdefault(defn.path, []).append((defn.start_line, defn.end_line))
    return ranges


def _filter_file_unresolved_refs(
    path: str,
    text: str,
    after_refs: list[_ScopedRef],
    before_ctx: _AnalyzerContext | None,
    base_source: Callable[[str], bytes | None] | None,
    before_files: set[str],
    added_ranges: dict[str, list[tuple[int, int]]],
) -> list[UnresolvedReference]:
    if base_source is not None and before_ctx is not None:
        old_raw = base_source(path)
        if old_raw is None:
            return [ref for _scope, ref in after_refs]
        old_text = decode_source(old_raw, Path(path))
        before_refs = _analyze_file_refs(path, old_text, before_ctx)
        return _subtract_by_correspondence(after_refs, before_refs, old_text, text)
    if path not in before_files:
        return [ref for _scope, ref in after_refs]
    if ranges := added_ranges.get(path):
        return [
            ref
            for _scope, ref in after_refs
            if any(start <= ref["line"] <= end for start, end in ranges)
        ]
    return []


def unresolved_references(
    before: Snapshot,
    after: Snapshot,
    symbols: SymbolDelta,
    still: _BindingOracle,
    repo_root: Path | None,
    base_source: Callable[[str], bytes | None] | None = None,
    skipped: frozenset[str] = frozenset(),
) -> list[UnresolvedReference]:
    """Unresolved first-party imports, module attributes and calls introduced
    by the edit (issue #3250)."""
    ctx = _AnalyzerContext(after, still, repo_root)
    before_ctx = (
        _AnalyzerContext(
            before,
            None,
            repo_root,
            source_override=base_source,
            overridden_paths=before.paths | after.paths,
        )
        if base_source is not None and repo_root is not None
        else None
    )
    found = _missing_import_refs(before, after, ctx, before_ctx, skipped, base_source)
    if repo_root is None:
        return _dedup_sort(found)
    before_files = (
        {d.path for d in before.definitions.values()}
        | {b.importer_path for b in before.bindings}
        | {p for _qn, p in before.modules if p}
    )
    added_ranges = _added_line_ranges(after, symbols)
    for path in sorted(after.paths - skipped):
        text = ctx.read_text(path)
        if text is None:
            continue
        after_refs = _analyze_file_refs(path, text, ctx)
        if after_refs:
            found.extend(
                _filter_file_unresolved_refs(
                    path,
                    text,
                    after_refs,
                    before_ctx,
                    base_source,
                    before_files,
                    added_ranges,
                )
            )
    return _dedup_sort(found)


def _dedup_sort(refs: list[UnresolvedReference]) -> list[UnresolvedReference]:
    unique: dict[
        tuple[str, int, int, cs.UnresolvedRefKind, str, str | None], UnresolvedReference
    ] = {}
    for ref in refs:
        col_key = 0 if ref["kind"] == cs.UnresolvedRefKind.IMPORT else ref["col"]
        key = (
            ref["path"],
            ref["line"],
            col_key,
            ref["kind"],
            ref["name"],
            ref["target"],
        )
        existing = unique.get(key)
        if existing is None or (
            existing["suggestion"] is None and ref["suggestion"] is not None
        ):
            unique[key] = ref
    return sorted(
        unique.values(),
        key=lambda r: (r["path"], r["line"], r["col"], r["kind"], r["name"]),
    )
