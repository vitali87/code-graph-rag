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
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from difflib import SequenceMatcher, get_close_matches
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol, TypedDict

from tree_sitter import Node

from . import constants as cs
from .language_spec import get_language_for_extension
from .parser_loader import load_parsers
from .parsers.python_source_roots import (
    discover_python_source_roots,
    resolve_via_source_roots,
)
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


class _JsDirectExports(NamedTuple):
    """Direct exports and re-export targets of a single JS/TS file."""

    names: frozenset[str]
    dynamic: bool
    star_targets: tuple[tuple[str, str], ...]
    named_reexports: tuple[tuple[str, str, str], ...] = ()
    namespace_exports: tuple[tuple[str, str], ...] = ()
    local_imports: tuple[tuple[str, str, str], ...] = ()
    local_exports: tuple[tuple[str, str], ...] = ()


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
        "_js_resolved_bindings",
        "_py_pkg_aliases",
        "_py_pkg_visiting",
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
        self.py_source_roots = (
            discover_python_source_roots(repo_root) if repo_root is not None else {}
        )
        self.first_party_py_tops = _collect_py_top_segments(
            module_paths, self.project_prefix
        ) | frozenset(self.py_source_roots.keys())
        self._py_asts: dict[str, ast.Module | None] = {}
        self._py_surfaces: dict[str, _PyModuleSurface] = {}
        self._js_direct_exports: dict[str, _JsDirectExports] = {}
        self._js_surfaces: dict[str, _JsModuleSurface] = {}
        self._js_resolved_bindings: dict[
            str, tuple[dict[str, tuple[str, str]], bool]
        ] = {}
        self._py_pkg_aliases: dict[str, dict[str, tuple[str, str]]] = {}
        self._py_pkg_visiting: set[str] = set()
        by_path: dict[str, list[ImportBinding]] = {}
        for binding in snapshot.bindings:
            by_path.setdefault(binding.importer_path, []).append(binding)
        self._bindings_by_path = by_path

    def resolve_py_absolute_qn(self, module_name: str, project_prefix: str) -> str:
        """Map an absolute Python import name through discovered source roots."""
        if self.repo_root is not None and self.py_source_roots:
            mapped = resolve_via_source_roots(
                self.repo_root, self.py_source_roots, module_name
            )
            if mapped is not None:
                return f"{project_prefix}{cs.SEPARATOR_DOT}{mapped}"
        return f"{project_prefix}{cs.SEPARATOR_DOT}{module_name}"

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
            direct = _JsDirectExports(frozenset(), True, ())
            self._js_direct_exports[path] = direct
            return direct
        direct = _parse_js_direct_exports(self, path, text, language)
        self._js_direct_exports[path] = direct
        return direct

    def _merge_js_star_targets(
        self,
        star_targets: tuple[tuple[str, str], ...],
        bindings: dict[str, tuple[str, str]],
        visiting: frozenset[str],
    ) -> tuple[bool, bool]:
        dynamic = False
        hit_cycle = False
        star_origins: dict[str, set[tuple[str, str]]] = {}
        for _mod, target_path in star_targets:
            sub_bindings, sub_dyn, sub_cycle = self._js_surface_bindings(
                target_path, visiting
            )
            dynamic = dynamic or sub_dyn
            hit_cycle = hit_cycle or sub_cycle
            for name, origin in sub_bindings.items():
                if name == cs.JS_DEFAULT_EXPORT_NAME or name in bindings:
                    continue
                star_origins.setdefault(name, set()).add(origin)
        for name, origins in star_origins.items():
            if len(origins) == 1:
                bindings[name] = next(iter(origins))
        return dynamic, hit_cycle

    def _js_surface_bindings(
        self, path: str, visiting: frozenset[str] = frozenset()
    ) -> tuple[dict[str, tuple[str, str]], bool, bool]:
        """Resolve each exported JS/TS name to its originating `(path, name)` binding."""
        if path in self._js_resolved_bindings:
            cached, cached_dyn = self._js_resolved_bindings[path]
            return cached, cached_dyn, False
        if path in visiting:
            return {}, False, True
        next_visiting = visiting | {path}
        direct = self.js_direct_exports(path)
        hit_cycle = False
        local_origin: dict[str, tuple[str, str]] = {}
        for local, orig, target_path in direct.local_imports:
            sub_bindings, _, sub_cycle = self._js_surface_bindings(
                target_path, next_visiting
            )
            hit_cycle = hit_cycle or sub_cycle
            local_origin[local] = sub_bindings.get(orig, (target_path, orig))
        bindings: dict[str, tuple[str, str]] = {
            name: local_origin.get(name, (path, name)) for name in direct.names
        }
        for exported, local in direct.local_exports:
            bindings[exported] = local_origin.get(local, (path, local))
        for exported, target_path in direct.namespace_exports:
            bindings[exported] = (target_path, cs.IMPORTED_NAME_WILDCARD)
        for exported, orig, target_path in direct.named_reexports:
            sub_bindings, _, sub_cycle = self._js_surface_bindings(
                target_path, next_visiting
            )
            hit_cycle = hit_cycle or sub_cycle
            bindings[exported] = sub_bindings.get(orig, (target_path, orig))
        star_dyn, star_cycle = self._merge_js_star_targets(
            direct.star_targets, bindings, next_visiting
        )
        hit_cycle = hit_cycle or star_cycle
        dynamic = direct.dynamic or star_dyn
        if not hit_cycle or not visiting:
            self._js_resolved_bindings[path] = (bindings, dynamic)
        return bindings, dynamic, hit_cycle

    def js_surface(self, module_qn: str, path: str) -> _JsModuleSurface:
        """Complete export surface preserving binding identity across `export *`."""
        _ = module_qn
        if path in self._js_surfaces:
            return self._js_surfaces[path]
        bindings, dynamic, _ = self._js_surface_bindings(path)
        surface = _JsModuleSurface(frozenset(bindings.keys()), dynamic)
        self._js_surfaces[path] = surface
        return surface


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
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.asname or alias.name.split(".", 1)[0])
            continue
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == cs.IMPORTED_NAME_WILDCARD:
                    stars.append((node.module, node.level))
                else:
                    imported.add(alias.asname or alias.name)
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


def _py_apply_dunder_all_stmt(
    stmt: ast.stmt, exports: list[str] | None
) -> tuple[list[str] | None, bool]:
    """Update static `__all__` state for one statement; returns `(exports, dynamic)`."""
    if isinstance(stmt, ast.Assign):
        if any(_PY_DUNDER_ALL in _py_target_names(t) for t in stmt.targets):
            seq = _py_literal_str_sequence(stmt.value)
            return (seq, False) if seq is not None else (None, True)
    elif isinstance(stmt, ast.AnnAssign):
        if _PY_DUNDER_ALL in _py_target_names(stmt.target) and stmt.value is not None:
            seq = _py_literal_str_sequence(stmt.value)
            return (seq, False) if seq is not None else (None, True)
    elif isinstance(stmt, ast.AugAssign):
        if _PY_DUNDER_ALL in _py_target_names(stmt.target):
            seq = _py_literal_str_sequence(stmt.value)
            if exports is not None and seq is not None and isinstance(stmt.op, ast.Add):
                return [*exports, *seq], False
            return None, True
    elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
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


def _py_extract_dunder_all_stmts(
    stmts: Sequence[ast.stmt], exports: list[str] | None
) -> tuple[list[str] | None, bool]:
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            if (runtime_branch := _py_type_checking_runtime_branch(stmt)) is not None:
                exports, dynamic = _py_extract_dunder_all_stmts(runtime_branch, exports)
                if dynamic:
                    return None, True
                continue
            if _py_stmt_references_dunder_all(stmt):
                return None, True
            continue
        if isinstance(stmt, (ast.Try, ast.TryStar)):
            if _py_stmt_references_dunder_all(stmt):
                return None, True
            continue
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
    own, imported, stars = _py_module_names(tree)
    if name in own or _PY_MODULE_GETATTR in own or bool(stars):
        return True
    if name not in imported:
        return False
    if base_path not in ctx._py_pkg_aliases:
        if base_path in ctx._py_pkg_visiting:
            return True
        ctx._py_pkg_visiting.add(base_path)
        try:
            pkg_aliases, _ = _py_final_module_aliases(tree, base_qn, base_path, ctx)
            ctx._py_pkg_aliases[base_path] = pkg_aliases
        finally:
            ctx._py_pkg_visiting.discard(base_path)
    target = ctx._py_pkg_aliases[base_path].get(name)
    return target is None or target[0] != sub_qn


def _py_stmt_module_aliases(
    stmt: ast.Import | ast.ImportFrom,
    importer_qn: str,
    path: str,
    ctx: _AnalyzerContext,
) -> tuple[dict[str, tuple[str, str]], set[tuple[str, str]]]:
    """Module aliases and loaded `(pkg_qn, sub_name)` pairs bound by one import."""
    project_prefix = (
        importer_qn.split(cs.SEPARATOR_DOT, 1)[0] if importer_qn else ctx.project_prefix
    )
    if not project_prefix:
        return {}, set()
    is_package = Path(path).name in cs.PY_PACKAGE_INIT_FILES
    aliases: dict[str, tuple[str, str]] = {}
    loaded_subs: set[tuple[str, str]] = set()
    if isinstance(stmt, ast.Import):
        for alias in stmt.names:
            parts = alias.name.split(cs.SEPARATOR_DOT)
            local = alias.asname or parts[0]
            target_name = alias.name if alias.asname else local
            candidate = ctx.resolve_py_absolute_qn(target_name, project_prefix)
            if (mod_path := ctx.resolve_py_module_path(candidate)) is not None:
                aliases[local] = (candidate, mod_path)
            if len(parts) > 1:
                for idx in range(1, len(parts)):
                    parent = ctx.resolve_py_absolute_qn(
                        cs.SEPARATOR_DOT.join(parts[:idx]), project_prefix
                    )
                    loaded_subs.add((parent, parts[idx]))
        return aliases, loaded_subs
    base_qn = (
        _resolve_py_import_from(
            importer_qn, stmt, project_prefix, is_package=is_package, ctx=ctx
        )
        if importer_qn
        else None
    )
    if base_qn is None:
        return aliases, loaded_subs
    base_path = ctx.resolve_py_module_path(base_qn)
    for alias in stmt.names:
        if alias.name == cs.IMPORTED_NAME_WILDCARD:
            continue
        local = alias.asname or alias.name
        sub_qn = f"{base_qn}{cs.SEPARATOR_DOT}{alias.name}"
        if (
            base_path
            and base_path != path
            and _py_package_shadows_submodule(
                base_qn, base_path, alias.name, sub_qn, ctx
            )
        ):
            continue
        sub_path = (
            ctx.py_submodule_path(base_qn, base_path, alias.name)
            if base_path
            else ctx.resolve_py_module_path(sub_qn)
        )
        if sub_path and Path(sub_path).suffix in (".py", ".pyi"):
            aliases[local] = (sub_qn, sub_path)
            loaded_subs.add((base_qn, alias.name))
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


def _py_exec_module_aliases(
    stmts: Sequence[ast.stmt],
    importer_qn: str,
    path: str,
    ctx: _AnalyzerContext,
    aliases: dict[str, tuple[str, str]],
    loaded_subs: set[tuple[str, str]],
) -> None:
    for stmt in stmts:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for bound in _py_import_local_targets(stmt):
                aliases.pop(bound, None)
            new_aliases, new_subs = _py_stmt_module_aliases(
                stmt, importer_qn, path, ctx
            )
            aliases.update(new_aliases)
            loaded_subs.update(new_subs)
        elif isinstance(stmt, ast.If):
            if (runtime_branch := _py_type_checking_runtime_branch(stmt)) is not None:
                _py_exec_module_aliases(
                    runtime_branch, importer_qn, path, ctx, aliases, loaded_subs
                )
            else:
                _py_exec_branch_aliases(
                    (stmt.body, stmt.orelse),
                    importer_qn,
                    path,
                    ctx,
                    aliases,
                    loaded_subs,
                )
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            _py_exec_try_aliases(stmt, importer_qn, path, ctx, aliases, loaded_subs)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            header_bound: set[str] = {stmt.name}
            _py_def_header_walrus(stmt, header_bound)
            for name in header_bound:
                aliases.pop(name, None)
        else:
            for name in _py_stmt_bound_names(stmt):
                aliases.pop(name, None)


def _py_exec_branch_aliases(
    branches: Sequence[Sequence[ast.stmt]],
    importer_qn: str,
    path: str,
    ctx: _AnalyzerContext,
    aliases: dict[str, tuple[str, str]],
    loaded_subs: set[tuple[str, str]],
) -> None:
    outgoing: list[dict[str, tuple[str, str]]] = []
    for branch in branches:
        branch_aliases = dict(aliases)
        branch_subs = set(loaded_subs)
        _py_exec_module_aliases(
            branch, importer_qn, path, ctx, branch_aliases, branch_subs
        )
        loaded_subs.update(branch_subs)
        if not _branch_always_exits(branch):
            outgoing.append(branch_aliases)
    joined = _join_alias_maps(outgoing)
    aliases.clear()
    aliases.update(joined)


def _py_exec_try_aliases(
    stmt: ast.Try | ast.TryStar,
    importer_qn: str,
    path: str,
    ctx: _AnalyzerContext,
    aliases: dict[str, tuple[str, str]],
    loaded_subs: set[tuple[str, str]],
) -> None:
    try_aliases = dict(aliases)
    try_subs = set(loaded_subs)
    _py_exec_module_aliases(stmt.body, importer_qn, path, ctx, try_aliases, try_subs)
    loaded_subs.update(try_subs)
    else_aliases = dict(try_aliases)
    else_subs = set(try_subs)
    _py_exec_module_aliases(
        stmt.orelse, importer_qn, path, ctx, else_aliases, else_subs
    )
    loaded_subs.update(else_subs)
    outgoing: list[dict[str, tuple[str, str]]] = []
    if not _branch_always_exits(stmt.body) and not _branch_always_exits(stmt.orelse):
        outgoing.append(else_aliases)
    handler_base = _join_alias_maps((aliases, try_aliases))
    for handler in stmt.handlers:
        h_aliases = {k: v for k, v in handler_base.items() if k != handler.name}
        h_subs = set(loaded_subs)
        _py_exec_module_aliases(handler.body, importer_qn, path, ctx, h_aliases, h_subs)
        loaded_subs.update(h_subs)
        if not _branch_always_exits(handler.body):
            outgoing.append(h_aliases)
    joined = _join_alias_maps(outgoing)
    aliases.clear()
    aliases.update(joined)
    if stmt.finalbody:
        _py_exec_module_aliases(
            stmt.finalbody, importer_qn, path, ctx, aliases, loaded_subs
        )


def _py_nested_global_names(stmts: Sequence[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for node in ast.walk(stmt):
                if isinstance(node, ast.Global):
                    names.update(node.names)
    return names


def _py_final_module_aliases(
    tree: ast.Module, importer_qn: str, path: str, ctx: _AnalyzerContext
) -> tuple[dict[str, tuple[str, str]], set[tuple[str, str]]]:
    """Module aliases valid inside functions/classes after module top-level runs."""
    aliases: dict[str, tuple[str, str]] = {}
    loaded_subs: set[tuple[str, str]] = set()
    _py_exec_module_aliases(tree.body, importer_qn, path, ctx, aliases, loaded_subs)
    for name in _py_nested_global_names(tree.body):
        aliases.pop(name, None)
    return aliases, loaded_subs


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

    def walk_block(self, stmts: Sequence[ast.stmt], state: _PyWalkState) -> None:
        for stmt in stmts:
            self._walk_stmt(stmt, state)

    def _walk_stmt(self, stmt: ast.stmt, state: _PyWalkState) -> None:
        if isinstance(stmt, ast.If):
            if (runtime_branch := _py_type_checking_runtime_branch(stmt)) is not None:
                self.walk_block(runtime_branch, state)
                return
            self._walk_expr(stmt.test, state)
            self._walk_branches((stmt.body, stmt.orelse), state)
            return
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            self._check_py_source_import(stmt, state.scope)
            new_aliases, new_subs = _py_stmt_module_aliases(
                stmt, self.importer_qn, self.path, self.ctx
            )
            for bound in _py_import_local_targets(stmt):
                state.aliases.pop(bound, None)
            state.aliases.update(new_aliases)
            state.loaded_subs.update(new_subs)
            return
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._walk_func(stmt, state)
            header_bound: set[str] = {stmt.name}
            _py_def_header_walrus(stmt, header_bound)
            for name in header_bound:
                state.aliases.pop(name, None)
            return
        if isinstance(stmt, ast.ClassDef):
            self._walk_class(stmt, state)
            header_bound = {stmt.name}
            _py_def_header_walrus(stmt, header_bound)
            for name in header_bound:
                state.aliases.pop(name, None)
            return
        if isinstance(stmt, (ast.Try, ast.TryStar)):
            self._walk_try(stmt, state)
            return
        self._walk_simple_or_loop_stmt(stmt, state)

    def _walk_branches(
        self, branches: Sequence[Sequence[ast.stmt]], state: _PyWalkState
    ) -> None:
        outgoing: list[dict[str, tuple[str, str]]] = []
        for branch in branches:
            branch_state = state._replace(
                aliases=dict(state.aliases),
                loaded_subs=set(state.loaded_subs),
            )
            self.walk_block(branch, branch_state)
            state.loaded_subs.update(branch_state.loaded_subs)
            if not _branch_always_exits(branch):
                outgoing.append(branch_state.aliases)
        joined = _join_alias_maps(outgoing)
        state.aliases.clear()
        state.aliases.update(joined)

    def _walk_try(self, stmt: ast.Try | ast.TryStar, state: _PyWalkState) -> None:
        try_state = state._replace(
            aliases=dict(state.aliases),
            loaded_subs=set(state.loaded_subs),
        )
        self.walk_block(stmt.body, try_state)
        state.loaded_subs.update(try_state.loaded_subs)
        else_state = state._replace(
            aliases=dict(try_state.aliases),
            loaded_subs=set(try_state.loaded_subs),
        )
        self.walk_block(stmt.orelse, else_state)
        state.loaded_subs.update(else_state.loaded_subs)
        outgoing: list[dict[str, tuple[str, str]]] = []
        if not _branch_always_exits(stmt.body) and not _branch_always_exits(
            stmt.orelse
        ):
            outgoing.append(else_state.aliases)
        handler_base = _join_alias_maps((state.aliases, try_state.aliases))
        for handler in stmt.handlers:
            if handler.type is not None:
                self._walk_expr(handler.type, state)
            h_aliases = {k: v for k, v in handler_base.items() if k != handler.name}
            h_state = state._replace(
                aliases=h_aliases,
                loaded_subs=set(state.loaded_subs),
            )
            self.walk_block(handler.body, h_state)
            state.loaded_subs.update(h_state.loaded_subs)
            if not _branch_always_exits(handler.body):
                outgoing.append(h_state.aliases)
        joined = _join_alias_maps(outgoing)
        state.aliases.clear()
        state.aliases.update(joined)
        if stmt.finalbody:
            self.walk_block(stmt.finalbody, state)

    def _walk_simple_or_loop_stmt(self, stmt: ast.stmt, state: _PyWalkState) -> None:
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            self._walk_expr(stmt.iter, state)
            for name in _py_target_names(stmt.target):
                state.aliases.pop(name, None)
            self._walk_branches((stmt.body, stmt.orelse), state)
            return
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                self._walk_expr(item.context_expr, state)
                if item.optional_vars is not None:
                    for name in _py_target_names(item.optional_vars):
                        state.aliases.pop(name, None)
            self.walk_block(stmt.body, state)
            return
        if isinstance(stmt, ast.Match):
            self._walk_match(stmt, state)
            return
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.stmt):
                self._walk_stmt(child, state)
            else:
                self._walk_expr(child, state)
        for name in _py_stmt_bound_names(stmt):
            state.aliases.pop(name, None)

    def _walk_match(self, stmt: ast.Match, state: _PyWalkState) -> None:
        self._walk_expr(stmt.subject, state)
        outgoing: list[dict[str, tuple[str, str]]] = []
        has_irrefutable = False
        for case in stmt.cases:
            pat_names = set(_py_pattern_names(case.pattern))
            case_state = state._replace(
                aliases={k: v for k, v in state.aliases.items() if k not in pat_names},
                loaded_subs=set(state.loaded_subs),
            )
            if case.guard is not None:
                self._walk_expr(case.guard, case_state)
            elif isinstance(case.pattern, ast.MatchAs) and case.pattern.pattern is None:
                has_irrefutable = True
            self.walk_block(case.body, case_state)
            state.loaded_subs.update(case_state.loaded_subs)
            if not _branch_always_exits(case.body):
                outgoing.append(case_state.aliases)
        if not has_irrefutable:
            outgoing.append(dict(state.aliases))
        joined = _join_alias_maps(outgoing)
        state.aliases.clear()
        state.aliases.update(joined)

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
        base_aliases = (
            self.fn_module_aliases if not state.in_function else state.aliases
        )
        base_subs = self.fn_loaded_subs if not state.in_function else state.loaded_subs
        fn_aliases = {k: v for k, v in base_aliases.items() if k not in fn_locals}
        child_scope = f"{state.scope}.{node.name}" if state.scope else node.name
        body_state = _PyWalkState(
            enclosing=state.enclosing | fn_locals,
            aliases=fn_aliases,
            loaded_subs=set(base_subs),
            dynamic=fn_dynamic,
            scope=child_scope,
            in_function=True,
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
        cls_state = _PyWalkState(
            enclosing=state.enclosing | class_locals,
            aliases=dict(state.aliases),
            loaded_subs=set(state.loaded_subs),
            dynamic=cls_dynamic,
            scope=child_scope,
            in_function=state.in_function,
        )
        method_lexical = _PyWalkState(
            enclosing=state.enclosing,
            aliases=state.aliases,
            loaded_subs=state.loaded_subs,
            dynamic=cls_dynamic,
            scope=child_scope,
            in_function=state.in_function,
        )
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._walk_func(stmt, method_lexical, header_state=cls_state)
                cls_state.aliases.pop(stmt.name, None)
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
            lam_state = state._replace(
                enclosing=state.enclosing | params,
                aliases={k: v for k, v in state.aliases.items() if k not in params},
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

    def _check_py_import_from(
        self, stmt: ast.ImportFrom, project_prefix: str, scope: str
    ) -> None:
        if stmt.level == 0 and stmt.module == "__future__":
            return
        if stmt.level == 0:
            if not stmt.module:
                return
            top = stmt.module.split(cs.SEPARATOR_DOT, 1)[0]
            if top not in self.ctx.first_party_py_tops:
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
            if self.ctx.py_namespace_dir_exists(base_qn):
                self._check_py_namespace_from_names(stmt, base_qn, scope)
                return
            if not _py_parent_has_dynamic_surface(self.ctx, base_qn):
                self._emit_missing_py_module_import(stmt, base_qn, scope)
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
            dynamic = True
            continue
        surface = ctx.py_surface(target_qn, target_path)
        if (
            surface.has_getattr
            or surface.has_unfollowed_star
            or surface.dunder_all_dynamic
        ):
            dynamic = True
        if surface.dunder_all is not None:
            extra.update(surface.dunder_all)
        elif not surface.dunder_all_dynamic:
            extra.update(n for n in surface.names if not n.startswith("_"))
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


def _collect_js_local_imports(
    ctx: _AnalyzerContext,
    path: str,
    stmt: Node,
    reexports: Mapping[tuple[int | None, int | None], tuple[str, str]],
) -> list[tuple[str, str, str]]:
    """Collect `(local_name, orig_name, target_path)` for `import` statements."""
    target = _resolve_js_star_target(ctx, path, stmt, reexports)
    if target is None:
        return []
    target_path = target[1]
    found: list[tuple[str, str, str]] = []
    for child in stmt.named_children:
        if child.type != cs.TS_IMPORT_CLAUSE:
            continue
        for part in child.named_children:
            if part.type == cs.TS_IDENTIFIER and (local := _node_text(part)):
                found.append((local, cs.JS_DEFAULT_EXPORT_NAME, target_path))
            elif part.type == cs.TS_NAMED_IMPORTS:
                for spec in part.named_children:
                    orig = _node_text(spec.child_by_field_name(cs.FIELD_NAME))
                    alias = _node_text(spec.child_by_field_name(cs.FIELD_ALIAS))
                    if orig:
                        found.append((alias or orig, orig, target_path))
    return found


class _JsExportDraft(NamedTuple):
    names: set[str]
    named_reexports: list[tuple[str, str, str]]
    namespace_exports: list[tuple[str, str]]
    local_exports: list[tuple[str, str]]


def _parse_js_direct_exports(
    ctx: _AnalyzerContext,
    path: str,
    text: str,
    language: cs.SupportedLanguage,
) -> _JsDirectExports:
    from .parsers.js_ts.commonjs_exports import is_commonjs_module

    root = _js_parse(text, language)
    if root is None or is_commonjs_module(root):
        return _JsDirectExports(frozenset(), True, ())
    draft = _JsExportDraft(set(), [], [], [])
    dynamic = False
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
        is_default = any(c.type == cs.JS_DEFAULT_EXPORT_NAME for c in stmt.children)
        if is_default:
            draft.names.add(cs.JS_DEFAULT_EXPORT_NAME)
        elif decl := stmt.child_by_field_name(cs.FIELD_DECLARATION):
            draft.names.update(_js_decl_names(decl))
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
    )


def _collect_js_direct_clauses(
    ctx: _AnalyzerContext,
    path: str,
    stmt: Node,
    reexports: Mapping[tuple[int | None, int | None], tuple[str, str]],
    draft: _JsExportDraft,
) -> tuple[bool, tuple[str, str] | None]:
    has_source = stmt.child_by_field_name(cs.FIELD_SOURCE) is not None
    reexport_target = (
        _resolve_js_star_target(ctx, path, stmt, reexports) if has_source else None
    )
    for child in stmt.named_children:
        if child.type == cs.TS_EXPORT_CLAUSE:
            if reexport_target is not None:
                _collect_js_named_reexports(
                    child, reexport_target[1], draft.named_reexports
                )
            else:
                _collect_js_local_export_specifiers(child, draft.local_exports)
        elif child.type == "namespace_export":
            for sub in child.named_children:
                if sub.type == cs.TS_IDENTIFIER and (exported := _node_text(sub)):
                    if reexport_target is not None:
                        draft.namespace_exports.append((exported, reexport_target[1]))
                    else:
                        draft.names.add(exported)
    if not _is_js_star_reexport(stmt):
        return False, None
    return (True, None) if reexport_target is None else (False, reexport_target)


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
    if target is not None and (
        ctx.source_override is None or ctx.file_exists(target[1])
    ):
        return target
    source = stmt.child_by_field_name(cs.FIELD_SOURCE)
    spec = _node_text(source).strip("\"'`")
    if not spec:
        return None
    rel_path = ctx.resolve_js_relative_path(path, spec)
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
        and (ctx.source_override is None or ctx.file_exists(b.module_path))
    }
    for stmt in root.named_children:
        if stmt.type != cs.TS_IMPORT_STATEMENT:
            continue
        source = stmt.child_by_field_name(cs.FIELD_SOURCE)
        spec = _node_text(source).strip("\"'`")
        if not spec.startswith("."):
            continue
        rel_path = ctx.resolve_js_relative_path(path, spec)
        if rel_path is None:
            continue
        target_mod = ctx.path_to_module.get(rel_path, "")
        for child in stmt.named_children:
            if child.type != cs.TS_IMPORT_CLAUSE:
                continue
            for part in child.named_children:
                if part.type == "namespace_import":
                    for sub in part.named_children:
                        if sub.type == cs.TS_IDENTIFIER and (alias := _node_text(sub)):
                            aliases.setdefault(alias, (target_mod, rel_path))
    return aliases


def _js_unresolved_relative_imports(
    root: Node, path: str, ctx: _AnalyzerContext
) -> list[_ScopedRef]:
    """Report broken relative JS/TS imports/re-exports that produced no graph edge."""
    if ctx.repo_root is None:
        return []
    resolved_positions = {
        (b.line, b.col)
        for b in ctx._bindings_by_path.get(path, ())
        if b.module_path
        and b.line is not None
        and b.col is not None
        and (ctx.source_override is None or ctx.file_exists(b.module_path))
    }
    found: list[_ScopedRef] = []
    for stmt in root.named_children:
        if stmt.type not in (cs.TS_IMPORT_STATEMENT, cs.TS_EXPORT_STATEMENT):
            continue
        source = stmt.child_by_field_name(cs.FIELD_SOURCE)
        if source is None:
            continue
        spec = _node_text(source).strip("\"'`")
        if not spec.startswith("."):
            continue
        if (stmt.start_point[0] + 1, stmt.start_point[1]) in resolved_positions:
            continue
        if ctx.resolve_js_relative_path(path, spec) is not None:
            continue
        found.extend(_js_missing_module_refs(stmt, path, spec))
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


def _js_imported_specifier_names(stmt: Node) -> Iterator[tuple[str, Node]]:
    for child in stmt.named_children:
        if child.type == cs.TS_IMPORT_CLAUSE:
            for part in child.named_children:
                if part.type == cs.TS_NAMED_IMPORTS:
                    for spec in part.named_children:
                        name_node = spec.child_by_field_name(cs.FIELD_NAME)
                        if name_node is not None and (name := _node_text(name_node)):
                            yield name, name_node
        elif child.type == cs.TS_EXPORT_CLAUSE:
            for spec in child.named_children:
                name_node = spec.child_by_field_name(cs.FIELD_NAME)
                if name_node is not None and (name := _node_text(name_node)):
                    yield name, name_node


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
        if not isinstance(node, ast.ImportFrom):
            continue
        base_qn = _resolve_py_import_from(
            importer_qn,
            node,
            project_prefix,
            is_package=is_package,
            ctx=before_ctx,
        )
        base_path = before_ctx.resolve_py_module_path(base_qn) if base_qn else None
        if base_qn is None or base_path is None:
            continue
        for alias in node.names:
            if alias.name == cs.IMPORTED_NAME_WILDCARD:
                continue
            found.append(
                _BaseImport(
                    importer=importer_qn,
                    importer_path=path,
                    module=base_qn,
                    module_path=base_path,
                    imported_name=alias.name,
                    line=node.lineno,
                    col=node.col_offset,
                )
            )
    return found


def _js_stmt_imported_names(stmt: Node) -> list[str]:
    names: list[str] = []
    for child in stmt.named_children:
        if child.type == cs.TS_IMPORT_CLAUSE:
            for part in child.named_children:
                if part.type == cs.TS_IDENTIFIER:
                    names.append(cs.JS_DEFAULT_EXPORT_NAME)
                elif part.type == cs.TS_NAMED_IMPORTS:
                    for spec in part.named_children:
                        if orig := _node_text(spec.child_by_field_name(cs.FIELD_NAME)):
                            names.append(orig)
        elif child.type == cs.TS_EXPORT_CLAUSE:
            for spec in child.named_children:
                if orig := _node_text(spec.child_by_field_name(cs.FIELD_NAME)):
                    names.append(orig)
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
        rel_target = (
            before_ctx.resolve_js_relative_path(path, spec)
            if spec.startswith(".")
            else None
        )
        for imported_name in _js_stmt_imported_names(stmt):
            if rel_target is not None:
                mod_qn = before_ctx.path_to_module.get(rel_target, "")
                mod_path = rel_target
            elif (mapped := by_line_name.get((line, imported_name))) is not None and (
                before_ctx.source_override is None or before_ctx.file_exists(mapped[1])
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
    after_by_path: dict[str, list[UnresolvedReference]] = {}
    for binding in after.bindings:
        if binding.importer_path not in after.paths or binding.importer_path in skipped:
            continue
        if not binding.module_path or not binding.imported_name:
            continue
        if binding.imported_name == cs.IMPORTED_NAME_WILDCARD:
            continue
        ref = _check_import_binding(binding, ctx)
        if ref is None:
            continue
        if base_source is None or before_ctx is None:
            count_key = (binding.importer_path, binding.module, binding.imported_name)
            if before_counts[count_key] > 0:
                before_counts[count_key] -= 1
                continue
        after_by_path.setdefault(binding.importer_path, []).append(ref)
    if base_source is None or before_ctx is None:
        return [ref for refs in after_by_path.values() for ref in refs]
    found: list[UnresolvedReference] = []
    for path, refs in after_by_path.items():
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


def _check_import_binding(
    binding: ImportBinding | _BaseImport, ctx: _AnalyzerContext
) -> UnresolvedReference | None:
    language = get_language_for_extension(Path(binding.importer_path).suffix)
    if language == cs.SupportedLanguage.PYTHON:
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
    if language in cs.JS_TS_LANGUAGES:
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
        if not after_refs:
            continue
        if base_source is not None and before_ctx is not None:
            old_raw = base_source(path)
            if old_raw is None:
                found.extend(ref for _scope, ref in after_refs)
            else:
                old_text = decode_source(old_raw, Path(path))
                before_refs = _analyze_file_refs(path, old_text, before_ctx)
                found.extend(
                    _subtract_by_correspondence(after_refs, before_refs, old_text, text)
                )
        elif path not in before_files:
            found.extend(ref for _scope, ref in after_refs)
        elif ranges := added_ranges.get(path):
            found.extend(
                ref
                for _scope, ref in after_refs
                if any(start <= ref["line"] <= end for start, end in ranges)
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
