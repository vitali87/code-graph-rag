"""First-party unresolved references introduced by an edit (issue #3250).

Reports three classes of broken references added in touched files:
1. Named imports from a first-party module that does not define or export the
   name (`from a import gone`, TS `import { gone } from "./w"`).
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
from difflib import get_close_matches
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol, TypedDict

from tree_sitter import Node

from . import constants as cs
from .language_spec import get_language_for_extension
from .parser_loader import load_parsers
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


class _JsModuleSurface(NamedTuple):
    """All names (values and TS types) a JS/TS module exports, plus dynamism."""

    names: frozenset[str]
    dynamic: bool


class _PyModuleSurface(NamedTuple):
    """Exported/bound names of a Python module, plus dynamism flags."""

    names: frozenset[str]
    has_getattr: bool
    has_unfollowed_star: bool


class _AnalyzerContext:
    """Shared caches across one delta's unresolved-reference pass."""

    __slots__ = (
        "after",
        "still",
        "repo_root",
        "module_paths",
        "path_to_module",
        "_py_asts",
        "_py_surfaces",
        "_js_surfaces",
        "_bindings_by_path",
    )

    def __init__(
        self,
        after: Snapshot,
        still: _BindingOracle,
        repo_root: Path | None,
    ) -> None:
        self.after = after
        self.still = still
        self.repo_root = repo_root
        module_paths = dict(after.module_paths)
        for mod_qn, mod_path in after.modules:
            if mod_qn and mod_path:
                module_paths.setdefault(mod_qn, mod_path)
        for binding in after.bindings:
            if binding.module and binding.module_path:
                module_paths.setdefault(binding.module, binding.module_path)
            if binding.importer and binding.importer_path:
                module_paths.setdefault(binding.importer, binding.importer_path)
        self.module_paths = module_paths
        self.path_to_module = {p: qn for qn, p in module_paths.items() if p}
        self._py_asts: dict[str, ast.Module | None] = {}
        self._py_surfaces: dict[str, _PyModuleSurface] = {}
        self._js_surfaces: dict[str, _JsModuleSurface] = {}
        by_path: dict[str, list[ImportBinding]] = {}
        for binding in after.bindings:
            by_path.setdefault(binding.importer_path, []).append(binding)
        self._bindings_by_path = by_path

    def read_text(self, path: str) -> str | None:
        if self.repo_root is None:
            return None
        file_path = self.repo_root / path
        if not file_path.is_file():
            return None
        try:
            return decode_source(file_path.read_bytes(), file_path)
        except OSError:
            return None

    def py_submodule_path(self, pkg_qn: str, pkg_path: str, name: str) -> str | None:
        sub_qn = f"{pkg_qn}{cs.SEPARATOR_DOT}{name}"
        if sub_qn in self.module_paths:
            return self.module_paths[sub_qn]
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
            if candidate.is_file():
                return candidate.relative_to(self.repo_root).as_posix()
        subdir = pkg_dir / name
        if subdir.is_dir():
            return subdir.relative_to(self.repo_root).as_posix()
        return None

    def resolve_js_relative_path(self, importer_path: str, spec: str) -> str | None:
        if self.repo_root is None or not spec.startswith("."):
            return None
        base = (self.repo_root / importer_path).parent / spec
        rel_candidates = _js_relative_candidates(base)
        for candidate in rel_candidates:
            if candidate.is_file():
                try:
                    return (
                        candidate.resolve()
                        .relative_to(self.repo_root.resolve())
                        .as_posix()
                    )
                except ValueError:
                    return None
        return None

    def py_ast(self, path: str) -> ast.Module | None:
        if path in self._py_asts:
            return self._py_asts[path]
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
        own, imported, star_targets = _py_module_names(tree)
        has_getattr = _PY_MODULE_GETATTR in own
        all_names = set(own) | set(imported)
        # Include any direct submodules of this package so suggestions help.
        all_names.update(self._py_package_submodules(module_qn, path))
        has_unfollowed_star = bool(star_targets)
        surface = _PyModuleSurface(
            frozenset(all_names), has_getattr, has_unfollowed_star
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

    def js_surface(
        self,
        module_qn: str,
        path: str,
        seen: frozenset[str] = frozenset(),
    ) -> _JsModuleSurface:
        if path in self._js_surfaces:
            return self._js_surfaces[path]
        if path in seen:
            return _JsModuleSurface(frozenset(), False)
        seen = seen | {path}
        language = get_language_for_extension(Path(path).suffix)
        text = self.read_text(path)
        if language is None or text is None:
            return _JsModuleSurface(frozenset(), True)
        surface = _parse_js_exports(self, module_qn, path, text, language, seen)
        self._js_surfaces[path] = surface
        return surface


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
        stack.extend(node.body)
        stack.extend(node.orelse)
        return
    for item in node.items:
        if item.optional_vars is not None:
            own.update(_py_target_names(item.optional_vars))
    stack.extend(node.body)


def _py_record_control_bindings(
    node: ast.AST, own: set[str], stack: list[ast.AST]
) -> None:
    if isinstance(node, (ast.If, ast.While)):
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
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _PY_DYNAMIC_CALLS
        ):
            return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _py_module_aliases(
    tree: ast.Module,
    importer_qn: str,
    path: str,
    ctx: _AnalyzerContext,
) -> dict[str, tuple[str, str]]:
    """Map local alias -> (target_module_qn, target_path) for first-party modules."""
    imported_targets = ctx.after.imports.get(importer_qn, frozenset())
    project_prefix = importer_qn.split(cs.SEPARATOR_DOT, 1)[0]
    is_package = Path(path).name in cs.PY_PACKAGE_INIT_FILES
    aliases: dict[str, tuple[str, str]] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                local = alias.asname or alias.name.split(".", 1)[0]
                target_name = alias.name if alias.asname else local
                candidate = f"{project_prefix}{cs.SEPARATOR_DOT}{target_name}"
                if candidate in ctx.module_paths and candidate in imported_targets:
                    aliases[local] = (candidate, ctx.module_paths[candidate])
        elif isinstance(stmt, ast.ImportFrom):
            base_qn = _resolve_py_import_from(
                importer_qn, stmt, project_prefix, is_package=is_package
            )
            if base_qn is None:
                continue
            for alias in stmt.names:
                if alias.name == cs.IMPORTED_NAME_WILDCARD:
                    continue
                local = alias.asname or alias.name
                sub_qn = f"{base_qn}{cs.SEPARATOR_DOT}{alias.name}"
                base_path = ctx.module_paths.get(base_qn)
                sub_path = (
                    ctx.py_submodule_path(base_qn, base_path, alias.name)
                    if base_path
                    else ctx.module_paths.get(sub_qn)
                )
                if sub_path and Path(sub_path).suffix in (".py", ".pyi"):
                    aliases[local] = (sub_qn, sub_path)
    return aliases


def _resolve_py_import_from(
    importer_qn: str,
    stmt: ast.ImportFrom,
    project_prefix: str,
    *,
    is_package: bool = False,
) -> str | None:
    if stmt.level == 0:
        if not stmt.module:
            return None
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


class _PyFileWalker:
    """Walks one Python AST checking module-attribute and bare-name calls."""

    __slots__ = (
        "path",
        "ctx",
        "module_aliases",
        "module_names",
        "module_dynamic",
        "findings",
    )

    def __init__(
        self,
        path: str,
        ctx: _AnalyzerContext,
        module_aliases: dict[str, tuple[str, str]],
        module_names: frozenset[str],
        module_dynamic: bool,
    ) -> None:
        self.path = path
        self.ctx = ctx
        self.module_aliases = module_aliases
        self.module_names = module_names
        self.module_dynamic = module_dynamic
        self.findings: list[UnresolvedReference] = []

    def walk_block(
        self,
        stmts: Sequence[ast.stmt],
        enclosing: frozenset[str],
        local_shadow: frozenset[str],
        dynamic: bool,
    ) -> None:
        for stmt in stmts:
            self._walk_stmt(stmt, enclosing, local_shadow, dynamic)

    def _walk_stmt(
        self,
        stmt: ast.stmt,
        enclosing: frozenset[str],
        local_shadow: frozenset[str],
        dynamic: bool,
    ) -> None:
        if isinstance(stmt, ast.If) and _py_is_type_checking(stmt.test):
            # Only runtime-executed branches are checked for unknown calls.
            self.walk_block(stmt.orelse, enclosing, local_shadow, dynamic)
            return
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._walk_func(stmt, enclosing, local_shadow, dynamic)
            return
        if isinstance(stmt, ast.ClassDef):
            self._walk_class(stmt, enclosing, local_shadow, dynamic)
            return
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.stmt):
                self._walk_stmt(child, enclosing, local_shadow, dynamic)
            else:
                self._walk_expr(child, enclosing, local_shadow, dynamic)

    def _walk_func(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        enclosing: frozenset[str],
        local_shadow: frozenset[str],
        dynamic: bool,
        class_body: frozenset[str] = frozenset(),
    ) -> None:
        # Decorators, defaults and annotations run in the surrounding scope
        # (including class body when `node` is a method).
        header_scope = enclosing | class_body
        for dec in node.decorator_list:
            self._walk_expr(dec, header_scope, local_shadow, dynamic)
        for default in (*node.args.defaults, *(d for d in node.args.kw_defaults if d)):
            self._walk_expr(default, header_scope, local_shadow, dynamic)
        own, imported, stars = _py_collect_bindings(node.body)
        fn_locals = _py_param_names(node.args) | own | imported
        fn_dynamic = dynamic or bool(stars) or _py_scope_has_dynamic(node.body)
        self.walk_block(
            node.body,
            enclosing | fn_locals,
            local_shadow | fn_locals,
            fn_dynamic,
        )

    def _walk_class(
        self,
        node: ast.ClassDef,
        enclosing: frozenset[str],
        local_shadow: frozenset[str],
        dynamic: bool,
    ) -> None:
        for dec in node.decorator_list:
            self._walk_expr(dec, enclosing, local_shadow, dynamic)
        for base in node.bases:
            self._walk_expr(base, enclosing, local_shadow, dynamic)
        for kw in node.keywords:
            self._walk_expr(kw.value, enclosing, local_shadow, dynamic)
        own, imported, stars = _py_collect_bindings(node.body)
        class_locals = frozenset(own | imported)
        cls_dynamic = dynamic or bool(stars) or _py_scope_has_dynamic(node.body)
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Methods do NOT see class attributes as bare names.
                self._walk_func(
                    stmt, enclosing, local_shadow, cls_dynamic, class_body=class_locals
                )
            else:
                self._walk_stmt(
                    stmt,
                    enclosing | class_locals,
                    local_shadow | class_locals,
                    cls_dynamic,
                )

    def _walk_expr(
        self,
        node: ast.AST,
        enclosing: frozenset[str],
        local_shadow: frozenset[str],
        dynamic: bool,
    ) -> None:
        if isinstance(node, ast.Lambda):
            params = _py_param_names(node.args)
            for default in (
                *node.args.defaults,
                *(d for d in node.args.kw_defaults if d),
            ):
                self._walk_expr(default, enclosing, local_shadow, dynamic)
            self._walk_expr(
                node.body, enclosing | params, local_shadow | params, dynamic
            )
            return
        if isinstance(
            node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
            self._walk_comp(node, enclosing, local_shadow, dynamic)
            return
        if isinstance(node, ast.Call):
            self._check_call(node, enclosing, local_shadow, dynamic)
        for child in ast.iter_child_nodes(node):
            self._walk_expr(child, enclosing, local_shadow, dynamic)

    def _walk_comp(
        self,
        node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
        enclosing: frozenset[str],
        local_shadow: frozenset[str],
        dynamic: bool,
    ) -> None:
        comp_locals: set[str] = set()
        for gen in node.generators:
            self._walk_expr(
                gen.iter, enclosing | comp_locals, local_shadow | comp_locals, dynamic
            )
            comp_locals.update(_py_target_names(gen.target))
            for cond in gen.ifs:
                self._walk_expr(
                    cond, enclosing | comp_locals, local_shadow | comp_locals, dynamic
                )
        scope = enclosing | comp_locals
        shadow = local_shadow | comp_locals
        if isinstance(node, ast.DictComp):
            self._walk_expr(node.key, scope, shadow, dynamic)
            self._walk_expr(node.value, scope, shadow, dynamic)
        else:
            self._walk_expr(node.elt, scope, shadow, dynamic)

    def _check_call(
        self,
        call: ast.Call,
        enclosing: frozenset[str],
        local_shadow: frozenset[str],
        dynamic: bool,
    ) -> None:
        if isinstance(call.func, ast.Name):
            name = call.func.id
            if name not in enclosing and name not in _PY_BUILTINS:
                self.findings.append(
                    UnresolvedReference(
                        path=self.path,
                        line=call.lineno,
                        col=call.col_offset,
                        kind=cs.UnresolvedRefKind.UNKNOWN_NAME,
                        name=name,
                        target=None,
                        finding=not dynamic,
                        suggestion=_suggest(name, enclosing),
                    )
                )
            return
        if isinstance(call.func, ast.Attribute) and isinstance(
            call.func.value, ast.Name
        ):
            alias = call.func.value.id
            attr = call.func.attr
            if (
                alias in local_shadow
                or alias not in self.module_aliases
                or attr in _PY_MODULE_DUNDERS
            ):
                return
            target_mod, target_path = self.module_aliases[alias]
            if self.ctx.py_submodule_path(target_mod, target_path, attr) is not None:
                return
            surface = self.ctx.py_surface(target_mod, target_path)
            if surface.has_getattr:
                return
            if self.ctx.still.binds(target_mod, target_path, attr, for_callers=False):
                return
            self.findings.append(
                UnresolvedReference(
                    path=self.path,
                    line=call.lineno,
                    col=call.col_offset,
                    kind=cs.UnresolvedRefKind.MISSING_ATTRIBUTE,
                    name=f"{alias}.{attr}",
                    target=target_mod,
                    finding=not surface.has_unfollowed_star,
                    suggestion=_suggest(attr, surface.names),
                )
            )


def _analyze_python_source(
    path: str, text: str, ctx: _AnalyzerContext
) -> list[UnresolvedReference]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    own, imported, stars = _py_module_names(tree)
    importer_qn = ctx.path_to_module.get(path, "")
    module_aliases = (
        _py_module_aliases(tree, importer_qn, path, ctx) if importer_qn else {}
    )
    star_names, dynamic_star = _resolve_py_stars(stars, importer_qn, path, ctx)
    visible = own | imported | star_names
    dynamic = dynamic_star or _py_scope_has_dynamic(tree.body)
    walker = _PyFileWalker(path, ctx, module_aliases, visible, dynamic)
    walker.walk_block(tree.body, visible, frozenset(), dynamic)
    return walker.findings


def _resolve_py_stars(
    stars: list[tuple[str | None, int]],
    importer_qn: str,
    path: str,
    ctx: _AnalyzerContext,
) -> tuple[frozenset[str], bool]:
    if not stars:
        return frozenset(), False
    project_prefix = importer_qn.split(cs.SEPARATOR_DOT, 1)[0] if importer_qn else ""
    is_package = Path(path).name in cs.PY_PACKAGE_INIT_FILES
    extra: set[str] = set()
    dynamic = False
    for mod, level in stars:
        stmt = ast.ImportFrom(module=mod, names=[], level=level)
        target_qn = (
            _resolve_py_import_from(
                importer_qn, stmt, project_prefix, is_package=is_package
            )
            if importer_qn
            else None
        )
        target_path = ctx.module_paths.get(target_qn) if target_qn else None
        if target_qn is None or target_path is None:
            dynamic = True
            continue
        surface = ctx.py_surface(target_qn, target_path)
        if surface.has_getattr or surface.has_unfollowed_star:
            dynamic = True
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
    ".mts",
    ".cts",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
)


def _js_relative_candidates(base: Path) -> list[Path]:
    candidates: list[Path] = []
    if base.suffix:
        candidates.append(base)
        # TypeScript ESM lets `.ts` files import siblings as `./foo.js`.
        if base.suffix in (".js", ".mjs", ".cjs"):
            ts_ext = base.suffix.replace("j", "t")
            candidates.append(base.with_suffix(ts_ext))
            if base.suffix == ".js":
                candidates.append(base.with_suffix(".tsx"))
    else:
        candidates.extend(base.with_suffix(ext) for ext in _JS_RESOLVE_EXTS)
    candidates.extend(base / f"index{ext}" for ext in _JS_RESOLVE_EXTS)
    return candidates


def _parse_js_exports(
    ctx: _AnalyzerContext,
    module_qn: str,
    path: str,
    text: str,
    language: cs.SupportedLanguage,
    seen: frozenset[str],
) -> _JsModuleSurface:
    from .parsers.js_ts.commonjs_exports import is_commonjs_module

    root = _js_parse(text, language)
    if root is None:
        return _JsModuleSurface(frozenset(), True)
    if is_commonjs_module(root):
        return _JsModuleSurface(frozenset(), True)
    names: set[str] = set()
    dynamic = False
    reexports = {
        (b.line, b.col): (b.module, b.module_path)
        for b in ctx._bindings_by_path.get(path, ())
        if b.module_path
    }
    for stmt in root.children:
        if stmt.type != cs.TS_EXPORT_STATEMENT:
            continue
        if any(c.type == cs.JS_DEFAULT_EXPORT_NAME for c in stmt.children):
            names.add(cs.JS_DEFAULT_EXPORT_NAME)
        if decl := stmt.child_by_field_name(cs.FIELD_DECLARATION):
            names.update(_js_decl_names(decl))
        dynamic = (
            _collect_js_export_clauses(ctx, path, stmt, reexports, names, seen)
            or dynamic
        )
    return _JsModuleSurface(frozenset(names), dynamic)


def _collect_js_export_clauses(
    ctx: _AnalyzerContext,
    path: str,
    stmt: Node,
    reexports: Mapping[tuple[int | None, int | None], tuple[str, str]],
    names: set[str],
    seen: frozenset[str],
) -> bool:
    for child in stmt.named_children:
        if child.type == cs.TS_EXPORT_CLAUSE:
            _collect_js_export_specifiers(child, names)
        elif child.type == "namespace_export":
            names.update(
                exported
                for sub in child.named_children
                if sub.type == cs.TS_IDENTIFIER and (exported := _node_text(sub))
            )
    if not _is_js_star_reexport(stmt):
        return False
    target = _resolve_js_star_target(ctx, path, stmt, reexports)
    if target is None:
        return True
    sub = ctx.js_surface(target[0], target[1], seen)
    names.update(n for n in sub.names if n != cs.JS_DEFAULT_EXPORT_NAME)
    return sub.dynamic


def _collect_js_export_specifiers(clause: Node, names: set[str]) -> None:
    for spec in clause.named_children:
        alias = _node_text(spec.child_by_field_name(cs.FIELD_ALIAS))
        orig = _node_text(spec.child_by_field_name(cs.FIELD_NAME))
        if exported := alias or orig:
            names.add(exported)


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
    if target is not None:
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


def _js_param_names(func_node: Node) -> set[str]:
    names: set[str] = set()
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is not None:
        for child in params.named_children:
            names.update(_js_pattern_names(child))
    single = func_node.child_by_field_name("parameter")
    if single is not None:
        names.update(_js_pattern_names(single))
    if func_node.type in ("function_expression", "generator_function"):
        if fn_name := _node_text(func_node.child_by_field_name(cs.FIELD_NAME)):
            names.add(fn_name)
    return names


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
        self.findings: list[UnresolvedReference] = []

    def walk(
        self,
        node: Node,
        visible: frozenset[str],
        local_shadow: frozenset[str],
        dynamic: bool,
    ) -> None:
        if node.type == "with_statement":
            dynamic = True
        elif node.type in _JS_FUNCTION_TYPES:
            params = _js_param_names(node)
            body = node.child_by_field_name(cs.FIELD_BODY)
            body_names = _js_scope_bindings(body) if body is not None else set()
            added = params | body_names
            if body is not None:
                self.walk(body, visible | added, local_shadow | added, dynamic)
            return
        elif node.type == "statement_block":
            added = _js_scope_bindings(node)
            visible = visible | added
            local_shadow = local_shadow | added
        elif node.type == "catch_clause":
            param = _js_pattern_names(node.child_by_field_name("parameter"))
            added = set(param)
            visible = visible | added
            local_shadow = local_shadow | added
        elif node.type in ("for_statement", "for_in_statement"):
            added = self._for_bindings(node)
            visible = visible | added
            local_shadow = local_shadow | added
        elif node.type == cs.TS_CALL_EXPRESSION:
            if self._check_call(node, visible, local_shadow, dynamic):
                dynamic = True
        for child in node.named_children:
            self.walk(child, visible, local_shadow, dynamic)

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
    ) -> bool:
        func = call.child_by_field_name(cs.FIELD_FUNCTION)
        if func is None:
            return False
        if func.type == cs.TS_IDENTIFIER:
            name = _node_text(func)
            if name == "eval":
                return True
            if name and name not in visible and name not in _JS_GLOBALS:
                self.findings.append(
                    UnresolvedReference(
                        path=self.path,
                        line=call.start_point[0] + 1,
                        col=call.start_point[1],
                        kind=cs.UnresolvedRefKind.UNKNOWN_NAME,
                        name=name,
                        target=None,
                        finding=not dynamic,
                        suggestion=_suggest(name, visible),
                    )
                )
            return False
        if func.type == "member_expression":
            obj = func.child_by_field_name("object")
            prop = func.child_by_field_name("property")
            if obj is None or prop is None or obj.type != cs.TS_IDENTIFIER:
                return False
            alias = _node_text(obj)
            attr = _node_text(prop)
            if (
                not alias
                or not attr
                or alias in local_shadow
                or alias not in self.ns_aliases
            ):
                return False
            target_mod, target_path = self.ns_aliases[alias]
            surface = self.ctx.js_surface(target_mod, target_path)
            if surface.dynamic or attr in surface.names:
                return False
            self.findings.append(
                UnresolvedReference(
                    path=self.path,
                    line=call.start_point[0] + 1,
                    col=call.start_point[1],
                    kind=cs.UnresolvedRefKind.MISSING_ATTRIBUTE,
                    name=f"{alias}.{attr}",
                    target=target_mod,
                    finding=True,
                    suggestion=_suggest(attr, surface.names),
                )
            )
        return False


def _analyze_js_ts_source(
    path: str, text: str, language: cs.SupportedLanguage, ctx: _AnalyzerContext
) -> list[UnresolvedReference]:
    root = _js_parse(text, language)
    if root is None:
        return []
    ns_aliases = {
        b.bound: (b.module, b.module_path)
        for b in ctx._bindings_by_path.get(path, ())
        if b.imported_name == cs.IMPORTED_NAME_WILDCARD and b.bound and b.module_path
    }
    top_names = frozenset(_js_scope_bindings(root))
    walker = _JsFileWalker(path, ctx, ns_aliases)
    for child in root.named_children:
        walker.walk(child, top_names, frozenset(), False)
    return walker.findings


# --- Orchestration & before/after diffing -------------------------------------


def _missing_import_refs(
    before: Snapshot, after: Snapshot, ctx: _AnalyzerContext
) -> list[UnresolvedReference]:
    before_keys = {
        (b.importer_path, b.module, b.imported_name) for b in before.bindings
    }
    found: list[UnresolvedReference] = []
    for binding in after.bindings:
        if binding.importer_path not in after.paths:
            continue
        if (
            binding.importer_path,
            binding.module,
            binding.imported_name,
        ) in before_keys:
            continue
        if not binding.module_path or not binding.imported_name:
            continue
        if binding.imported_name == cs.IMPORTED_NAME_WILDCARD:
            continue
        ref = _check_import_binding(binding, ctx)
        if ref is not None:
            found.append(ref)
    return found


def _is_py_submodule_import(binding: ImportBinding, ctx: _AnalyzerContext) -> bool:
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
            node, binding, project_prefix, is_package=is_package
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
    binding: ImportBinding,
    project_prefix: str,
    *,
    is_package: bool,
) -> bool:
    if isinstance(node, ast.Import):
        return any(
            alias.name == binding.imported_name
            or alias.name.endswith(f".{binding.imported_name}")
            for alias in node.names
        )
    base_qn = _resolve_py_import_from(
        binding.importer, node, project_prefix, is_package=is_package
    )
    if base_qn is None:
        return False
    if f"{base_qn}{cs.SEPARATOR_DOT}{binding.imported_name}" != binding.module:
        return False
    return any(alias.name == binding.imported_name for alias in node.names)


def _check_import_binding(
    binding: ImportBinding, ctx: _AnalyzerContext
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


def _analyze_file_calls(
    path: str, text: str, ctx: _AnalyzerContext
) -> list[UnresolvedReference]:
    language = get_language_for_extension(Path(path).suffix)
    if language == cs.SupportedLanguage.PYTHON:
        return _analyze_python_source(path, text, ctx)
    if language in cs.JS_TS_LANGUAGES:
        return _analyze_js_ts_source(path, text, language, ctx)
    return []


def _subtract_preexisting(
    after_refs: list[UnresolvedReference], before_refs: list[UnresolvedReference]
) -> list[UnresolvedReference]:
    preexisting = Counter((r["kind"], r["name"], r["target"]) for r in before_refs)
    introduced: list[UnresolvedReference] = []
    for ref in after_refs:
        key = (ref["kind"], ref["name"], ref["target"])
        if preexisting[key] > 0:
            preexisting[key] -= 1
            continue
        introduced.append(ref)
    return introduced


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
) -> list[UnresolvedReference]:
    """Unresolved first-party imports, module attributes and calls introduced
    by the edit (issue #3250)."""
    ctx = _AnalyzerContext(after, still, repo_root)
    found = _missing_import_refs(before, after, ctx)
    if repo_root is None:
        return _dedup_sort(found)
    before_files = {d.path for d in before.definitions.values()} | {
        b.importer_path for b in before.bindings
    }
    added_ranges = _added_line_ranges(after, symbols)
    for path in sorted(after.paths):
        text = ctx.read_text(path)
        if text is None:
            continue
        after_calls = _analyze_file_calls(path, text, ctx)
        if not after_calls:
            continue
        if base_source is not None:
            old_raw = base_source(path)
            if old_raw is None:
                found.extend(after_calls)
            else:
                old_text = decode_source(old_raw, Path(path))
                found.extend(
                    _subtract_preexisting(
                        after_calls, _analyze_file_calls(path, old_text, ctx)
                    )
                )
        elif path not in before_files:
            found.extend(after_calls)
        elif ranges := added_ranges.get(path):
            found.extend(
                r
                for r in after_calls
                if any(start <= r["line"] <= end for start, end in ranges)
            )
    return _dedup_sort(found)


def _dedup_sort(refs: list[UnresolvedReference]) -> list[UnresolvedReference]:
    unique = {
        (r["path"], r["line"], r["col"], r["kind"], r["name"], r["target"]): r
        for r in refs
    }
    return sorted(
        unique.values(),
        key=lambda r: (r["path"], r["line"], r["col"], r["kind"], r["name"]),
    )
