import ast
import importlib.machinery
import importlib.util
import json
import os
import site
import subprocess
import sys
import sysconfig
import tempfile
import time
import types
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

from loguru import logger

from .. import constants as cs
from .. import logs as ls
from ..types_defs import FunctionRegistryTrieProtocol
from ..utils.path_utils import is_enterable_dir, is_regular_file

_EXT_SUFFIXES = tuple(importlib.machinery.EXTENSION_SUFFIXES)
_STUB_PACKAGE_SUFFIX = "-stubs"
_PYCACHE_DIR = "__pycache__"


@dataclass(slots=True)
class _SourceExports:
    submodules: frozenset[str]
    names: set[str] = field(default_factory=set)
    all_names: set[str] = field(default_factory=set)
    has_dunder_all: bool = False
    wildcards: list[tuple[int, str | None]] = field(default_factory=list)


def _extract_sequence_literals(
    expr: ast.List | ast.Tuple | ast.Set,
) -> set[str] | None:
    found = {
        el.value
        for el in expr.elts
        if isinstance(el, ast.Constant) and isinstance(el.value, str)
    }
    if len(found) == len(expr.elts):
        return found
    return found or None


def _extract_string_literals(
    expr: ast.expr, var_strings: dict[str, set[str]]
) -> set[str] | None:
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return _extract_sequence_literals(expr)
    if isinstance(expr, ast.Name):
        return set(var_strings[expr.id]) if expr.id in var_strings else None
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left = _extract_string_literals(expr.left, var_strings)
        right = _extract_string_literals(expr.right, var_strings)
        if left is None and right is None:
            return None
        return (left or set()) | (right or set())
    return None


def _update_dunder_all(exports: _SourceExports, extra: set[str] | None) -> None:
    if extra is None:
        exports.has_dunder_all = False
    else:
        exports.has_dunder_all = True
        exports.all_names.update(extra)


def _collect_assign_exports(
    node: ast.Assign,
    exports: _SourceExports,
    var_strings: dict[str, set[str]],
) -> None:
    literals = _extract_string_literals(node.value, var_strings)
    for target in node.targets:
        if not isinstance(target, ast.Name):
            continue
        exports.names.add(target.id)
        if literals is not None:
            var_strings[target.id] = set(literals)
        if target.id == cs.PY_DUNDER_ALL:
            _update_dunder_all(exports, literals)


def _collect_all_method_call(
    node: ast.Expr,
    exports: _SourceExports,
    var_strings: dict[str, set[str]],
) -> None:
    call = node.value
    if (
        not isinstance(call, ast.Call)
        or not isinstance(call.func, ast.Attribute)
        or not isinstance(call.func.value, ast.Name)
        or call.func.value.id != cs.PY_DUNDER_ALL
        or len(call.args) != 1
    ):
        return
    if call.func.attr == "extend":
        _update_dunder_all(exports, _extract_string_literals(call.args[0], var_strings))
    elif call.func.attr == "append":
        arg = call.args[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            exports.has_dunder_all = True
            exports.all_names.add(arg.value)
        else:
            exports.has_dunder_all = False


def _collect_import_from_exports(
    node: ast.ImportFrom,
    exports: _SourceExports,
) -> None:
    for alias in node.names:
        if alias.name == cs.PY_WILDCARD_IMPORT:
            exports.wildcards.append((node.level, node.module))
            continue
        bound = alias.asname or alias.name
        # `from . import submod` imports a sibling submodule; keep it classified
        # as a submodule. `from .main import main` explicitly binds a symbol
        # even when a submodule file of the same name exists (e.g. unittest.main).
        if node.module is not None or bound not in exports.submodules:
            exports.names.add(bound)


def _collect_stmt_exports(
    stmts: list[ast.stmt],
    exports: _SourceExports,
    var_strings: dict[str, set[str]],
) -> None:
    for node in stmts:
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                exports.names.add(node.name)
            case ast.Assign():
                _collect_assign_exports(node, exports, var_strings)
            case ast.AnnAssign(target=ast.Name(id=target_name)):
                exports.names.add(target_name)
            case ast.AugAssign(target=ast.Name(id=target_name)) if (
                target_name == cs.PY_DUNDER_ALL
            ):
                _update_dunder_all(
                    exports, _extract_string_literals(node.value, var_strings)
                )
            case ast.Expr():
                _collect_all_method_call(node, exports, var_strings)
            case ast.ImportFrom():
                _collect_import_from_exports(node, exports)
            case ast.If():
                _collect_stmt_exports(node.body, exports, var_strings)
                _collect_stmt_exports(node.orelse, exports, var_strings)
            case ast.Try():
                _collect_stmt_exports(node.body, exports, var_strings)
                for handler in node.handlers:
                    _collect_stmt_exports(handler.body, exports, var_strings)
                _collect_stmt_exports(node.orelse, exports, var_strings)


def _resolve_wildcard_target(
    current_parts: tuple[str, ...],
    is_pkg: bool,
    level: int,
    mod: str | None,
) -> tuple[str, ...] | None:
    if level == 0:
        return tuple(mod.split(cs.SEPARATOR_DOT)) if mod else None
    anchor = current_parts if is_pkg else current_parts[:-1]
    climb = level - 1
    if climb > len(anchor):
        return None
    base = anchor[: len(anchor) - climb]
    extra = tuple(mod.split(cs.SEPARATOR_DOT)) if mod else ()
    resolved = base + extra
    return resolved or None


@lru_cache(maxsize=1)
def _stdlib_roots() -> tuple[Path, ...]:
    stdlib_path = sysconfig.get_paths().get(cs.PY_SYSCONFIG_STDLIB_KEY)
    if not stdlib_path:
        return ()
    root = Path(stdlib_path)
    return (root,) if is_enterable_dir(root) else ()


@lru_cache(maxsize=1)
def _stdlib_dynload_dirs() -> tuple[str, ...]:
    paths = sysconfig.get_paths()
    candidates: list[Path] = []
    for key in (cs.PY_SYSCONFIG_STDLIB_KEY, cs.PY_SYSCONFIG_PLATSTDLIB_KEY):
        if val := paths.get(key):
            candidates.append(Path(val) / cs.PY_LIB_DYNLOAD_DIR)
    candidates.append(Path(sys.base_prefix) / cs.PY_WINDOWS_DLLS_DIR)
    if destshared := sysconfig.get_config_var(cs.PY_SYSCONFIG_DESTSHARED_VAR):
        candidates.append(Path(destshared))
    return tuple(dict.fromkeys(str(p) for p in candidates if is_enterable_dir(p)))


@lru_cache(maxsize=128)
def _stdlib_c_extension_exports(mod_name: str) -> frozenset[str]:
    """Read exports from a CPython builtin or lib-dynload stdlib C extension.

    Never searches `sys.path`, `cwd`, `repo_path`, or `site-packages`, and
    never loads `.py` files, so untrusted repository code cannot execute.
    """
    if mod_name not in sys.stdlib_module_names:
        return frozenset()
    spec = importlib.machinery.BuiltinImporter.find_spec(mod_name)
    if spec is None:
        spec = importlib.machinery.PathFinder.find_spec(
            mod_name, list(_stdlib_dynload_dirs())
        )
    if spec is None or not (
        spec.loader is importlib.machinery.BuiltinImporter
        or isinstance(spec.loader, importlib.machinery.ExtensionFileLoader)
    ):
        return frozenset()
    loaded = sys.modules.get(mod_name)
    if loaded is not None and (
        getattr(loaded, "__file__", None) == spec.origin
        or spec.loader is importlib.machinery.BuiltinImporter
    ):
        mod = loaded
    else:
        try:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        except Exception:
            return frozenset()
    return frozenset(
        k for k, v in vars(mod).items() if not isinstance(v, types.ModuleType)
    )


def _candidate_site_paths() -> list[str]:
    paths = sysconfig.get_paths()
    raw = [
        val
        for key in (cs.PY_SYSCONFIG_PURELIB_KEY, cs.PY_SYSCONFIG_PLATLIB_KEY)
        if (val := paths.get(key))
    ]
    try:
        raw.extend(site.getsitepackages())
    except AttributeError:
        pass
    if site.ENABLE_USER_SITE:
        try:
            if user_site := site.getusersitepackages():
                raw.append(user_site)
        except AttributeError:
            pass
    return raw


def _installed_package_roots() -> tuple[Path, ...]:
    """Trusted installed `site-packages` directories only (never `sys.path` or repo)."""
    seen: list[Path] = []
    seen_keys: set[str] = set()
    for entry in _candidate_site_paths():
        p = Path(entry)
        try:
            resolved = p.resolve()
        except OSError:
            continue
        key = str(resolved)
        if key not in seen_keys and is_enterable_dir(resolved):
            seen_keys.add(key)
            seen.append(resolved)
    return tuple(seen)


def _has_extension_module(directory: Path, stem: str) -> bool:
    return any(
        is_regular_file(directory / f"{stem}{suffix}") for suffix in _EXT_SUFFIXES
    )


def _find_stub_sources(
    roots: tuple[Path, ...], mod_parts: tuple[str, ...]
) -> list[Path]:
    """Locate PEP 561 ``<pkg>-stubs`` ``.pyi`` files for ``mod_parts``."""
    stub_parts = (f"{mod_parts[0]}{_STUB_PACKAGE_SUFFIX}", *mod_parts[1:])
    found: list[Path] = []
    for root in roots:
        stub_dir = root.joinpath(*stub_parts)
        init_pyi = stub_dir / cs.PY_PKG_INIT_PYI
        if is_regular_file(init_pyi):
            found.append(init_pyi)
            continue
        if len(stub_parts) > 1:
            mod_pyi = (
                root.joinpath(*stub_parts[:-1]) / f"{stub_parts[-1]}{cs.PY_EXT_PYI}"
            )
            if is_regular_file(mod_pyi):
                found.append(mod_pyi)
    return found


def _is_package_dir(path: Path) -> bool:
    return is_enterable_dir(path) and (
        is_regular_file(path / cs.PKG_INIT_PY)
        or is_regular_file(path / cs.PY_PKG_INIT_PYI)
    )


def _is_module_file(path: Path) -> bool:
    return (
        path.suffix in (cs.EXT_PY, cs.PY_EXT_PYI) or path.name.endswith(_EXT_SUFFIXES)
    ) and is_regular_file(path)


def _is_namespace_subpackage_dir(directory: Path) -> bool:
    if not directory.name.isidentifier() or directory.name == _PYCACHE_DIR:
        return False
    try:
        return any(
            _is_module_file(entry) or _is_package_dir(entry)
            for entry in directory.iterdir()
        )
    except OSError:
        return False


def _submodule_name(child: Path) -> str | None:
    name = child.name
    if name in (cs.PKG_INIT_PY, cs.PY_PKG_INIT_PYI):
        return None
    if child.suffix in (cs.EXT_PY, cs.PY_EXT_PYI) and is_regular_file(child):
        return child.stem
    if name.endswith(_EXT_SUFFIXES) and is_regular_file(child):
        return name.split(cs.SEPARATOR_DOT, 1)[0]
    if _is_package_dir(child) or (
        is_enterable_dir(child) and _is_namespace_subpackage_dir(child)
    ):
        return name
    return None


def _list_submodules(pkg_dir: Path) -> frozenset[str]:
    try:
        entries = list(pkg_dir.iterdir())
    except OSError:
        return frozenset()
    return frozenset(sub for child in entries if (sub := _submodule_name(child)))


def _find_module_sources(
    roots: tuple[Path, ...], mod_parts: tuple[str, ...]
) -> tuple[list[Path], Path | None, bool]:
    """Return `(source_files, pkg_dir, exists_as_module)` for `mod_parts` in `roots`."""
    stubs = _find_stub_sources(roots, mod_parts)
    for root in roots:
        pkg_dir = root.joinpath(*mod_parts)
        pkg_inits = [
            f
            for f in (pkg_dir / cs.PKG_INIT_PY, pkg_dir / cs.PY_PKG_INIT_PYI)
            if is_regular_file(f)
        ]
        if pkg_inits:
            return [*pkg_inits, *stubs], pkg_dir, True
        parent = root.joinpath(*mod_parts[:-1]) if len(mod_parts) > 1 else root
        stem = mod_parts[-1]
        mod_files = [
            f
            for f in (parent / f"{stem}{cs.EXT_PY}", parent / f"{stem}{cs.PY_EXT_PYI}")
            if is_regular_file(f)
        ]
        if mod_files:
            return [*mod_files, *stubs], None, True
        if _has_extension_module(parent, stem):
            return stubs, None, True
    return [], None, False


def _collect_class_public_methods(node: ast.ClassDef) -> set[str]:
    return {
        item.name
        for item in node.body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not item.name.startswith(cs.CHAR_UNDERSCORE)
    }


def _collect_stdlib_extra_exports(
    roots: tuple[Path, ...], mod_parts: tuple[str, ...]
) -> set[str]:
    """Static AST fallback for stdlib modules that synthesize globals dynamically."""
    if mod_parts != (cs.PY_MULTIPROCESSING_MOD,):
        return set()
    extras: set[str] = set()
    for root in roots:
        ctx_file = root / cs.PY_MULTIPROCESSING_MOD / cs.PY_MULTIPROCESSING_CONTEXT_FILE
        if not is_regular_file(ctx_file):
            continue
        try:
            tree = ast.parse(ctx_file.read_text(encoding=cs.ENCODING_UTF8))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in tree.body:
            if (
                isinstance(node, ast.ClassDef)
                and node.name in cs.PY_MULTIPROCESSING_CONTEXT_CLASSES
            ):
                extras.update(_collect_class_public_methods(node))
    return extras


def _parse_source_exports(src: Path, exports: _SourceExports) -> None:
    try:
        tree = ast.parse(src.read_text(encoding=cs.ENCODING_UTF8))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return
    _collect_stmt_exports(tree.body, exports, {})


def _expand_wildcards(
    roots: tuple[Path, ...],
    mod_parts: tuple[str, ...],
    is_pkg: bool,
    wildcards: list[tuple[int, str | None]],
    *,
    allow_stdlib_c_ext: bool,
    depth: int,
    active_path: frozenset[tuple[str, ...]],
) -> set[str]:
    expanded: set[str] = set()
    for level, mod in wildcards:
        target = _resolve_wildcard_target(mod_parts, is_pkg, level, mod)
        if target is None:
            continue
        _, w_exports, _, _ = _collect_module_exports_recursive(
            roots,
            target,
            allow_stdlib_c_ext=allow_stdlib_c_ext,
            depth=depth + 1,
            active_path=active_path,
        )
        expanded.update(w_exports)
    return expanded


def _collect_module_exports_recursive(
    roots: tuple[Path, ...],
    mod_parts: tuple[str, ...],
    *,
    allow_stdlib_c_ext: bool,
    depth: int,
    active_path: frozenset[tuple[str, ...]],
) -> tuple[set[str], set[str], frozenset[str], bool]:
    if mod_parts in active_path:
        return set(), set(), frozenset(), False
    next_active = active_path | {mod_parts}

    sources, pkg_dir, exists = _find_module_sources(roots, mod_parts)
    if not exists:
        c_exports = (
            _stdlib_c_extension_exports(mod_parts[0])
            if allow_stdlib_c_ext and len(mod_parts) == 1
            else frozenset()
        )
        public_c = {n for n in c_exports if not n.startswith(cs.CHAR_UNDERSCORE)}
        return (set(c_exports), public_c, frozenset(), bool(c_exports))

    submodules = _list_submodules(pkg_dir) if pkg_dir is not None else frozenset()
    exports = _SourceExports(submodules=submodules)
    for src in sources:
        _parse_source_exports(src, exports)

    if allow_stdlib_c_ext:
        exports.names.update(_collect_stdlib_extra_exports(roots, mod_parts))

    if depth < cs.PY_WILDCARD_MAX_DEPTH and exports.wildcards:
        exports.names.update(
            _expand_wildcards(
                roots,
                mod_parts,
                pkg_dir is not None,
                exports.wildcards,
                allow_stdlib_c_ext=allow_stdlib_c_ext,
                depth=depth,
                active_path=next_active,
            )
        )

    # Names listed only in `__all__` (e.g. `xml/__init__.py` listing `etree`)
    # may name subpackages rather than leaf entities; keep them in wildcard
    # exports, and only add non-submodule `__all__` entries to `names`.
    # Explicit bindings (e.g. `from .main import main` in `unittest`) stay in
    # `names` even when a same-named submodule exists.
    exports.names.update(exports.all_names - submodules)

    # Python `from mod import *` copies `__all__` when statically defined
    # (including an explicit empty `__all__ = []`), otherwise public bindings.
    wildcard_exports = (
        exports.all_names
        if (exports.has_dunder_all or exports.all_names)
        else {n for n in exports.names if not n.startswith(cs.CHAR_UNDERSCORE)}
    )
    return exports.names, wildcard_exports, submodules, True


@lru_cache(maxsize=512)
def _static_module_info(
    roots: tuple[Path, ...],
    mod_parts: tuple[str, ...],
    allow_stdlib_c_ext: bool,
) -> tuple[frozenset[str], frozenset[str]] | None:
    names, _, submodules, exists = _collect_module_exports_recursive(
        roots,
        mod_parts,
        allow_stdlib_c_ext=allow_stdlib_c_ext,
        depth=0,
        active_path=frozenset(),
    )
    if not exists:
        return None
    return frozenset(names), submodules


def _is_known_installed_root(module_name: str) -> bool:
    if not module_name.isidentifier():
        return False
    if module_name in sys.stdlib_module_names:
        return True
    roots = _installed_package_roots()
    _, _, exists = _find_module_sources(roots, (module_name,))
    return exists or any(is_enterable_dir(root / module_name) for root in roots)


def _stdlib_module_has_entity(module_parts: tuple[str, ...], entity_name: str) -> bool:
    info = _static_module_info(_stdlib_roots(), module_parts, True)
    if info is not None:
        return entity_name in info[0]
    if len(module_parts) != 1:
        return False
    c_exports = _stdlib_c_extension_exports(module_parts[0])
    if c_exports:
        return entity_name in c_exports
    return entity_name.isidentifier() and not entity_name.startswith(cs.CHAR_UNDERSCORE)


def _python_module_has_entity(module_parts: tuple[str, ...], entity_name: str) -> bool:
    # Static classification only: never call `importlib.import_module` on
    # names extracted from an untrusted repository or third-party package.
    top = module_parts[0]
    if len(module_parts) == 1 and (top, entity_name) in cs.PY_STDLIB_SUBMODULE_ATTRS:
        return False
    if top in sys.stdlib_module_names:
        return _stdlib_module_has_entity(module_parts, entity_name)
    info = _static_module_info(_installed_package_roots(), module_parts, False)
    return info is not None and entity_name in info[0]


class StdlibCacheStats(TypedDict):
    cache_entries: int
    cache_languages: list[str]
    total_cached_results: int
    external_tools_checked: dict[str, bool]


_STDLIB_CACHE: dict[str, dict[str, str]] = {}
_CACHE_TTL = cs.IMPORT_CACHE_TTL
_CACHE_TIMESTAMPS: dict[str, float] = {}

_EXTERNAL_TOOLS: dict[str, bool] = {}


def _is_tool_available(tool_name: str) -> bool:
    if tool_name in _EXTERNAL_TOOLS:
        return _EXTERNAL_TOOLS[tool_name]

    try:
        subprocess.run(
            [tool_name, cs.TOOL_VERSION_FLAG],
            check=False,
            capture_output=True,
            timeout=2,
            cwd=tempfile.gettempdir(),
        )
        _EXTERNAL_TOOLS[tool_name] = True
        return True
    except (
        FileNotFoundError,
        subprocess.TimeoutExpired,
        subprocess.CalledProcessError,
    ):
        _EXTERNAL_TOOLS[tool_name] = False
        logger.debug(ls.IMP_TOOL_NOT_AVAILABLE, tool=tool_name)
        return False


def _get_cached_stdlib_result(language: str, full_qualified_name: str) -> str | None:
    cache_key = f"{language}:{full_qualified_name}"

    if cache_key not in _STDLIB_CACHE:
        return None

    if (
        cache_key in _CACHE_TIMESTAMPS
        and time.time() - _CACHE_TIMESTAMPS[cache_key] > _CACHE_TTL
    ):
        del _STDLIB_CACHE[cache_key]
        del _CACHE_TIMESTAMPS[cache_key]
        return None

    return _STDLIB_CACHE[cache_key].get(full_qualified_name)


def _cache_stdlib_result(language: str, full_qualified_name: str, result: str) -> None:
    cache_key = f"{language}:{full_qualified_name}"
    _STDLIB_CACHE.setdefault(cache_key, {})[full_qualified_name] = result
    _CACHE_TIMESTAMPS[cache_key] = time.time()


def load_persistent_cache() -> None:
    try:
        cache_file = Path.home() / cs.IMPORT_CACHE_DIR / cs.IMPORT_CACHE_FILE
        if cache_file.exists():
            with cache_file.open() as f:
                data = json.load(f)
                _STDLIB_CACHE.update(data.get(cs.IMPORT_CACHE_KEY, {}))
                _CACHE_TIMESTAMPS.update(data.get(cs.IMPORT_TIMESTAMPS_KEY, {}))
            logger.debug(ls.IMP_CACHE_LOADED, path=cache_file)
    except (json.JSONDecodeError, OSError) as e:
        logger.debug(ls.IMP_CACHE_LOAD_ERROR, error=e)


def save_persistent_cache() -> None:
    try:
        cache_dir = Path.home() / cs.IMPORT_CACHE_DIR
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / cs.IMPORT_CACHE_FILE

        with cache_file.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    cs.IMPORT_CACHE_KEY: _STDLIB_CACHE,
                    cs.IMPORT_TIMESTAMPS_KEY: _CACHE_TIMESTAMPS,
                },
                f,
                indent=2,
            )
        logger.debug(ls.IMP_CACHE_SAVED, path=cache_file)
    except OSError as e:
        logger.debug(ls.IMP_CACHE_SAVE_ERROR, error=e)


def flush_stdlib_cache() -> None:
    save_persistent_cache()


def clear_stdlib_cache() -> None:
    _STDLIB_CACHE.clear()
    _CACHE_TIMESTAMPS.clear()
    try:
        cache_file = Path.home() / cs.IMPORT_CACHE_DIR / cs.IMPORT_CACHE_FILE
        if cache_file.exists():
            cache_file.unlink()
            logger.debug(ls.IMP_CACHE_CLEARED)
    except OSError as e:
        logger.debug(ls.IMP_CACHE_CLEAR_ERROR, error=e)


def get_stdlib_cache_stats() -> StdlibCacheStats:
    return StdlibCacheStats(
        cache_entries=len(_STDLIB_CACHE),
        cache_languages=list(_STDLIB_CACHE.keys()),
        total_cached_results=sum(
            len(lang_cache) for lang_cache in _STDLIB_CACHE.values()
        ),
        external_tools_checked=_EXTERNAL_TOOLS.copy(),
    )


class StdlibExtractor:
    __slots__ = ("function_registry", "repo_path", "project_name")

    def __init__(
        self,
        function_registry: FunctionRegistryTrieProtocol | None = None,
        repo_path: Path | None = None,
        project_name: str | None = None,
    ) -> None:
        self.function_registry = function_registry
        self.repo_path = repo_path
        self.project_name = project_name

    def extract_module_path(
        self,
        full_qualified_name: str,
        language: cs.SupportedLanguage = cs.SupportedLanguage.PYTHON,
    ) -> str:
        if self.function_registry and full_qualified_name in self.function_registry:
            entity_type = self.function_registry[full_qualified_name]
            if entity_type in (cs.ENTITY_CLASS, cs.ENTITY_FUNCTION, cs.ENTITY_METHOD):
                parts = full_qualified_name.rsplit(cs.SEPARATOR_DOT, 1)
                if len(parts) == 2:
                    return parts[0]

        match language:
            case cs.SupportedLanguage.PYTHON:
                return self._extract_python_stdlib_path(full_qualified_name)
            case (
                cs.SupportedLanguage.JS
                | cs.SupportedLanguage.TS
                | cs.SupportedLanguage.TSX
            ):
                return self._extract_js_stdlib_path(full_qualified_name)
            case cs.SupportedLanguage.GO:
                return self._extract_go_stdlib_path(full_qualified_name)
            case cs.SupportedLanguage.RUST:
                return self._extract_rust_stdlib_path(full_qualified_name)
            # C shares the include grammar: the same CPP-only arm that hid a
            # `.c` file's includes upstream (issue #1654) would send its system
            # includes through the generic extractor here instead.
            case cs.SupportedLanguage.CPP | cs.SupportedLanguage.C:
                return self._extract_cpp_stdlib_path(full_qualified_name)
            case cs.SupportedLanguage.JAVA:
                return self._extract_java_stdlib_path(full_qualified_name)
            case cs.SupportedLanguage.CSHARP:
                return self._extract_csharp_stdlib_path(full_qualified_name)
            case cs.SupportedLanguage.LUA:
                return self._extract_lua_stdlib_path(full_qualified_name)
            case cs.SupportedLanguage.JULIA | cs.SupportedLanguage.LEAN:
                # The path is the module path AS WRITTEN: no trailing class
                # segment to strip (the generic heuristic would collapse
                # `Pkg.SomeModule` onto `Pkg`, and Lean's
                # `Mathlib.Data.Nat.Basic` onto `Mathlib.Data.Nat`).
                return full_qualified_name
            case _:
                return self._extract_generic_stdlib_path(full_qualified_name)

    def _extract_python_stdlib_path(self, full_qualified_name: str) -> str:
        parts = full_qualified_name.split(cs.SEPARATOR_DOT)
        if len(parts) >= 3:
            return self._resolve_python_entity_module_path(parts, full_qualified_name)

        cached_result = _get_cached_stdlib_result(
            cs.SupportedLanguage.PYTHON, full_qualified_name
        )
        if cached_result is not None:
            return cached_result

        if len(parts) >= 2:
            return self._resolve_python_entity_module_path(parts, full_qualified_name)
        return full_qualified_name

    def _resolve_python_entity_module_path(
        self, parts: list[str], full_qualified_name: str
    ) -> str:
        module_name = parts[0]
        entity_name = parts[-1]

        if (
            len(parts) >= 3
            and self.repo_path
            and self.project_name
            and not _is_known_installed_root(module_name)
        ):
            return self._python_unimportable_entity_path(parts, full_qualified_name)

        if _python_module_has_entity(tuple(parts[:-1]), entity_name):
            module_path = cs.SEPARATOR_DOT.join(parts[:-1])
            _cache_stdlib_result(
                cs.SupportedLanguage.PYTHON, full_qualified_name, module_path
            )
            return module_path

        result = (
            cs.SEPARATOR_DOT.join(parts[:-1])
            if entity_name[:1].isupper()
            else full_qualified_name
        )
        _cache_stdlib_result(cs.SupportedLanguage.PYTHON, full_qualified_name, result)
        return result

    def _python_unimportable_entity_path(
        self, parts: list[str], full_qualified_name: str
    ) -> str:
        # A module this interpreter cannot import: a registered entity or any
        # other name resolves to its parent module, unless it is a project
        # module file or package in its own right.
        module_path = cs.SEPARATOR_DOT.join(parts[:-1])
        registered = bool(
            self.function_registry and full_qualified_name in self.function_registry
        )
        if (
            not registered
            and parts[0] == self.project_name
            and self._is_project_python_module(parts[1:])
        ):
            return full_qualified_name
        _cache_stdlib_result(
            cs.SupportedLanguage.PYTHON, full_qualified_name, module_path
        )
        return module_path

    def _is_project_python_module(self, relative_parts: list[str]) -> bool:
        if self.repo_path is None:
            return False
        module_file = (
            self.repo_path / Path(*relative_parts[:-1]) / f"{relative_parts[-1]}.py"
        )
        module_init = self.repo_path / Path(*relative_parts) / "__init__.py"
        # `os.path.exists`, never `Path.exists`: on Python 3.12 and 3.13 the
        # latter raised PermissionError for a module inside a folder cgr may
        # not enter, which ended the run (#3750). Such a module is absent.
        return os.path.exists(module_file) or os.path.exists(module_init)

    def _extract_js_stdlib_path(self, full_qualified_name: str) -> str:
        cached_result = _get_cached_stdlib_result(
            cs.SupportedLanguage.JS, full_qualified_name
        )
        if cached_result is not None:
            return cached_result

        parts = full_qualified_name.split(cs.SEPARATOR_DOT)
        if len(parts) >= 2:
            return self._resolve_js_entity_module_path(parts, full_qualified_name)
        return full_qualified_name

    def _resolve_js_entity_module_path(
        self, parts: list[str], full_qualified_name: str
    ) -> str:
        # Static resolution only: never spawn `node -e require(...)` against
        # an untrusted repository's identifiers or working directory.
        result = cs.SEPARATOR_DOT.join(parts[:-1])
        _cache_stdlib_result(cs.SupportedLanguage.JS, full_qualified_name, result)
        return result

    def _extract_go_stdlib_path(self, full_qualified_name: str) -> str:
        if cached := _get_cached_stdlib_result(
            cs.SupportedLanguage.GO, full_qualified_name
        ):
            return cached

        parts = full_qualified_name.split(cs.SEPARATOR_SLASH)
        if len(parts) >= 2 and parts[-1][:1].isupper():
            # Exported Go identifiers are capitalized; never spawn `go list` or
            # `go run` inside an untrusted repository's module context.
            result = cs.SEPARATOR_SLASH.join(parts[:-1])
            _cache_stdlib_result(cs.SupportedLanguage.GO, full_qualified_name, result)
            return result

        _cache_stdlib_result(
            cs.SupportedLanguage.GO, full_qualified_name, full_qualified_name
        )
        return full_qualified_name

    def _extract_rust_stdlib_path(self, full_qualified_name: str) -> str:
        if cached := _get_cached_stdlib_result(
            cs.SupportedLanguage.RUST, full_qualified_name
        ):
            return cached

        parts = full_qualified_name.split(cs.SEPARATOR_DOUBLE_COLON)
        if len(parts) >= 2:
            entity_name = parts[-1]

            if (
                entity_name[:1].isupper()
                or entity_name.isupper()
                or (cs.CHAR_UNDERSCORE not in entity_name and entity_name.islower())
            ):
                result = cs.SEPARATOR_DOUBLE_COLON.join(parts[:-1])
                _cache_stdlib_result(
                    cs.SupportedLanguage.RUST, full_qualified_name, result
                )
                return result

        _cache_stdlib_result(
            cs.SupportedLanguage.RUST, full_qualified_name, full_qualified_name
        )
        return full_qualified_name

    def _extract_cpp_stdlib_path(self, full_qualified_name: str) -> str:
        if cached := _get_cached_stdlib_result(
            cs.SupportedLanguage.CPP, full_qualified_name
        ):
            return cached

        parts = full_qualified_name.split(cs.SEPARATOR_DOUBLE_COLON)
        if len(parts) >= 2:
            namespace = parts[0]
            if namespace == cs.CPP_STD_NAMESPACE:
                entity_name = parts[-1]
                if (
                    entity_name[:1].isupper()
                    or entity_name.startswith(cs.CPP_PREFIX_IS)
                    or entity_name.startswith(cs.CPP_PREFIX_HAS)
                    or entity_name in cs.CPP_STDLIB_ENTITIES
                ):
                    result = cs.SEPARATOR_DOUBLE_COLON.join(parts[:-1])
                    _cache_stdlib_result(
                        cs.SupportedLanguage.CPP, full_qualified_name, result
                    )
                    return result

        _cache_stdlib_result(
            cs.SupportedLanguage.CPP, full_qualified_name, full_qualified_name
        )
        return full_qualified_name

    def _extract_java_stdlib_path(self, full_qualified_name: str) -> str:
        cached_result = _get_cached_stdlib_result(
            cs.SupportedLanguage.JAVA, full_qualified_name
        )
        if cached_result is not None:
            return cached_result

        parts = full_qualified_name.split(cs.SEPARATOR_DOT)
        if len(parts) >= 2:
            entity_name = parts[-1]
            is_class_entity = (
                entity_name[:1].isupper()
                or entity_name.endswith(cs.JAVA_SUFFIX_EXCEPTION)
                or entity_name.endswith(cs.JAVA_SUFFIX_ERROR)
                or entity_name.endswith(cs.JAVA_SUFFIX_INTERFACE)
                or entity_name.endswith(cs.JAVA_SUFFIX_BUILDER)
                or entity_name in cs.JAVA_STDLIB_CLASSES
            )

            if full_qualified_name.startswith(cs.JAVA_STDLIB_PREFIXES):
                result = (
                    cs.SEPARATOR_DOT.join(parts[:-1])
                    if is_class_entity
                    else full_qualified_name
                )
                _cache_stdlib_result(
                    cs.SupportedLanguage.JAVA, full_qualified_name, result
                )
                return result

            if is_class_entity:
                result = cs.SEPARATOR_DOT.join(parts[:-1])
                _cache_stdlib_result(
                    cs.SupportedLanguage.JAVA, full_qualified_name, result
                )
                return result

        _cache_stdlib_result(
            cs.SupportedLanguage.JAVA, full_qualified_name, full_qualified_name
        )
        return full_qualified_name

    def _extract_csharp_stdlib_path(self, full_qualified_name: str) -> str:
        cached_result = _get_cached_stdlib_result(
            cs.SupportedLanguage.CSHARP, full_qualified_name
        )
        if cached_result is not None:
            return cached_result

        parts = full_qualified_name.split(cs.SEPARATOR_DOT)
        result = full_qualified_name
        # Fold ONLY a KNOWN stdlib type into its namespace path
        # (`System.Collections.Generic.List` -> `System.Collections.Generic`).
        # C# namespaces are PascalCase like types, so a case heuristic cannot tell
        # them apart and would misfold a namespace leaf (`Microsoft.Extensions.Logging`,
        # `System.Text.Json`); folding only a recognized type never does. Gated to a
        # stdlib prefix so a first-party type sharing a BCL name is untouched. Exact
        # disambiguation needs a symbol table (Roslyn).
        if (
            len(parts) >= 2
            and parts[-1] in cs.CSHARP_STDLIB_CLASSES
            and full_qualified_name.startswith(cs.CSHARP_STDLIB_PREFIXES)
        ):
            result = cs.SEPARATOR_DOT.join(parts[:-1])

        _cache_stdlib_result(cs.SupportedLanguage.CSHARP, full_qualified_name, result)
        return result

    def _extract_lua_stdlib_path(self, full_qualified_name: str) -> str:
        if cached := _get_cached_stdlib_result(
            cs.SupportedLanguage.LUA, full_qualified_name
        ):
            return cached

        parts = full_qualified_name.split(cs.SEPARATOR_DOT)
        if len(parts) >= 2:
            module_name = parts[0]
            entity_name = parts[-1]
            # Static stdlib lookup only: never spawn `lua -e require(...)`
            # where cwd-relative package.path executes repository code.
            members = cs.LUA_STDLIB_MEMBERS.get(module_name)
            if (
                (members is not None and entity_name in members)
                or entity_name[:1].isupper()
                or entity_name in cs.LUA_STDLIB_MODULES
            ):
                result = cs.SEPARATOR_DOT.join(parts[:-1])
                _cache_stdlib_result(
                    cs.SupportedLanguage.LUA, full_qualified_name, result
                )
                return result

        _cache_stdlib_result(
            cs.SupportedLanguage.LUA, full_qualified_name, full_qualified_name
        )
        return full_qualified_name

    def _extract_generic_stdlib_path(self, full_qualified_name: str) -> str:
        parts = full_qualified_name.split(cs.SEPARATOR_DOT)
        if len(parts) >= 2:
            entity_name = parts[-1]
            if entity_name[:1].isupper():
                return cs.SEPARATOR_DOT.join(parts[:-1])

        return full_qualified_name
