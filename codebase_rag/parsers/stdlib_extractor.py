import ast
import json
import os
import subprocess
import sys
import sysconfig
import tempfile
import time
import types
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

from loguru import logger

from .. import constants as cs
from .. import logs as ls
from ..types_defs import FunctionRegistryTrieProtocol


def _collect_stmt_exports(stmts: list[ast.stmt], names: set[str]) -> None:
    for node in stmts:
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                names.add(node.name)
            case ast.Assign():
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        names.add(target.id)
                        if target.id == cs.PY_DUNDER_ALL and isinstance(
                            node.value, (ast.List, ast.Tuple, ast.Set)
                        ):
                            names.update(
                                el.value
                                for el in node.value.elts
                                if isinstance(el, ast.Constant)
                                and isinstance(el.value, str)
                            )
            case ast.AnnAssign(target=ast.Name(id=target_name)):
                names.add(target_name)
            case ast.AugAssign(
                target=ast.Name(id=target_name),
                value=ast.List(elts=elts) | ast.Tuple(elts=elts) | ast.Set(elts=elts),
            ) if target_name == cs.PY_DUNDER_ALL:
                names.update(
                    el.value
                    for el in elts
                    if isinstance(el, ast.Constant) and isinstance(el.value, str)
                )
            case ast.ImportFrom():
                for alias in node.names:
                    if alias.name != cs.PY_WILDCARD_IMPORT:
                        names.add(alias.asname or alias.name)
            case ast.If():
                _collect_stmt_exports(node.body, names)
                _collect_stmt_exports(node.orelse, names)
            case ast.Try():
                _collect_stmt_exports(node.body, names)
                for handler in node.handlers:
                    _collect_stmt_exports(handler.body, names)
                _collect_stmt_exports(node.orelse, names)


@lru_cache(maxsize=256)
def _py_stdlib_source_info(
    module_name: str,
) -> tuple[frozenset[str], frozenset[str]] | None:
    stdlib_path = sysconfig.get_paths().get(cs.PY_SYSCONFIG_STDLIB_KEY)
    if not stdlib_path:
        return None
    stdlib_dir = Path(stdlib_path)
    pkg_dir = stdlib_dir / module_name
    init_file = pkg_dir / cs.PKG_INIT_PY
    mod_file = stdlib_dir / f"{module_name}{cs.EXT_PY}"
    src = (
        init_file if init_file.is_file() else (mod_file if mod_file.is_file() else None)
    )
    if src is None:
        return None

    submodules: set[str] = set()
    if pkg_dir.is_dir():
        try:
            for child in pkg_dir.iterdir():
                if child.suffix == cs.EXT_PY and child.name != cs.PKG_INIT_PY:
                    submodules.add(child.stem)
                elif child.is_dir() and (child / cs.PKG_INIT_PY).is_file():
                    submodules.add(child.name)
        except OSError:
            pass

    names: set[str] = set()
    try:
        tree = ast.parse(src.read_text(encoding=cs.ENCODING_UTF8))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return frozenset(), frozenset(submodules)

    _collect_stmt_exports(tree.body, names)
    return frozenset(names - submodules), frozenset(submodules)


def _python_module_has_entity(module_name: str, entity_name: str) -> bool:
    # Static classification only: never call `importlib.import_module` on
    # names extracted from an untrusted repository.
    if module_name not in sys.stdlib_module_names:
        return False
    if (module_name, entity_name) in cs.PY_STDLIB_SUBMODULE_ATTRS:
        return False

    info = _py_stdlib_source_info(module_name)
    if info is not None:
        names, submodules = info
        if entity_name in submodules:
            return False
        if entity_name in names:
            return True
        if loaded := sys.modules.get(module_name):
            # Covers star-imports from C builtins (e.g. `os` importing `posix`)
            # without executing any new import.
            if hasattr(loaded, entity_name):
                return not isinstance(getattr(loaded, entity_name), types.ModuleType)
        return False

    if loaded := sys.modules.get(module_name):
        if hasattr(loaded, entity_name):
            return not isinstance(getattr(loaded, entity_name), types.ModuleType)
        return False

    # C-extension / builtin stdlib modules are leaf modules with no submodules.
    return entity_name.isidentifier() and not entity_name.startswith(cs.CHAR_UNDERSCORE)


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
            and module_name not in sys.stdlib_module_names
        ):
            return self._python_unimportable_entity_path(parts, full_qualified_name)

        if _python_module_has_entity(module_name, entity_name):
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
