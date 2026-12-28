import importlib
import importlib.machinery
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Mapping
from copy import deepcopy
from pathlib import Path

from loguru import logger
from tree_sitter import Language, Parser, Query

from . import constants as cs
from . import logs as ls
from .crate_grammars import (
    bounded_scanner_loader,
    engine_languages,
    highlights_query,
    language_loader,
)
from .language_spec import LANGUAGE_SPECS, LanguageSpec
from .query_predicates import compile_query
from .source_checkout import source_checkout_root
from .types_defs import LanguageImport, LanguageLoader, LanguageQueries


def _package_dir() -> Path:
    return Path(__file__).resolve().parent


def _submodule_path(lang_name: str) -> Path | None:
    # The grammars `cgr language add-grammar` registers, in cgr's own checkout,
    # and never under the cwd: an MCP client starts cgr inside the repo it
    # indexes, so a cwd-relative grammars/ there would have its setup.py run
    # and its binding imported. An installed cgr has no such fallback.
    root = source_checkout_root(_package_dir())
    if root is None:
        return None
    return root / "grammars" / f"{cs.TREE_SITTER_PREFIX}{lang_name}"


def _bindings_path(submodule_path: Path) -> Path:
    return submodule_path / "bindings" / cs.SupportedLanguage.PYTHON


def _try_load_from_submodule(lang_name: cs.SupportedLanguage) -> LanguageLoader:
    submodule_path = _submodule_path(lang_name)
    if submodule_path is None:
        return None
    bindings_path = _bindings_path(submodule_path)
    if not bindings_path.exists():
        return None
    try:
        if not _build_submodule(lang_name, submodule_path):
            return None
    except Exception as e:
        logger.debug(ls.SUBMODULE_LOAD_FAILED, lang=lang_name, error=e)
        return None
    return _import_submodule(lang_name, bindings_path)


def _build_submodule(lang_name: str, submodule_path: Path) -> bool:
    """Build the submodule's binding in place; False when the build fails."""
    if not (submodule_path / cs.SETUP_PY).exists():
        return True
    logger.debug("Building Python bindings for {lang}...", lang=lang_name)
    result = subprocess.run(
        [sys.executable, cs.SETUP_PY, "build_ext", "--inplace"],
        check=False,
        cwd=str(submodule_path),
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
    )
    if result.returncode != 0:
        logger.debug(
            ls.BUILD_FAILED,
            lang=lang_name,
            stdout=result.stdout,
            stderr=result.stderr,
        )
        return False
    logger.debug(ls.BUILD_SUCCESS, lang=lang_name)
    return True


def _import_submodule(lang_name: str, bindings_path: Path) -> LanguageLoader:
    """The language loader the submodule's built binding exports, or None."""
    python_bindings_str = str(bindings_path)
    try:
        if python_bindings_str not in sys.path:
            sys.path.insert(0, python_bindings_str)
        try:
            module_name = f"{cs.TREE_SITTER_MODULE_PREFIX}{lang_name.replace('-', '_')}"
            logger.debug("Attempting to import module: {module}", module=module_name)
            module = importlib.import_module(module_name)

            language_attrs: list[str] = [
                cs.QUERY_LANGUAGE,
                f"{cs.LANG_ATTR_PREFIX}{lang_name}",
                f"{cs.LANG_ATTR_PREFIX}{lang_name.replace('-', '_')}",
            ]

            for attr_name in language_attrs:
                if hasattr(module, attr_name):
                    logger.debug(
                        "Successfully loaded {lang} from submodule bindings using {attr}",
                        lang=lang_name,
                        attr=attr_name,
                    )
                    loader: LanguageLoader = getattr(module, attr_name)
                    return loader

            logger.debug(
                "Module {module} imported but has no language attribute. Available: {available}",
                module=module_name,
                available=dir(module),
            )

        finally:
            if python_bindings_str in sys.path:
                sys.path.remove(python_bindings_str)

    except Exception as e:
        logger.debug(ls.SUBMODULE_LOAD_FAILED, lang=lang_name, error=e)

    return None


def _import_pip_grammar(module_path: str, attr_name: str) -> LanguageLoader:
    # AttributeError covers a pip package too old to export the requested
    # grammar variant (tree_sitter_typescript without language_tsx); report
    # it missing rather than crash parser init.
    try:
        module = importlib.import_module(module_path)
        loader: LanguageLoader = getattr(module, attr_name)
        return loader
    except (ImportError, AttributeError):
        return None


def _try_import_language(
    module_path: str, attr_name: str, lang_name: cs.SupportedLanguage
) -> LanguageLoader:
    return _import_pip_grammar(module_path, attr_name) or _try_load_from_submodule(
        lang_name
    )


def _language_imports() -> list[LanguageImport]:
    language_imports: list[LanguageImport] = [
        LanguageImport(
            cs.SupportedLanguage.PYTHON,
            cs.TreeSitterModule.PYTHON,
            cs.QUERY_LANGUAGE,
            cs.SupportedLanguage.PYTHON,
        ),
        LanguageImport(
            cs.SupportedLanguage.JS,
            cs.TreeSitterModule.JS,
            cs.QUERY_LANGUAGE,
            cs.SupportedLanguage.JS,
        ),
        LanguageImport(
            cs.SupportedLanguage.TS,
            cs.TreeSitterModule.TS,
            cs.LANG_ATTR_TYPESCRIPT,
            cs.SupportedLanguage.TS,
        ),
        # Same pip package ships both grammar variants; .tsx needs the tsx
        # one or JSX parses as an ERROR forest. The submodule name is TSX on
        # purpose: no grammars/tree-sitter-tsx exists, so a too-old pip
        # package leaves TSX unavailable, not bound to the wrong grammar.
        LanguageImport(
            cs.SupportedLanguage.TSX,
            cs.TreeSitterModule.TS,
            cs.LANG_ATTR_TSX,
            cs.SupportedLanguage.TSX,
        ),
        LanguageImport(
            cs.SupportedLanguage.RUST,
            cs.TreeSitterModule.RUST,
            cs.QUERY_LANGUAGE,
            cs.SupportedLanguage.RUST,
        ),
        LanguageImport(
            cs.SupportedLanguage.GO,
            cs.TreeSitterModule.GO,
            cs.QUERY_LANGUAGE,
            cs.SupportedLanguage.GO,
        ),
        LanguageImport(
            cs.SupportedLanguage.SCALA,
            cs.TreeSitterModule.SCALA,
            cs.QUERY_LANGUAGE,
            cs.SupportedLanguage.SCALA,
        ),
        LanguageImport(
            cs.SupportedLanguage.JAVA,
            cs.TreeSitterModule.JAVA,
            cs.QUERY_LANGUAGE,
            cs.SupportedLanguage.JAVA,
        ),
        LanguageImport(
            cs.SupportedLanguage.LUA,
            cs.TreeSitterModule.LUA,
            cs.QUERY_LANGUAGE,
            cs.SupportedLanguage.LUA,
        ),
        LanguageImport(
            cs.SupportedLanguage.PHP,
            cs.TreeSitterModule.PHP,
            "language_php",
            cs.SupportedLanguage.PHP,
        ),
        LanguageImport(
            cs.SupportedLanguage.CSHARP,
            cs.TreeSitterModule.CSHARP,
            cs.QUERY_LANGUAGE,
            cs.SupportedLanguage.CSHARP,
        ),
        LanguageImport(
            cs.SupportedLanguage.DART,
            cs.TreeSitterModule.DART,
            cs.QUERY_LANGUAGE,
            cs.SupportedLanguage.DART,
        ),
        LanguageImport(
            cs.SupportedLanguage.SQL,
            cs.TreeSitterModule.SQL,
            cs.QUERY_LANGUAGE,
            cs.SupportedLanguage.SQL,
        ),
        LanguageImport(
            cs.SupportedLanguage.SYSTEMVERILOG,
            cs.TreeSitterModule.SYSTEMVERILOG,
            cs.QUERY_LANGUAGE,
            cs.SupportedLanguage.SYSTEMVERILOG,
        ),
        LanguageImport(
            cs.SupportedLanguage.JULIA,
            cs.TreeSitterModule.JULIA,
            cs.QUERY_LANGUAGE,
            cs.SupportedLanguage.JULIA,
        ),
    ]

    return language_imports


_IMPORT_SPECS: dict[cs.SupportedLanguage, LanguageImport] = {
    lang_import.lang_key: lang_import for lang_import in _language_imports()
}

_loader_cache: dict[cs.SupportedLanguage, LanguageLoader] = {}
_EXTENSION_SUFFIXES = tuple(importlib.machinery.EXTENSION_SUFFIXES)


def grammar_installed(lang_name: str) -> bool:
    """Whether a grammar for `lang_name` is present, without running any of it.

    Asks the same two sources as `_get_language_library`. A submodule grammar
    counts only once its binding is BUILT: a bindings directory alone is not
    enough, as a checkout whose build fails has one and gives no parser. It
    is never imported or built here: importing runs the checkout's
    `__init__.py`, and a listing must not execute checkout code or start a
    compile to answer a yes/no (Greptile reviews of PR 2508). So a binding
    built once that no longer loads still reads as installed. C, C++ and
    Lean come from the Rust extension alone (`cs.CRATE_GRAMMAR_LANGUAGES`).
    """
    if lang_name in cs.CRATE_GRAMMAR_LANGUAGES:
        return language_loader(lang_name) is not None
    lang_import = _IMPORT_SPECS.get(lang_name)
    if lang_import is None:
        return _submodule_binding_built(lang_name)
    if _import_pip_grammar(lang_import.module_path, lang_import.attr_name) is not None:
        return True
    return _submodule_binding_built(lang_import.submodule_name)


def _submodule_binding_built(lang_name: str) -> bool:
    # The compiled extension `setup.py build_ext --inplace` leaves in the
    # module the loader imports: inside its package (tree-sitter grammars
    # build `_binding.abi3.so` there) or as the module itself. Only the
    # suffixes this interpreter can load count.
    submodule_path = _submodule_path(lang_name)
    if submodule_path is None:
        return False
    bindings = _bindings_path(submodule_path)
    module_name = f"{cs.TREE_SITTER_MODULE_PREFIX}{lang_name.replace('-', '_')}"
    if any(
        (bindings / f"{module_name}{suffix}").is_file()
        for suffix in _EXTENSION_SUFFIXES
    ):
        return True
    package = bindings / module_name
    return package.is_dir() and any(
        path.is_file() and path.name.endswith(_EXTENSION_SUFFIXES)
        for path in package.iterdir()
    )


def _get_language_library(lang_name: cs.SupportedLanguage) -> LanguageLoader:
    # One grammar module import per language, on first use, cached for the
    # process (issue #68: importing all 14 grammars up front made every
    # startup pay for languages the repo does not contain).
    if lang_name in _loader_cache:
        return _loader_cache[lang_name]
    lang_import = _IMPORT_SPECS.get(lang_name)
    if lang_name in cs.CRATE_GRAMMAR_LANGUAGES:
        # The grammars compiled into the extension (the patched C and C++
        # forks, and Lean, which has no package), never a Python package or
        # a grammar checkout: one grammar on every install and on both
        # engines (crate_grammars.py says why).
        loader = language_loader(lang_name)
    elif lang_import is not None:
        loader = _try_import_language(
            lang_import.module_path,
            lang_import.attr_name,
            lang_import.submodule_name,
        )
        if loader is not None and lang_name in engine_languages():
            # Its package is installed, and the Rust engine indexes it in
            # this process: Python's trees are the compiled grammar's, the
            # engine's (crate_grammars.py says why).
            loader = language_loader(lang_name)
    else:
        loader = _try_load_from_submodule(lang_name)
    if lang_name in cs.BOUNDED_SCANNER_LANGUAGES:
        # The package's grammar, with a scanner that cannot overrun the
        # runtime's buffer and crash the process (issue #3831).
        loader = bounded_scanner_loader(loader)
    _loader_cache[lang_name] = loader
    return loader


def _build_query_pattern(node_types: tuple[str, ...], capture_name: str) -> str:
    return " ".join([f"({node_type}) @{capture_name}" for node_type in node_types])


def _get_locals_pattern(lang_name: cs.SupportedLanguage) -> str | None:
    match lang_name:
        case cs.SupportedLanguage.JS:
            return "\n; Variable definitions\n(variable_declarator name: (identifier) @local.definition)\n(function_declaration name: (identifier) @local.definition)\n(class_declaration name: (identifier) @local.definition)\n\n; Variable references\n(identifier) @local.reference\n"
        case cs.SupportedLanguage.TS | cs.SupportedLanguage.TSX:
            return cs.TS_LOCALS_PATTERN
        case _:
            return None


def _build_combined_import_pattern(lang_config: LanguageSpec) -> str:
    import_patterns = _build_query_pattern(
        lang_config.import_node_types, cs.CAPTURE_IMPORT
    )
    import_from_patterns = _build_query_pattern(
        lang_config.import_from_node_types, cs.CAPTURE_IMPORT_FROM
    )

    all_patterns: list[str] = []
    if import_patterns.strip():
        all_patterns.append(import_patterns)
    if import_from_patterns.strip() and import_from_patterns != import_patterns:
        all_patterns.append(import_from_patterns)
    return " ".join(all_patterns)


def _create_optional_query(language: Language, pattern: str | None) -> Query | None:
    return compile_query(language, pattern) if pattern else None


def _create_locals_query(
    language: Language, lang_name: cs.SupportedLanguage
) -> Query | None:
    locals_pattern = _get_locals_pattern(lang_name)
    if not locals_pattern:
        return None
    try:
        return compile_query(language, locals_pattern)
    except Exception as e:
        logger.debug(
            "Failed to create locals query for {lang}: {error}", lang=lang_name, error=e
        )
        return None


def _highlights_language(lang_name: cs.SupportedLanguage) -> cs.SupportedLanguage:
    # TSX shares the TypeScript grammar for highlights
    return (
        cs.SupportedLanguage.TS if lang_name == cs.SupportedLanguage.TSX else lang_name
    )


def _highlights_source(lang_name: cs.SupportedLanguage) -> str:
    query_lang_name = _highlights_language(lang_name)
    if (
        query_lang_name in cs.CRATE_GRAMMAR_LANGUAGES
        or query_lang_name in engine_languages()
    ):
        # The compiled grammar's own query file, the one its Python package
        # reads: modifiers come from it, so it must be the same on every
        # install, with or without that package.
        query_str = highlights_query(query_lang_name) or ""
    elif query_lang_name in cs.OWN_HIGHLIGHTS_LANGUAGES:
        query_str = ""
    else:
        query_str = _package_highlights(query_lang_name)

    fallback_path = (
        Path(__file__).parent / "queries" / "highlights" / f"{query_lang_name}.scm"
    )
    if fallback_path.exists():
        custom_queries = fallback_path.read_text(encoding="utf-8")
        query_str = query_str + "\n" + custom_queries if query_str else custom_queries
    return query_str


def _package_highlights(query_lang_name: cs.SupportedLanguage) -> str:
    try:
        module_name = (
            f"{cs.TREE_SITTER_MODULE_PREFIX}{query_lang_name.replace('-', '_')}"
        )
        module = importlib.import_module(module_name)
        if hasattr(module, "HIGHLIGHTS_QUERY"):
            return module.HIGHLIGHTS_QUERY
    except Exception as e:
        logger.debug(
            f"Failed to load standard highlights query for {query_lang_name}: {e}"
        )
    return ""


def _create_highlights_query(
    language: Language, lang_name: cs.SupportedLanguage
) -> Query | None:
    query_lang_name = _highlights_language(lang_name)
    try:
        query_str = _highlights_source(lang_name)
        if query_str:
            return compile_query(language, query_str)
    except Exception as e:
        logger.debug(
            f"Failed to load fallback highlights query for {query_lang_name}: {e}"
        )

    return None


def missing_grammars() -> list[cs.SupportedLanguage]:
    """Supported languages a sync could not parse for want of a grammar.

    The base package ships Python's grammar, and C's, C++'s and Lean's
    inside the Rust extension; the rest come from the `treesitter-full`
    extra (issue #2905). An installed pip grammar must also load, as a sync loads it: one
    built for another tree-sitter ABI is dropped there, so it counts as
    missing here. A grammar checkout is never imported or built, by
    `grammar_installed`'s rule that a yes/no must not run checkout code: its
    built binding counts as present.
    """
    return sorted(lang for lang in LANGUAGE_SPECS if not _grammar_loads(lang))


def _grammar_loads(lang_name: cs.SupportedLanguage) -> bool:
    lang_import = _IMPORT_SPECS.get(lang_name)
    if lang_name in cs.CRATE_GRAMMAR_LANGUAGES:
        loader = language_loader(lang_name)
    elif lang_import is None:
        loader = None
    else:
        loader = _import_pip_grammar(lang_import.module_path, lang_import.attr_name)
    if loader is None:
        return grammar_installed(lang_name)
    try:
        Language(loader())
    except Exception:
        # `_process_language` drops the language on the same failure.
        return False
    return True


COMBINED_FUNC_CLASS_QUERIES: dict[cs.SupportedLanguage, Query | None] = {}
COMBINED_FUNC_CLASS_IMPORT_QUERIES: dict[cs.SupportedLanguage, Query | None] = {}


def _create_language_queries(
    language: Language,
    parser: Parser,
    lang_config: LanguageSpec,
    lang_name: cs.SupportedLanguage,
) -> LanguageQueries:
    function_patterns = lang_config.function_query or _build_query_pattern(
        lang_config.function_node_types, cs.CAPTURE_FUNCTION
    )
    class_patterns = lang_config.class_query or _build_query_pattern(
        lang_config.class_node_types, cs.CAPTURE_CLASS
    )
    call_patterns = lang_config.call_query or _build_query_pattern(
        lang_config.call_node_types, cs.CAPTURE_CALL
    )
    combined_import_patterns = _build_combined_import_pattern(lang_config)

    combined_fc_pattern = f"{function_patterns} {class_patterns}".strip()
    try:
        COMBINED_FUNC_CLASS_QUERIES[lang_name] = (
            compile_query(language, combined_fc_pattern)
            if combined_fc_pattern
            else None
        )
    except Exception:
        COMBINED_FUNC_CLASS_QUERIES[lang_name] = None

    combined_fci_pattern = f"{function_patterns} {class_patterns} {combined_import_patterns} {call_patterns}".strip()
    try:
        COMBINED_FUNC_CLASS_IMPORT_QUERIES[lang_name] = (
            compile_query(language, combined_fci_pattern)
            if combined_fci_pattern
            else None
        )
    except Exception:
        COMBINED_FUNC_CLASS_IMPORT_QUERIES[lang_name] = None

    return LanguageQueries(
        functions=_create_optional_query(language, function_patterns),
        classes=_create_optional_query(language, class_patterns),
        calls=_create_optional_query(language, call_patterns),
        imports=_create_optional_query(language, combined_import_patterns),
        locals=_create_locals_query(language, lang_name),
        highlights=_create_highlights_query(language, lang_name),
        config=lang_config,
        language=language,
        parser=parser,
    )


def _process_language(
    lang_name: cs.SupportedLanguage,
    lang_config: LanguageSpec,
    parsers: dict[cs.SupportedLanguage, Parser],
    queries: dict[cs.SupportedLanguage, LanguageQueries],
) -> bool:
    lang_lib = _get_language_library(lang_name)
    if not lang_lib:
        logger.debug("Tree-sitter library for {lang} not available.", lang=lang_name)
        return False

    try:
        language = Language(lang_lib())
        parser = Parser(language)
        parsers[lang_name] = parser
        queries[lang_name] = _create_language_queries(
            language, parser, lang_config, lang_name
        )
        logger.success(f"Successfully loaded {lang_name} grammar.")
        return True
    except Exception as e:
        # query compilation can fail AFTER the parser insert; drop the orphan
        # so the store never exposes a parser without its queries
        parsers.pop(lang_name, None)
        logger.warning(f"Failed to load {lang_name} grammar: {e}")
        return False


class _LazyLanguageView[V](Mapping[cs.SupportedLanguage, V]):
    # A read-only Mapping over the store's per-language dict; a missing key
    # triggers a one-time grammar load (issue #68). Mapping derives get,
    # keys, values, items, and __contains__ from the three methods below,
    # so laziness needs no dict-override tricks: membership and get load on
    # demand through __getitem__, and full-view operations (iteration, len,
    # and everything derived from them) probe every spec first so no
    # consumer ever sees a partial availability picture.
    __slots__ = ("_data", "_ensure", "_probe_all")

    def __init__(
        self,
        data: dict[cs.SupportedLanguage, V],
        ensure: Callable[[object], bool],
        probe_all: Callable[[], None],
    ) -> None:
        self._data = data
        self._ensure = ensure
        self._probe_all = probe_all

    def __getitem__(self, lang_name: cs.SupportedLanguage) -> V:
        if lang_name not in self._data:
            self._ensure(lang_name)
        return self._data[lang_name]

    def __iter__(self) -> Iterator[cs.SupportedLanguage]:
        self._probe_all()
        return iter(self._data)

    def __len__(self) -> int:
        self._probe_all()
        return len(self._data)


class _ThreadEntries[V](threading.local):
    # One thread's own entries, made on first use; a fresh dict per thread.
    def __init__(self) -> None:
        self.made: dict[cs.SupportedLanguage, V] = {}


class _ThreadLanguageView[V](Mapping[cs.SupportedLanguage, V]):
    # The store's per-language entries as the calling thread sees them.
    # py-tree-sitter 0.27 releases the interpreter lock while it parses a
    # large buffer and refuses a second parse on a parser already in use
    # ("the parser is already in use"), where 0.26 held the lock and so
    # serialised every parse. The MCP server runs tool calls on worker
    # threads, so one process-wide parser shared by two of them failed one.
    # Each thread gets its own entry, made from the shared one on first use
    # (a Parser is cheap; the Language and the compiled queries are shared),
    # and the same object every time after that. Availability, iteration and
    # length are the shared view's.
    __slots__ = ("_entries", "_make", "_shared")

    def __init__(
        self,
        shared: Mapping[cs.SupportedLanguage, V],
        make: Callable[[cs.SupportedLanguage, V], V],
    ) -> None:
        self._shared = shared
        self._make = make
        self._entries: _ThreadEntries[V] = _ThreadEntries()

    def __getitem__(self, lang_name: cs.SupportedLanguage) -> V:
        made = self._entries.made
        if (entry := made.get(lang_name)) is None:
            entry = made[lang_name] = self._make(lang_name, self._shared[lang_name])
        return entry

    def __iter__(self) -> Iterator[cs.SupportedLanguage]:
        return iter(self._shared)

    def __len__(self) -> int:
        return len(self._shared)


class _LazyGrammarStore:
    # Process-wide cache: grammars load once per interpreter, not once per
    # load_parsers() call (which previously recompiled EVERY language's
    # query set on every call). The lock serializes loads: without it a
    # thread probing a language MID-LOAD would see it in _attempted but not
    # yet in the dict and wrongly report it unavailable (PR #802 review).
    def __init__(self) -> None:
        self._parser_data: dict[cs.SupportedLanguage, Parser] = {}
        self._query_data: dict[cs.SupportedLanguage, LanguageQueries] = {}
        self._attempted: set[object] = set()
        self._lock = threading.Lock()
        shared_parsers = _LazyLanguageView(
            self._parser_data, self._ensure, self._probe_all
        )
        self._shared_queries: Mapping[cs.SupportedLanguage, LanguageQueries] = (
            _LazyLanguageView(self._query_data, self._ensure, self._probe_all)
        )
        self.parsers: Mapping[cs.SupportedLanguage, Parser] = _ThreadLanguageView(
            shared_parsers, self._thread_parser
        )
        self.queries: Mapping[cs.SupportedLanguage, LanguageQueries] = (
            _ThreadLanguageView(self._shared_queries, self._thread_queries)
        )

    def _thread_parser(
        self, lang_name: cs.SupportedLanguage, _shared: Parser
    ) -> Parser:
        return Parser(self._shared_queries[lang_name]["language"])

    def _thread_queries(
        self, lang_name: cs.SupportedLanguage, shared: LanguageQueries
    ) -> LanguageQueries:
        # The thread's query set names the thread's parser, which the indexer
        # reads from it (`KEY_PARSER`).
        own = shared.copy()
        own["parser"] = self.parsers[lang_name]
        return own

    def _ensure(self, lang_name: object) -> bool:
        # the lock-free fast path must see BOTH twin entries: the loader
        # writes the parser before the queries, so a lone parser entry means
        # mid-load or failed-load, not a completed language
        if lang_name in self._parser_data and lang_name in self._query_data:
            return True
        with self._lock:
            if lang_name in self._attempted:
                return lang_name in self._parser_data and lang_name in self._query_data
            self._attempted.add(lang_name)
            if not isinstance(lang_name, str):
                return False
            try:
                lang = cs.SupportedLanguage(lang_name)
            except ValueError:
                return False
            spec = LANGUAGE_SPECS.get(lang)
            if spec is None:
                return False
            return _process_language(
                lang, deepcopy(spec), self._parser_data, self._query_data
            )

    def _probe_all(self) -> None:
        for lang_key in LANGUAGE_SPECS:
            self._ensure(lang_key)
        if not self._parser_data:
            raise RuntimeError("No Tree-sitter languages available.")


_store: _LazyGrammarStore | None = None
_store_lock = threading.Lock()


def _reset_parser_cache() -> None:
    # Test hook: discard every cached grammar so laziness can be observed
    # from a clean slate.
    global _store
    with _store_lock:
        _store = None


def load_parsers() -> tuple[
    Mapping[cs.SupportedLanguage, Parser],
    Mapping[cs.SupportedLanguage, LanguageQueries],
]:
    global _store
    store = _store
    if store is None:
        with _store_lock:
            if _store is None:
                _store = _LazyGrammarStore()
                logger.info("Parser registry ready; grammars load on first use.")
            store = _store
    return store.parsers, store.queries
