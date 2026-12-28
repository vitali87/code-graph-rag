# Supported languages, file extensions, metadata, and grammar modules.

import re
from enum import StrEnum
from typing import NamedTuple

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".ico",
        ".tiff",
        ".webp",
    }
)

# Source file extensions by language
EXT_PY = ".py"
# A type stub is Python syntax with `...` bodies. It names the same module the
# `.py` would, and for a compiled extension it is the only source that module
# has (issue #2445).
EXT_PYI = ".pyi"
EXT_JS = ".js"
EXT_JSX = ".jsx"
EXT_MJS = ".mjs"
EXT_CJS = ".cjs"
EXT_TS = ".ts"
EXT_MTS = ".mts"
EXT_CTS = ".cts"
EXT_TSX = ".tsx"
EXT_VUE = ".vue"
EXT_SVELTE = ".svelte"
EXT_ASTRO = ".astro"
COMPONENT_EXTENSIONS = (EXT_VUE, EXT_SVELTE, EXT_ASTRO)
EXT_RS = ".rs"
EXT_GO = ".go"
EXT_SCALA = ".scala"
EXT_SC = ".sc"
EXT_JAVA = ".java"
EXT_CPP = ".cpp"
EXT_H = ".h"
EXT_HPP = ".hpp"
EXT_CC = ".cc"
EXT_CXX = ".cxx"
EXT_HXX = ".hxx"
EXT_HH = ".hh"
EXT_IXX = ".ixx"
EXT_CPPM = ".cppm"
EXT_CCM = ".ccm"
EXT_MXX = ".mxx"
EXT_C = ".c"
EXT_PHP = ".php"
EXT_LUA = ".lua"
EXT_CS = ".cs"
EXT_DART = ".dart"
EXT_SQL = ".sql"
EXT_JL = ".jl"
EXT_LEAN = ".lean"
EXT_SV = ".sv"
EXT_SVH = ".svh"
EXT_V = ".v"
EXT_VH = ".vh"
# Data file extensions
EXT_JSON = ".json"

# File extension tuples by language
PY_EXTENSIONS = (EXT_PY, EXT_PYI)
JS_EXTENSIONS = (EXT_JS, EXT_JSX, EXT_MJS, EXT_CJS)
TS_EXTENSIONS = (EXT_TS, EXT_MTS, EXT_CTS)
TSX_EXTENSIONS = (EXT_TSX, *COMPONENT_EXTENSIONS)
JS_TS_ALL_EXTENSIONS = (
    EXT_JS,
    EXT_JSX,
    EXT_MJS,
    EXT_CJS,
    EXT_TS,
    EXT_MTS,
    EXT_CTS,
    *TSX_EXTENSIONS,
)
RS_EXTENSIONS = (EXT_RS,)
GO_EXTENSIONS = (EXT_GO,)
SCALA_EXTENSIONS = (EXT_SCALA, EXT_SC)
JAVA_EXTENSIONS = (EXT_JAVA,)
C_EXTENSIONS = (EXT_C,)
CPP_EXTENSIONS = (
    EXT_CPP,
    EXT_H,
    EXT_HPP,
    EXT_CC,
    EXT_CXX,
    EXT_HXX,
    EXT_HH,
    EXT_IXX,
    EXT_CPPM,
    EXT_CCM,
    EXT_MXX,
)
# C++ module interface units, a subset of CPP_EXTENSIONS by construction. This
# used to be a second literal list in constants/ast_cpp.py and it drifted:
# `.mxx` was named there and parsed by nothing, so a `.mxx` interface produced
# no Module and no ModuleInterface and its implementation units resolved
# against nothing (issue #1727). Spelled from the named constants so the two
# sets cannot disagree again; test_cpp_module_extension_parity pins it.
CPP_MODULE_EXTENSIONS = (EXT_IXX, EXT_CPPM, EXT_CCM, EXT_MXX)
# Translation-unit sources: only these can define a linkable OS entry point;
# headers and C++ module interface files never are the entry unit.
C_CPP_SOURCE_EXTENSIONS = (EXT_C, EXT_CPP, EXT_CC, EXT_CXX)
PHP_EXTENSIONS = (EXT_PHP,)
LUA_EXTENSIONS = (EXT_LUA,)
CS_EXTENSIONS = (EXT_CS,)
DART_EXTENSIONS = (EXT_DART,)
SQL_EXTENSIONS = (EXT_SQL,)
JULIA_EXTENSIONS = (EXT_JL,)
LEAN_EXTENSIONS = (EXT_LEAN,)
SYSTEMVERILOG_EXTENSIONS = (EXT_SV, EXT_SVH, EXT_V, EXT_VH)

# Package indicator files
PKG_INIT_PY = "__init__.py"
PKG_CARGO_TOML = "Cargo.toml"
PKG_CMAKE_LISTS = "CMakeLists.txt"
PKG_MAKEFILE = "Makefile"
PKG_VCXPROJ_GLOB = "*.vcxproj"
PKG_CONANFILE = "conanfile.txt"


class CppFrontend(StrEnum):
    TREESITTER = "treesitter"
    LIBCLANG = "libclang"
    HYBRID = "hybrid"


class CSharpFrontend(StrEnum):
    # AUTO resolves at run time: HYBRID where a .NET SDK is installed,
    # TREESITTER otherwise (resolve_csharp_frontend). The parser fingerprint
    # records the RESOLVED mode, so dotnet and non-dotnet graphs never share
    # an identity.
    AUTO = "auto"
    TREESITTER = "treesitter"
    ROSLYN = "roslyn"
    HYBRID = "hybrid"


class TsFrontend(StrEnum):
    AUTO = "auto"
    TREESITTER = "treesitter"
    TYPESCRIPT = "typescript"


TS_COMPILER_SOURCES = (*JS_EXTENSIONS, *TS_EXTENSIONS, EXT_TSX)
TS_NODE_BINARY = "node"
TS_NPM_BINARY = "npm"


class PhpFrontend(StrEnum):
    TREESITTER = "treesitter"
    PHP_PARSER = "php-parser"
    PHPSTAN = "phpstan"


class JavaFrontend(StrEnum):
    # HEURISTIC is the default: the tree-sitter walkers plus the name trie.
    # JAVAC layers the Compiler Tree API's attributed facts on top (issue
    # #1181); it degrades to HEURISTIC without a JDK, and the parser
    # fingerprint records the RESOLVED mode.
    HEURISTIC = "heuristic"
    JAVAC = "javac"


class PythonFrontend(StrEnum):
    # HEURISTIC is the default: the tree-sitter walkers plus the name trie.
    # JEDI layers in-process semantic facts on top (issue #1183); it degrades
    # to HEURISTIC when jedi is not installed, and the parser fingerprint
    # records the RESOLVED mode.
    HEURISTIC = "heuristic"
    JEDI = "jedi"


class LuaFrontend(StrEnum):
    HEURISTIC = "heuristic"
    LUALS = "luals"


class DartFrontend(StrEnum):
    AUTO = "auto"
    TREESITTER = "treesitter"
    ANALYZER = "analyzer"


class RustFrontend(StrEnum):
    AUTO = "auto"
    TREESITTER = "treesitter"
    SCIP = "scip"


class GoFrontend(StrEnum):
    # AUTO resolves at run time: GOTYPES where a go toolchain is on PATH,
    # TREESITTER otherwise (resolve_go_frontend). The parser fingerprint records
    # the RESOLVED mode, so go and non-go graphs never share an identity.
    AUTO = "auto"
    TREESITTER = "treesitter"
    GOTYPES = "gotypes"


# How long a failed build of the go/types helper is remembered (issue #2395).
# Inside it, a sync skips the build and warns once instead of paying for
# another `go build` that is likely to fail the same way. The marker lives in a
# cache that later syncs and other repositories share, and most failures that
# get past the Go version check come from the environment (no network, a module
# proxy outage, a full disk). An hour bounds how long go/types facts stay off
# after such a failure clears, while a lasting failure costs one build attempt
# an hour (PR #2417 review).
GO_FRONTEND_BUILD_FAILURE_TTL_S = 60 * 60

# The Go toolchain's command, found on PATH, and the folder of the go/types
# helper's sources within the package, which the Rust engine's driver builds
# from (go_type_checker.py; docs/reports/PHASE3_GO.md, section 2).
GO_TOOLCHAIN_COMMAND = "go"
GO_HELPER_SOURCE_PARTS = ("parsers", "go_frontend", "gotypes")

# The go/types helper's loads read a replaced module's source from the folder
# a local `replace` names (issue #3744), and in a workspace also every module
# the go.work uses and the folders its own `replace` names. `go mod edit
# -json` and `go work edit -json` print a file as Go's own parser reads it,
# quoted paths and `replace ( ... )` blocks included, and a target that
# carries a version is a module path, not a folder. `go env GOWORK`, run in
# a module's folder, names the go.work its loads use: the one GOWORK names,
# none when GOWORK is `off`, else the first one in a folder above. Each of
# these reads a file or two and fetches nothing, so each is bounded tightly.
GO_MOD_EDIT_JSON_ARGS = ("mod", "edit", "-json")
GO_WORK_EDIT_JSON_ARGS = ("work", "edit", "-json")
GO_ENV_GOWORK_ARGS = ("env", "GOWORK")
GO_QUERY_TIMEOUT_S = 30
GO_ENV_GOWORK = "GOWORK"
GO_WORK_FILENAME = "go.work"
GO_WORK_OFF = "off"
# The GOWORK values that have Go look for a go.work in the folders above.
GO_WORK_SEARCH = frozenset({"", "auto"})
# A -modfile in GOFLAGS has the loads read that module file in place of the
# module's go.mod (issue #3797). Go takes a flag there only as `-name=value`
# or `--name=value`, and the last one given wins.
GO_ENV_GOFLAGS = "GOFLAGS"
GO_FLAG_MODFILE = frozenset({"-modfile", "--modfile"})
GO_FLAG_VALUE_SEPARATOR = "="
# The one GOFLAGS flag the go/types helper's own build keeps (issue #3806):
# it leaves the module cache the build fills writable, so a shared cache
# stays deletable. Every other flag is meant for the indexed module.
GO_FLAG_MODCACHERW = frozenset({"-modcacherw", "--modcacherw"})
# Go's own settings file, where `go env -w` keeps a setting (PR #3804
# review). GOENV names it, and `off` turns it off; unset or empty, it is
# `go/env` in the user's config folder: %AppData% on Windows, $HOME/Library/
# Application Support on macOS and iOS, and elsewhere $XDG_CONFIG_HOME when
# that is an absolute path, else $HOME/.config.
GO_ENV_GOENV = "GOENV"
GO_ENV_FILE_OFF = "off"
GO_ENV_FILE_PARTS = ("go", "env")
GO_ENV_APPLE_PLATFORMS = frozenset({"darwin", "ios"})
GO_ENV_APPLE_CONFIG_PARTS = ("Library", "Application Support")
# A `replace` can name any folder, `/` or a home directory included, so the
# listing of one for the pipes, sockets and devices Go would open there stops
# after this many entries.
GO_REPLACE_TARGET_MAX_ENTRIES = 100_000


# JS/TS import specifier schemes naming genuinely external code (node
# builtins, registries, URLs). Any OTHER scheme (`ext:` deno aliases,
# bundler virtual modules) points at first-party code under a non-file-path
# name, so its unresolved calls defer to the trie.
JS_EXTERNAL_IMPORT_SCHEMES: frozenset[str] = frozenset(
    {"node", "npm", "jsr", "bun", "http", "https", "data", "file", "blob"}
)
# Module extensions stripped when turning a tsconfig `paths` target into a
# module qn (`src/util.ts` -> `src/util`), longest first so `.d.ts`-like
# suffixes match before the bare `.ts`.
JS_TS_MODULE_EXTENSIONS: tuple[str, ...] = (
    ".d.mts",
    ".d.cts",
    ".d.ts",
    ".tsx",
    ".mts",
    ".cts",
    ".ts",
    ".jsx",
    ".mjs",
    ".cjs",
    ".js",
)
# What marks a member of the set above as TYPE-ONLY. A declaration file and its
# implementation strip to the same module qn, and the implementation is the one
# holding the callable definitions, so it must own the name importers resolve
# to (issue #1720). Kept here so the two are read from one place.
DECLARATION_EXT_PREFIX = ".d."
TSCONFIG_FILENAMES: tuple[str, ...] = (
    "tsconfig.json",
    "tsconfig.base.json",
    "jsconfig.json",
)
# How many configs one `extends` walk reads at most. Folder links can spell
# the files of a chain in ever more ways without a cycle, doubling the walk at
# each level (`_ConfigReader.chain`); a real chain is a handful of files.
TSCONFIG_EXTENDS_VISIT_BUDGET = 10_000
# When searching subdirectories for tsconfig files (monorepo `frontend/`,
# `packages/*`), skip dependency/build/VCS trees: their tsconfigs carry
# unrelated aliases and node_modules holds thousands of them.
TS_ALIAS_SKIP_DIRS: frozenset[str] = frozenset(
    {"node_modules", "dist", "build", "out", ".git"}
)
# Contract files that declare service operations (issue #912): OpenAPI specs
# in JSON or YAML, and protobuf service definitions. The markers gate parsing
# so the JSON and YAML a repo is otherwise full of is never read as a spec.
CONTRACT_JSON_EXTENSION = EXT_JSON
CONTRACT_SPEC_EXTENSIONS: frozenset[str] = frozenset({EXT_JSON, ".yaml", ".yml"})
CONTRACT_SPEC_VERSION_KEYS: tuple[str, ...] = ("openapi", "swagger")
CONTRACT_SPEC_MARKERS: tuple[str, ...] = ("openapi", "swagger")
# The keys under an OpenAPI path item that name an operation; every other key
# there (parameters, servers, summary) describes the path, not an operation.
CONTRACT_OPERATION_METHODS: frozenset[str] = frozenset(
    {"get", "post", "put", "patch", "delete", "head", "options", "trace"}
)
# A spec is a document, not a data dump; anything larger is not one, and the
# cap keeps the walk from parsing a huge generated file.
CONTRACT_MAX_FILE_BYTES = 8 * 1024 * 1024

JS_INDEX_STEM = "index"
JS_PACKAGE_NAME_KEY = "name"
JS_PACKAGE_EXPORTS_KEY = "exports"
JS_PACKAGE_ENTRY_KEYS: tuple[str, ...] = ("main", "module", "types")
JS_EXPORTS_WILDCARD = "*"
# The conditions of an `exports` entry an ESM import is allowed to select.
# Which of them wins is decided by the manifest, which lists them in the
# order it wants them tried; these sets only say which keys are on offer to
# a request this analysis can make. `require` is absent on purpose: the two
# module systems can name different modules, so a request never selects the
# other system's. `types` is absent too: it names the declaration module,
# which no runtime selects and which therefore is not what a call graph
# follows.
JS_EXPORT_CONDITIONS: frozenset[str] = frozenset({"import", "module", "default"})
# The same map read from the CommonJS side.
JS_REQUIRE_CONDITIONS: frozenset[str] = frozenset({"require", "default"})
# A manifest points at the PUBLISHED build, which is never indexed; dropping
# one of these leading directories reaches the source it was built from
# (`./dist/src/a.js` -> `src/a.ts`).
JS_BUILD_OUTPUT_DIRS: frozenset[str] = frozenset({"dist", "build", "out", "lib"})
JS_SOURCE_DIR = "src"
SVELTE_LIB_PREFIX = "$lib/"
SVELTE_LIB_DIRECTORY = "lib/"
TS_COMPILER_OPTIONS_KEY = "compilerOptions"
TS_PATHS_KEY = "paths"
TS_BASE_URL_KEY = "baseUrl"
TS_EXTENDS_KEY = "extends"
TS_REFERENCES_KEY = "references"
TS_REFERENCE_PATH_KEY = "path"
# TypeScript 5 conditions a tsconfig adds to the `exports` keys it selects
# (issue #2935).
TS_CUSTOM_CONDITIONS_KEY = "customConditions"
TSCONFIG_EXTENSION = EXT_JSON
# What TypeScript resolves an `extends` naming a package with: the `exports`
# conditions beside those of a `require`, and the manifest field naming the
# package's own config.
TSCONFIG_EXTENDS_CONDITIONS: frozenset[str] = frozenset({"node", "types"})
JS_PACKAGE_TSCONFIG_KEY = "tsconfig"


class SupportedLanguage(StrEnum):
    PYTHON = "python"
    JS = "javascript"
    TS = "typescript"
    TSX = "tsx"
    RUST = "rust"
    GO = "go"
    SCALA = "scala"
    JAVA = "java"
    C = "c"
    CPP = "cpp"
    PHP = "php"
    LUA = "lua"
    CSHARP = "c_sharp"
    DART = "dart"
    SQL = "sql"
    JULIA = "julia"
    LEAN = "lean"
    SYSTEMVERILOG = "systemverilog"


# The languages the C/C++ frontends cover (issue #1524 re-runs them per file).
C_FAMILY_LANGUAGES = frozenset({SupportedLanguage.C, SupportedLanguage.CPP})

# The languages py-tree-sitter parses with the grammar compiled into
# cgr-graph-rs (crate_grammars.py), never with a Python package's: the
# patched C and C++ forks (issues #555 and #2424), which a PyPI install cannot
# fetch from git, so both engines parse them alike on every install
# (docs/reports/PHASE2_FRAME.md, section 11); and Lean 4, whose grammar is
# published as a crate alone (issue #3838).
CRATE_GRAMMAR_LANGUAGES = frozenset(
    {SupportedLanguage.C, SupportedLanguage.CPP, SupportedLanguage.LEAN}
)

# The languages whose modifiers come from cgr's own query alone
# (queries/highlights). tree-sitter-c-sharp packages one since 0.25 that also
# names a property's `get` and `set`, and an attribute without its arguments.
OWN_HIGHLIGHTS_LANGUAGES = frozenset({SupportedLanguage.CSHARP})

# The languages py-tree-sitter parses with the extension's copy of the Python
# package's grammar whose external scanner cannot write past the runtime's
# buffer (crate_grammars.py): tree-sitter-python's overruns it 511
# indentation levels deep and crashes the process (issue #3831).
BOUNDED_SCANNER_LANGUAGES = frozenset({SupportedLanguage.PYTHON})

# Languages whose definitions store `positional_params` with the optionality
# the signature declares (issue #2517); Python stores CPython's positional
# names instead. A call into one is judged by the count it passes.
DECLARED_ARITY_LANGUAGES = frozenset(
    {
        SupportedLanguage.JS,
        SupportedLanguage.TS,
        SupportedLanguage.TSX,
        SupportedLanguage.GO,
        SupportedLanguage.RUST,
        SupportedLanguage.PHP,
        SupportedLanguage.JAVA,
        SupportedLanguage.CSHARP,
    }
)
# Where a call passing fewer arguments than the required parameters fails to
# compile or raises (PHP's ArgumentCountError). JavaScript passes `undefined`.
ARITY_REJECTS_MISSING = DECLARED_ARITY_LANGUAGES - {SupportedLanguage.JS}
# Where a surplus argument fails too. PHP and JavaScript drop it at run time.
ARITY_REJECTS_SURPLUS = ARITY_REJECTS_MISSING - {SupportedLanguage.PHP}

# Languages whose decorators or modifiers the structural delta reads as a
# calling convention (issue #3259): Python's `@property`, `@staticmethod` and
# `@classmethod`, the JavaScript and TypeScript `get`, `set` and `static`,
# and Java's `static`, each with the visibility below where it has one.
CONVENTION_LANGUAGES = frozenset(
    {
        SupportedLanguage.PYTHON,
        SupportedLanguage.JS,
        SupportedLanguage.TS,
        SupportedLanguage.TSX,
        SupportedLanguage.JAVA,
    }
)
# Where a call through an instance of a static method fails: TypeScript does
# not type-check it and JavaScript finds no such member. Java allows it.
STATIC_REJECTS_INSTANCE_CALL = frozenset(
    {SupportedLanguage.JS, SupportedLanguage.TS, SupportedLanguage.TSX}
)
# Visibility modifiers ranked by reach. Java's `protected` reaches its whole
# package as well as subclasses, so it outranks a member with no modifier,
# which is package-private in a class but public in an interface; the node
# does not say which, so a Java member with none is not ranked.
VISIBILITY_PRIVATE = 0
VISIBILITY_PROTECTED = 1
VISIBILITY_PUBLIC = 2
VISIBILITY_RANKS: dict[SupportedLanguage, dict[str, int]] = {
    language: {
        "private": VISIBILITY_PRIVATE,
        "protected": VISIBILITY_PROTECTED,
        "public": VISIBILITY_PUBLIC,
    }
    for language in (
        SupportedLanguage.TS,
        SupportedLanguage.TSX,
        SupportedLanguage.JAVA,
    )
}
# The rank of a member written with no visibility modifier, where the
# language fixes it: a TypeScript member is public.
VISIBILITY_DEFAULT: dict[SupportedLanguage, int] = {
    SupportedLanguage.TS: VISIBILITY_PUBLIC,
    SupportedLanguage.TSX: VISIBILITY_PUBLIC,
}


class LanguageStatus(StrEnum):
    FULL = "Fully Supported"
    DEV = "In Development"


class LanguageMetadata(NamedTuple):
    status: LanguageStatus
    additional_features: str
    display_name: str


LANGUAGE_METADATA: dict[SupportedLanguage, LanguageMetadata] = {
    SupportedLanguage.PYTHON: LanguageMetadata(
        LanguageStatus.FULL,
        "Type inference, decorators, nested functions",
        "Python",
    ),
    SupportedLanguage.JS: LanguageMetadata(
        LanguageStatus.FULL,
        "ES6 modules, CommonJS, prototype methods, object methods, arrow functions",
        "JavaScript",
    ),
    SupportedLanguage.TS: LanguageMetadata(
        LanguageStatus.FULL,
        "Interfaces, type aliases, enums, namespaces, ES6/CommonJS modules",
        "TypeScript",
    ),
    SupportedLanguage.TSX: LanguageMetadata(
        LanguageStatus.FULL,
        "JSX elements, component scripts and template expressions",
        "TypeScript (TSX)",
    ),
    SupportedLanguage.C: LanguageMetadata(
        LanguageStatus.FULL,
        "Functions, structs, unions, enums, preprocessor includes",
        "C",
    ),
    SupportedLanguage.CPP: LanguageMetadata(
        LanguageStatus.FULL,
        "Constructors, destructors, operator overloading, templates, lambdas, C++20 modules, namespaces, preprocessor macros",
        "C++",
    ),
    SupportedLanguage.LUA: LanguageMetadata(
        LanguageStatus.FULL,
        "Local/global functions, metatables, closures, coroutines",
        "Lua",
    ),
    SupportedLanguage.RUST: LanguageMetadata(
        LanguageStatus.FULL,
        "impl blocks, associated functions, macro_rules! macros",
        "Rust",
    ),
    SupportedLanguage.JAVA: LanguageMetadata(
        LanguageStatus.FULL,
        "Generics, annotations, modern features (records/sealed classes), concurrency, reflection",
        "Java",
    ),
    SupportedLanguage.GO: LanguageMetadata(
        LanguageStatus.FULL,
        "Receiver methods with cross-file binding, structs, interfaces, type declarations, function-local types",
        "Go",
    ),
    SupportedLanguage.SCALA: LanguageMetadata(
        LanguageStatus.DEV,
        "Case classes, objects",
        "Scala",
    ),
    SupportedLanguage.PHP: LanguageMetadata(
        LanguageStatus.FULL,
        "Classes, interfaces, traits, enums, namespaces, PHP 8 attributes",
        "PHP",
    ),
    SupportedLanguage.CSHARP: LanguageMetadata(
        LanguageStatus.FULL,
        "Namespaces (block and file-scoped), classes/structs/records/interfaces/enums, generics, inheritance/interfaces/overrides, typed call resolution with overloads, using directives",
        "C#",
    ),
    SupportedLanguage.DART: LanguageMetadata(
        LanguageStatus.FULL,
        "Classes, mixins, extensions, enhanced enums, factory/named constructors, Flutter widgets, package/relative/dart: imports, part directives, pubspec dependencies",
        "Dart",
    ),
    SupportedLanguage.SQL: LanguageMetadata(
        LanguageStatus.DEV,
        "Stored functions (CREATE FUNCTION), each one a dead-code root, schema-qualified names, invocations between routines, and the DDL that runs a routine by name (trigger EXECUTE FUNCTION, aggregate SFUNC/FINALFUNC, cast WITH FUNCTION, operator FUNCTION, type INPUT/OUTPUT, HANDLER/VALIDATOR, SUPPORT). CREATE PROCEDURE and in-depth PL/pgSQL bodies await upstream grammar support: the published grammar parses plain SQL statements only",
        "SQL (PostgreSQL)",
    ),
    SupportedLanguage.JULIA: LanguageMetadata(
        LanguageStatus.FULL,
        "Modules, struct/abstract/primitive types with single-supertype <: inheritance (the grammar error-recovers a comma supertype list), concise methods, inner constructors, macros (separate @ namespace), arrow functions, using/import, broadcast calls",
        "Julia",
    ),
    SupportedLanguage.SYSTEMVERILOG: LanguageMetadata(
        LanguageStatus.DEV,
        "Design units, packages, classes, functions, tasks, instances, static calls, package imports and includes",
        "SystemVerilog",
    ),
    SupportedLanguage.LEAN: LanguageMetadata(
        LanguageStatus.FULL,
        "def/theorem/lemma/abbrev/instance/opaque/axiom declarations, structures, type classes and inductive types with their fields and constructors, extends inheritance, instances as implementations, namespaces, sections and open, attributes, modifiers and doc comments, imports resolved to modules, Lake packages, every use of a declaration as a call (applications, proof terms, tactic arguments, dot notation on typed locals). The grammar reads a subset of Lean's extensible syntax: a command it cannot parse keeps its declaration and loses only what could not be read",
        "Lean 4",
    ),
}

# Index file names
INDEX_INIT = "__init__"
INDEX_INDEX = "index"
INDEX_MOD = "mod"
INDEX_LUA_INIT = "init"

# File stems whose module is importable through the CONTAINING directory's
# name: pkg/__init__.py, shared/index.js, utils/mod.rs, storage/init.lua.
MODULE_INDEX_FILE_STEMS = frozenset(
    {INDEX_INIT, INDEX_INDEX, INDEX_MOD, INDEX_LUA_INIT}
)
# What an import is pointed at when only modules of another language family
# hold its name (`require("./util")` beside a lone `util.py`): nothing the
# importer can load, so no module or definition answers to it (issue #2756).
IMPORT_TARGET_UNREACHABLE = "unresolved"
# A Rust library crate's root, where its `pub use` facade lives.
INDEX_RS_LIB = "lib"
# Stems of the files a package exposes its internals through (issue #2573):
# an import of the whole module, or of `*`, reaches what it imports.
REEXPORT_FACADE_STEMS = MODULE_INDEX_FILE_STEMS | {INDEX_RS_LIB}

TREE_SITTER_PREFIX = "tree-sitter-"
TREE_SITTER_MODULE_PREFIX = "tree_sitter_"
SETUP_PY = "setup.py"
LANG_ATTR_PREFIX = "language_"
LANG_ATTR_TYPESCRIPT = "language_typescript"
LANG_ATTR_TSX = "language_tsx"


class TreeSitterModule(StrEnum):
    PYTHON = "tree_sitter_python"
    JS = "tree_sitter_javascript"
    TS = "tree_sitter_typescript"
    RUST = "tree_sitter_rust"
    GO = "tree_sitter_go"
    SCALA = "tree_sitter_scala"
    JAVA = "tree_sitter_java"
    C = "tree_sitter_c"
    CPP = "tree_sitter_cpp"
    LUA = "tree_sitter_lua"
    PHP = "tree_sitter_php"
    CSHARP = "tree_sitter_c_sharp"
    DART = "tree_sitter_dart"
    SQL = "tree_sitter_sql"
    JULIA = "tree_sitter_julia"
    SYSTEMVERILOG = "tree_sitter_systemverilog"


# Directory names with a context-dependent ignore: `bin` is build output
# everywhere EXCEPT Cargo's first-party src/bin/ binary layout.
DIR_BIN = "bin"
DIR_SRC = "src"
LUA_MODULE_ROOTS = ("lua", DIR_SRC, "lib")

# Default-excluded directory names that hold first-party, committed source as
# often as build output: Dart's `bin/` entry point, npm and gem executables, a
# Go package `out`, a JS `env` module. The files git tracks under a directory
# with one of these names are indexed; untracked or ignored output under the
# same name, even beside tracked files, is still skipped (issue #2406).
TRACKED_SOURCE_DIR_NAMES = frozenset(
    {"bin", "coverage", "env", "obj", "out", "target", "temp", "tmp"}
)
# gitwildmatch reads these as pattern syntax, so a tracked path holding them
# cannot be rescued by its literal path. It also drops trailing whitespace,
# which `_tracked_source_dirs` checks separately.
TRACKED_PATH_PATTERN_CHARS = re.compile(r"[*?\[\]\\!]")
GIT_LS_FILES_TIMEOUT_S = 30
GIT_INDEX_FILENAME = "index"
GIT_INFO_EXCLUDE = "info/exclude"
GITIGNORE_SCOPE_CHARS = frozenset("!#*?[]\\")

# Patterns detected at repo root and offered as exclude candidates (user picks which)
IGNORE_PATTERNS = frozenset(
    {
        ".cache",
        ".claude",
        # Android NDK per-ABI CMake build cache; ships compiler-probe
        # sources (CMakeCCompilerId.c) that index as project code.
        ".cxx",
        # Dart/Flutter tool cache (package_config, generated plugin code).
        ".dart_tool",
        ".eclipse",
        ".eggs",
        ".env",
        ".git",
        ".gradle",
        ".hg",
        ".idea",
        # Jupyter's autosaved copy of each notebook beside it: indexing it
        # would define every notebook function twice (issue #2480).
        ".ipynb_checkpoints",
        ".maven",
        ".mypy_cache",
        ".nox",
        ".npm",
        ".nyc_output",
        ".pnpm-store",
        ".pytest_cache",
        ".qdrant_code_embeddings",
        ".ruff_cache",
        ".svn",
        ".tmp",
        ".tox",
        ".venv",
        ".vs",
        ".vscode",
        ".yarn",
        "__pycache__",
        "bin",
        "bower_components",
        "build",
        "coverage",
        "dist",
        "env",
        "htmlcov",
        "node_modules",
        "obj",
        "out",
        "Pods",
        "site-packages",
        "target",
        "temp",
        "tmp",
        "vendor",
        "venv",
    }
)
# Version-control metadata. Unlike the rest of IGNORE_PATTERNS, only a `!`
# line that names a path through it rescues anything here: a negation that
# can match at any depth (`!*.[Cc]ache/`) walked into it and recorded Git's
# own folders as Folder nodes (issue #3642).
VCS_METADATA_DIRS = frozenset({".git", ".hg", ".svn"})
# The gitignore segment that matches any number of directories.
GLOB_DOUBLE_STAR = "**"
# Machine-generated artefacts: never hand-edited, never first-party. Matched
# against the whole FILENAME with `str.endswith`, not against `Path.suffix`,
# because two entries here are not suffixes in pathlib's sense:
# `Path("jquery.min.js").suffix` is ".js" and `Path("notes.py~").suffix` is
# ".py~", so a `Path.suffix` test silently matched neither (issue #1636).
# Use `path_utils.is_ignored_filename`; do not re-derive the rule.
# Compiled output and editor droppings. Nothing a parser reads, and nothing a
# user would ask for, so an unignore must never resurrect one: rescuing
# `build/` must not drag `build/out.pyc` back in.
UNCONDITIONAL_IGNORE_SUFFIXES = frozenset(
    {
        ".tmp",
        "~",
        ".pyc",
        ".pyo",
        ".o",
        ".a",
        ".so",
        ".dll",
        ".class",
    }
)
# Generated, but TEXT a parser can read, so unlike the set above these are
# files a user can plausibly want in the graph: a project vendoring a single
# minified helper it maintains, or someone indexing a bundle on purpose to ask
# questions about it. Ignored by default for the reason below, but an explicit
# unignore rescues them (issue #1637).
#
# Vendored bundles that generated API docs (jazzy, YARD, JSDoc, Sphinx) ship
# alongside the source they document. Their symbols are whatever the minifier
# emitted, and they outnumber the real ones.
RESCUABLE_IGNORE_SUFFIXES = frozenset(
    {
        ".min.js",
        ".min.css",
    }
)
IGNORE_SUFFIXES = UNCONDITIONAL_IGNORE_SUFFIXES | RESCUABLE_IGNORE_SUFFIXES
# `str.endswith` takes a tuple, and the repository walk tests every filename,
# so build it once rather than per file. Derived, never edited separately.
IGNORE_FILENAME_ENDINGS = tuple(sorted(IGNORE_SUFFIXES))
UNCONDITIONAL_IGNORE_FILENAME_ENDINGS = tuple(sorted(UNCONDITIONAL_IGNORE_SUFFIXES))

# pathspec style for .cgrignore / --exclude patterns (#495).
GITWILDMATCH_STYLE = "gitignore"
# Joins the lines of a .gitignore that has `!` lines into one exclude-set
# entry evaluated in order (issue #2835); no pattern line can contain it.
IGNORE_BLOCK_SEPARATOR = "\n"
# How pathspec's gitignore regexes mark a match of a directory ABOVE the path
# rather than of the path itself, and the regex it gives `*/` and `**/`
# (every directory). An ordered block reads them to judge each level of a
# path on its own, as git does (issue #2835).
PATHSPEC_DIR_MARK_GROUP = "ps_d"
PATHSPEC_ANY_DIR_REGEX = "(?P<ps_d>/)"
GITIGNORE_NEGATION = "!"
# `x/**/`: the directories inside x, which pathspec reads as `x/`.
GITIGNORE_DIRS_INSIDE_SUFFIX = "/**/"

# JDK binaries the Java frontend probes and runs (issue #1181).
JAVAC_BIN = "javac"
JAVA_BIN = "java"

# In the order Vite looks for them: it reads the first one there.
VITE_CONFIG_FILENAMES = tuple(
    f"vite.config{suffix}"
    for suffix in (EXT_JS, EXT_MJS, EXT_TS, EXT_CJS, EXT_MTS, EXT_CTS)
)
JS_RESOLUTION_CONFIGS = (*TSCONFIG_FILENAMES, *VITE_CONFIG_FILENAMES)
VITE_DEFINE_CONFIG = "defineConfig"
VITE_RESOLVE = "resolve"
VITE_ALIAS = "alias"
JS_FILE_URL_TO_PATH = "fileURLToPath"
JS_URL_CONSTRUCTOR = "URL"
JS_IMPORT_META_URL = "import.meta.url"
JS_PATH_RESOLVE = frozenset({"path.resolve", "resolve", "path.join", "join"})
