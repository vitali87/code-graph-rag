# Add-language grammar tooling messages, prompts, and file names.

from enum import StrEnum

LANG_GRAMMARS_DIR = "grammars"
LANG_CONFIG_FILE = "codebase_rag/language_spec.py"
LANG_NODE_TYPES_JSON = "node-types.json"
LANG_SRC_DIR = "src"
LANG_GITFILE_PREFIX = "gitdir:"
LANG_GIT_DIR = ".git"
LANG_REPO_URL = "https://github.com/vitali87/code-graph-rag"
LANG_ISSUES_URL = f"{LANG_REPO_URL}/issues"

LANG_DEFAULT_FUNCTION_NODES = ("function_definition", "method_definition")
LANG_DEFAULT_CLASS_NODES = ("class_declaration",)
LANG_DEFAULT_MODULE_NODES = ("compilation_unit",)
LANG_DEFAULT_CALL_NODES = ("invocation_expression",)

LANG_FUNCTION_KEYWORDS = frozenset(
    {
        "function",
        "method",
        "constructor",
        "destructor",
        "lambda",
        "arrow_function",
        "anonymous_function",
        "closure",
    }
)
LANG_CLASS_KEYWORDS = frozenset(
    {
        "class",
        "interface",
        "struct",
        "enum",
        "trait",
        "object",
        "type",
        "impl",
        "union",
    }
)
LANG_CALL_KEYWORDS = frozenset({"call", "invoke", "invocation"})
LANG_MODULE_KEYWORDS = frozenset(
    {"program", "source_file", "compilation_unit", "module", "chunk"}
)
LANG_EXCLUSION_KEYWORDS = frozenset({"access", "call"})

LANG_MSG_FUNCTIONS = "Functions: {nodes}"
LANG_MSG_CLASSES = "Classes: {nodes}"

LANG_ERR_MANUAL_REMOVE_HINT = "You may need to remove it manually and try again:"
LANG_ERR_CONFIG_NOT_FOUND = "Could not find LANGUAGE_SPECS dictionary end"
LANG_ERR_REMOVE_SUBMODULE = "Failed to remove submodule: {error}"


# `cgr language list-languages` (issue #2421): every language of every
# parsing tier, with its support level and whether this install can parse it.
class LanguageTier(StrEnum):
    TREE_SITTER = "tree-sitter"
    AST_GREP = "ast-grep"
    DOCUMENT = "document"


class LanguageSupport(StrEnum):
    FULL = "full"
    IN_DEVELOPMENT = "in development"
    STRUCTURAL = "structural"
    HEADINGS = "headings"


class NodeMappingKind(StrEnum):
    FUNCTIONS = "functions"
    CLASSES = "classes"
    MODULES = "modules"
    CALLS = "calls"


class FrontendName(StrEnum):
    LIBCLANG = "libclang"
    GO_TYPES = "go/types"
    ROSLYN = "Roslyn"
    JAVAC = "javac"
    PHP_PARSER = "php-parser"
    TYPESCRIPT = "TypeScript"
    LUALS = "LuaLS"
    DART = "Dart SDK"
    SEMANTICDB = "SemanticDB"
    SCIP = "Rust SCIP"
    JEDI = "Jedi"


# The document tier parses Markdown only (tree-sitter-markdown).
DOCUMENT_TIER_LANGUAGE = "Markdown"

# The settings (environment variables) that select each frontend's mode.
SETTING_CPP_FRONTEND = "CPP_FRONTEND"
SETTING_CSHARP_FRONTEND = "CSHARP_FRONTEND"
SETTING_GO_FRONTEND = "GO_FRONTEND"
SETTING_JAVA_FRONTEND = "JAVA_FRONTEND"
SETTING_PHP_FRONTEND = "PHP_FRONTEND"
SETTING_TS_FRONTEND = "TS_FRONTEND"
SETTING_SCALA_SEMANTICDB_ROOT = "SCALA_SEMANTICDB_ROOT"
SETTING_LUA_FRONTEND = "LUA_FRONTEND"
SETTING_DART_FRONTEND = "DART_FRONTEND"
SETTING_RUST_FRONTEND = "RUST_FRONTEND"
SETTING_PYTHON_FRONTEND = "PYTHON_FRONTEND"

# The extra that installs each tier's grammars.
TIER_EXTRAS: dict[LanguageTier, str] = {
    LanguageTier.TREE_SITTER: "treesitter-full",
    LanguageTier.AST_GREP: "ast-grep",
    LanguageTier.DOCUMENT: "treesitter-full",
}

LANG_TABLE_COL_LANGUAGE = "Language"
LANG_TABLE_COL_EXTENSIONS = "Extensions"
LANG_TABLE_YES = "yes"
LANG_TABLE_NO = "no"
LANG_TABLE_SEPARATOR = ", "


LANG_ELLIPSIS = "..."
# Span-preserving patchers (issue #1529): formatter checks and the identifier
# node types a rename may target beyond the shared `identifier` family.
PATCH_GOFMT = "gofmt"
# Probed by invocation before a formatter's verdict is trusted: a rustup shim
# for an uninstalled component is a real file on PATH that exits non-zero, and
# that is indistinguishable from "your code is misformatted" (issue #1639).
PATCH_VERSION_FLAG = "--version"
# gofmt has no --version and exits 2 on it; -h exits 0. The liveness probe must
# use a flag the tool accepts, or a working formatter reads as a missing one.
PATCH_GOFMT_PROBE_FLAG = "-h"
PATCH_RUSTFMT = "rustfmt"
PATCH_FORMATTER_TIMEOUT_S = 60
# `{ pad }` renamed keeps its key: `{ pad: padLeft }` (issue #3252).
PATCH_SHORTHAND_KEY_SEPARATOR = ": "
LANG_GITMODULES_FILE = ".gitmodules"


# Variables that point git at a repository, index or object store other than
# the working directory's (git's own `local_repo_env`, less the config ones a
# user may rely on for auth or proxies when the submodule is cloned).
GIT_LOCATION_ENV_VARS = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_DIR",
        "GIT_GRAFT_FILE",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_NAMESPACE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_PREFIX",
        "GIT_SHALLOW_FILE",
        "GIT_WORK_TREE",
    }
)
