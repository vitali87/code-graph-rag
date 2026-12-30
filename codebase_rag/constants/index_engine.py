# The per-language index engine: the CGR_INDEX_ENGINE setting
# (docs/reports/PHASE1_SEAMS.md, section 1).

from enum import StrEnum

from .ast_nodes import JS_TS_LANGUAGES
from .graph import NodeLabel, RelationshipType
from .languages import C_FAMILY_LANGUAGES, SupportedLanguage


# `auto` is the engine this release runs a language on, read from
# INDEX_ENGINE_DEFAULTS; a resolved selection holds only the other two.
class IndexEngine(StrEnum):
    AUTO = "auto"
    PYTHON = "python"
    RUST = "rust"


# The environment variable the setting is read from.
INDEX_ENGINE_ENV = "CGR_INDEX_ENGINE"


# `LANGUAGE=ENGINE` in the setting's value.
INDEX_ENGINE_ASSIGN = "="

# What `auto` means, for each language this release indexes. A key is a
# language, or a family that resolves its members' imports and includes
# across files and so must index on one engine: one entry is all a family can
# have, so the defaults never split one. When a language's default moves to
# Rust, its entry changes here and the setting's default stays `auto`.
INDEX_ENGINE_DEFAULTS: dict[frozenset[SupportedLanguage], IndexEngine] = {
    frozenset({SupportedLanguage.PYTHON}): IndexEngine.PYTHON,
    JS_TS_LANGUAGES: IndexEngine.PYTHON,
    frozenset({SupportedLanguage.RUST}): IndexEngine.PYTHON,
    frozenset({SupportedLanguage.GO}): IndexEngine.RUST,
    frozenset({SupportedLanguage.SCALA}): IndexEngine.PYTHON,
    frozenset({SupportedLanguage.JAVA}): IndexEngine.PYTHON,
    C_FAMILY_LANGUAGES: IndexEngine.PYTHON,
    frozenset({SupportedLanguage.PHP}): IndexEngine.PYTHON,
    frozenset({SupportedLanguage.LUA}): IndexEngine.PYTHON,
    frozenset({SupportedLanguage.CSHARP}): IndexEngine.PYTHON,
    frozenset({SupportedLanguage.DART}): IndexEngine.PYTHON,
    frozenset({SupportedLanguage.SQL}): IndexEngine.PYTHON,
    frozenset({SupportedLanguage.JULIA}): IndexEngine.PYTHON,
    frozenset({SupportedLanguage.SYSTEMVERILOG}): IndexEngine.PYTHON,
    frozenset({SupportedLanguage.LEAN}): IndexEngine.PYTHON,
}

# The languages Python no longer indexes: their analysis was ported to the
# Rust engine and deleted, so they run there whatever the setting asks.
RUST_ONLY_LANGUAGES: frozenset[SupportedLanguage] = frozenset({SupportedLanguage.GO})


# The tier `GraphUpdater._route` sends a file to, which is how it is indexed:
# libclang already emitted it, a loaded tree-sitter grammar parses it, it is a
# dependency manifest or a notebook, the ast-grep or document tier takes it,
# or none does and it keeps its File node alone. The hand-off's file plan
# records it (docs/reports/PHASE1_SEAMS.md, section 3).
class FileTier(StrEnum):
    TREE_SITTER = "tree_sitter"
    CPP_FRONTEND = "cpp_frontend"
    MANIFEST = "manifest"
    NOTEBOOK = "notebook"
    AST_GREP = "ast_grep"
    DOCUMENT = "document"
    NONE = "none"


# The definition rows the Rust engine writes for a Go file (go_engine.py): the
# file's Module, each definition's node, and what contains each of them. The
# run's own rows of these labels and types, held back while pass 2 walks,
# give way to them.
GO_ENGINE_DEFINITION_LABELS = frozenset(
    {
        NodeLabel.MODULE,
        NodeLabel.FUNCTION,
        NodeLabel.METHOD,
        NodeLabel.CLASS,
        NodeLabel.INTERFACE,
        NodeLabel.TYPE,
    }
)
GO_ENGINE_DEFINITION_RELATIONSHIPS = frozenset(
    {
        RelationshipType.CONTAINS_MODULE,
        RelationshipType.DEFINES,
        RelationshipType.DEFINES_METHOD,
    }
)
# And the members the `parameters` and `fields` capture groups ask for: each
# callable's Parameter nodes and each struct's Field nodes, and what declares
# each.
GO_ENGINE_MEMBER_LABELS = frozenset({NodeLabel.PARAMETER, NodeLabel.FIELD})
GO_ENGINE_MEMBER_RELATIONSHIPS = frozenset(
    {RelationshipType.HAS_PARAMETER, RelationshipType.HAS_FIELD}
)
# What Python's pass 2 and stage 6 write for a JS/TS file that the Rust
# engine's rows replace while the family is on the engine (js_ts_engine.py):
# the file's Module, each definition's node and what contains each of them,
# as for Go, with JS/TS's enums; and the CALLS an invoked
# `module.exports = function` makes at load.
JS_TS_ENGINE_DEFINITION_LABELS = GO_ENGINE_DEFINITION_LABELS | {NodeLabel.ENUM}
JS_TS_ENGINE_DEFINITION_RELATIONSHIPS = GO_ENGINE_DEFINITION_RELATIONSHIPS | {
    RelationshipType.CALLS
}
# And the members the `parameters`, `fields`, `enum_variants` and `constants`
# capture groups ask pass 2 for, which the engine's rows replace too: each
# callable's Parameter nodes, each class's and interface's Field nodes, each
# TypeScript enum's EnumVariant nodes and each module's Constant nodes, and
# what declares each.
JS_TS_ENGINE_MEMBER_LABELS = GO_ENGINE_MEMBER_LABELS | {
    NodeLabel.ENUM_VARIANT,
    NodeLabel.CONSTANT,
}
JS_TS_ENGINE_MEMBER_RELATIONSHIPS = GO_ENGINE_MEMBER_RELATIONSHIPS | {
    RelationshipType.HAS_VARIANT,
    RelationshipType.DEFINES_CONSTANT,
}
