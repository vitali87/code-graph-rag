# Tree-sitter node types and fields of the Lean 4 grammar (tree-sitter-lean4
# 0.3.0, compiled into cgr-graph-rs).

TS_LEAN_MODULE = "module"
TS_LEAN_IMPORT = "import"

# Commands that open and close a scope. They are siblings of the
# declarations they hold, not their parents: a file is one flat run of
# commands, and a declaration's namespace is whatever is open where it stands.
TS_LEAN_NAMESPACE = "namespace"
TS_LEAN_SECTION = "section"
TS_LEAN_END = "end"
TS_LEAN_OPEN = "open"
TS_LEAN_VARIABLE = "variable"
TS_LEAN_EXPORT = "export"

# Declarations. `definition` is `def`, `theorem`, `lemma` and `abbrev` (told
# apart by the `kind` field) and also `instance`, which has no `kind` and
# whose name is optional. `structure` is `structure` and `class`, told apart
# by their keyword token. A declaration with attributes is wrapped in a
# `declaration` node with the `attributes` before it.
TS_LEAN_DEFINITION = "definition"
TS_LEAN_OPAQUE = "opaque"
TS_LEAN_AXIOM = "axiom"
TS_LEAN_CONSTANT = "constant"
TS_LEAN_STRUCTURE = "structure"
TS_LEAN_INDUCTIVE = "inductive"
TS_LEAN_CLASS_INDUCTIVE = "class_inductive"
TS_LEAN_DECLARATION = "declaration"
TS_LEAN_EXAMPLE = "example"
TS_LEAN_WHERE_DECL = "where_decl"
TS_LEAN_STRUCTURE_FIELD = "structure_field"
TS_LEAN_CONSTRUCTOR = "constructor"
TS_LEAN_MATCH_ARM = "match_arm"
# `module` at the top of a file puts it in Lean's module system, where only
# a `public import` is passed on to what imports the file.
TS_LEAN_MODULE_HEADER = "module_header"
LEAN_FIELD_VISIBILITY = "visibility"
# The tokens that open a declaration's body, after its signature, and the
# `in` of `open Foo in`.
LEAN_BODY_OPENERS = frozenset({":=", "where"})
LEAN_TOKEN_IN = "in"
# A keyword the grammar does not know: `mutual` opens a block of
# declarations that a bare `end` closes.
LEAN_KEYWORD_MUTUAL = "mutual"
# Words Lean reserves, which no declaration is named: the grammar reads one
# as a name in a command it cannot parse, and a use of it waits on nothing.
LEAN_RESERVED_WORDS = frozenset(
    {
        "at",
        "by",
        "do",
        "else",
        "for",
        "from",
        "fun",
        "have",
        "if",
        "in",
        "let",
        "match",
        "mut",
        "return",
        "show",
        "then",
        "try",
        "catch",
        "finally",
        "unless",
        "where",
        "with",
        "break",
        "continue",
    }
)
TS_LEAN_ATTRIBUTES = "attributes"
TS_LEAN_ATTRIBUTE_ENTRY = "attribute_entry"

# Binders.
TS_LEAN_BINDERS = "binders"
TS_LEAN_EXPLICIT_BINDER = "explicit_binder"
TS_LEAN_IMPLICIT_BINDER = "implicit_binder"
TS_LEAN_INSTANCE_BINDER = "instance_binder"

# Expressions. Application is juxtaposition, nested to the left: `f x y` is
# `(application name: (application name: f arguments: x) arguments: y)`. A
# dotted reference `Nat.add_comm` and a field access `p.x` are both
# `projection`.
TS_LEAN_APPLICATION = "application"
TS_LEAN_PROJECTION = "projection"
TS_LEAN_IDENTIFIER = "identifier"
TS_LEAN_ESCAPED_IDENTIFIER = "escaped_identifier"
TS_LEAN_EXPLICIT = "explicit"
TS_LEAN_PARENTHESIZED = "parenthesized"
TS_LEAN_COMMENT = "comment"

# Keyword tokens, which are anonymous nodes named by their text.
TS_LEAN_KW_DEF = "def"
TS_LEAN_KW_THEOREM = "theorem"
TS_LEAN_KW_LEMMA = "lemma"
TS_LEAN_KW_ABBREV = "abbrev"
TS_LEAN_KW_INSTANCE = "instance"
TS_LEAN_KW_STRUCTURE = "structure"
TS_LEAN_KW_CLASS = "class"
TS_LEAN_KW_PRIVATE = "private"
TS_LEAN_KW_PROTECTED = "protected"
# The modifiers a declaration can be written after (the grammar's
# `_modifier`), each an anonymous token before the declaration's keyword.
LEAN_MODIFIER_KEYWORDS = frozenset(
    {
        "noncomputable",
        "partial",
        TS_LEAN_KW_PROTECTED,
        TS_LEAN_KW_PRIVATE,
        "public",
        "meta",
        "unsafe",
        "scoped",
        "local",
    }
)
# Doc comment markers: `/--` documents the declaration under it, `/-!` the
# file (or the section) it stands in. A plain `/-` or `--` is a remark.
LEAN_DOC_COMMENT_MARKER = "/--"
LEAN_MODULE_DOC_MARKER = "/-!"
LEAN_BLOCK_COMMENT_CLOSE = "-/"

# Fields.
LEAN_FIELD_NAME = "name"
LEAN_FIELD_KIND = "kind"
LEAN_FIELD_TYPE = "type"
LEAN_FIELD_BODY = "body"
LEAN_FIELD_BINDERS = "binders"
LEAN_FIELD_EXTENDS = "extends"
LEAN_FIELD_MODULE = "module"
LEAN_FIELD_NAMESPACE = "namespace"
LEAN_FIELD_ARGUMENTS = "arguments"
LEAN_FIELD_TERM = "term"
LEAN_FIELD_ONLY = "only"
LEAN_FIELD_ATTRIBUTES = "attributes"
LEAN_FIELD_FIELDS = "fields"
LEAN_FIELD_CONSTRUCTORS = "constructors"
LEAN_FIELD_DEFAULT = "default"
LEAN_FIELD_HIDING = "hiding"

# The declaration node types, by what cgr records them as.
LEAN_FUNCTION_DEFINITION_TYPES = (
    TS_LEAN_DEFINITION,
    TS_LEAN_OPAQUE,
    TS_LEAN_AXIOM,
    TS_LEAN_CONSTANT,
)
LEAN_TYPE_DEFINITION_TYPES = (
    TS_LEAN_STRUCTURE,
    TS_LEAN_INDUCTIVE,
    TS_LEAN_CLASS_INDUCTIVE,
)

# Lean's own identifier rule, as regex character classes (`isLetterLike` and
# `isSubScriptAlnum` in Lean's src/Init/Meta.lean): Greek without λ, Π and Σ,
# the letter-like and mathematical alphanumeric blocks, and the subscripts.
# The grammar's identifier is narrower: it has no subscripts and few of the
# letter-like symbols.
LEAN_LETTER_LIKE_CHARS = (
    "\u03b1-\u03ba\u03bc-\u03c9"
    "\u0391-\u039f\u03a1\u03a2\u03a4-\u03a9"
    "\u03ca-\u03fb"
    "\u1f00-\u1ffe"
    "\u2100-\u214f"
    "\U0001d49c-\U0001d59f"
)
LEAN_SUBSCRIPT_CHARS = "\u2080-\u2089\u2090-\u209c\u1d62-\u1d6a\u2c7c"
LEAN_ID_START_CHARS = f"A-Za-z_{LEAN_LETTER_LIKE_CHARS}"
LEAN_ID_REST_CHARS = f"{LEAN_ID_START_CHARS}0-9'!?{LEAN_SUBSCRIPT_CHARS}"
# One part of a dotted name: an identifier, or anything between guillemets.
LEAN_NAME_ATOM_PATTERN = (
    f"(?:[{LEAN_ID_START_CHARS}][{LEAN_ID_REST_CHARS}]*|\u00ab[^\u00bb\n]*\u00bb)"
)
LEAN_DOTTED_NAME_PATTERN = f"{LEAN_NAME_ATOM_PATTERN}(?:\\.{LEAN_NAME_ATOM_PATTERN})*"

# A name that starts here is absolute, whatever namespace is open.
LEAN_ROOT_NAMESPACE = "_root_"
# What an anonymous `instance` is named after, as Lean names it: `inst`
# followed by the capitalised names of its type.
LEAN_INSTANCE_NAME_PREFIX = "inst"

# How many full names one opened namespace is tried as. `open A B C` can
# open `A.B.C`, `B.C`, `A.C` or `C`, and each later open doubles that, so
# a long run of opens is cut short here; the name as written is kept.
LEAN_OPEN_FORMS_LIMIT = 16

# Lake's project files, which mark a directory as a Lean package.
PKG_LAKEFILE_LEAN = "lakefile.lean"
PKG_LAKEFILE_TOML = "lakefile.toml"
LEAN_LAKEFILES = (PKG_LAKEFILE_LEAN, PKG_LAKEFILE_TOML)
# A lakefile's `srcDir`: the package's or a library's, each a source root
# relative to the lakefile's directory. A key in `lakefile.toml`; in
# `lakefile.lean`, `srcDir := "src"`.
LEAN_SRC_DIR_KEY = "srcDir"
LEAN_SRC_DIR_PATTERN = r'\bsrcDir\s*:=\s*"([^"\n]*)"'

# Between the Lean names a written base can stand for, where they travel as
# one string (a deferred INHERITS edge's `written_ref`): a character no Lean
# name holds.
LEAN_CANDIDATE_SEPARATOR = "\x1f"
