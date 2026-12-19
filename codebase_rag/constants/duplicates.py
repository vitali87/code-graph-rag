# Structural clone detection: skeleton-token classification and analysis
# defaults. Any edit here changes the fingerprints produced for unchanged
# sources, and trips the stale-graph warning through the parser fingerprint
# (constants/ is one of PARSER_FINGERPRINT_SOURCE_DIRS), which is exactly the
# invalidation the feature relies on.

from enum import StrEnum

# Placeholder tokens for the blanked node classes. Control-character prefixes
# cannot collide with a tree-sitter node type or an unnamed token's text.
AST_FP_ID_TOKEN = "\x01ID"
AST_FP_LIT_TOKEN = "\x02LIT"

# A node whose type contains this substring never contributes to a
# fingerprint: comments are free-form and renaming-adjacent by nature.
AST_FP_COMMENT_SUBSTRING = "comment"

# Identifier-like leaves collapse to AST_FP_ID_TOKEN. The substring covers the
# tree-sitter convention (`identifier`, `field_identifier`, ...); the extras
# are grammars that deviate from it.
AST_FP_ID_TYPE_SUBSTRING = "identifier"
AST_FP_ID_TYPE_EXTRAS = frozenset(
    {"name", "word", "variable_name", "simple_identifier", "label"}
)

# Literal-like nodes collapse to AST_FP_LIT_TOKEN and are NOT descended into,
# so string internals (quotes, fragments, interpolation) never leak structure.
AST_FP_LIT_TYPE_SUBSTRINGS = ("literal", "string", "number")
AST_FP_LIT_TYPE_EXTRAS = frozenset(
    {
        "integer",
        "float",
        "true",
        "false",
        "null",
        "nil",
        "none",
        "char",
        "escape_sequence",
        "heredoc_body",
    }
)

# Unnamed tokens in this set are pure punctuation the tree structure already
# encodes; keeping them would only add noise. Unnamed tokens NOT listed here
# (operators, keywords) stay in the skeleton so `a + b` and `a - b` differ.
AST_FP_PUNCT_TYPES = frozenset(
    {"(", ")", "{", "}", "[", "]", ",", ";", ":", ".", "->", "=>"}
)

# A subtree is a "branch" (statement-level unit for near-duplicate overlap)
# when its parent is a block-ish node. The substrings cover `block`,
# `statement_block`, `indented_block`, `function_body`, `template_body`, ...;
# the extras are the block containers named neither way.
AST_FP_BLOCK_PARENT_SUBSTRINGS = ("block", "body")
AST_FP_BLOCK_PARENT_EXTRAS = frozenset(
    {
        "statement_list",
        "compound_statement",
        "macro_definition",
        "macro_rule",
        "token_tree",
    }
)

# Branches below this skeleton-node count (`return x`, `break`) are shared by
# nearly every function and would dominate the candidate index.
AST_FP_MIN_BRANCH_NODES = 5

# Wrapper definitions (C++ template_declaration) carry no body field of
# their own; the fingerprint walk descends into the child whose type carries
# this marker (function_definition) to find the real body.
AST_FP_WRAPPED_DEF_SUBSTRING = "function"

# Expression-bodied definitions whose logic is a plain named child instead of
# a body field: a C# property_declaration never has a body field, and its
# `=> expr` form keeps the expression in an arrow_expression_clause.
AST_FP_EXPRESSION_BODY_TYPES = frozenset({"arrow_expression_clause"})

# Definitions whose logic lives in raw token trees on the definition node
# itself rather than under a body field: a Rust macro_rules! definition keeps
# its arms as macro_rule children (token_tree_pattern => token_tree), so the
# whole node is the fingerprint root and cfg-gated near-identical macros
# participate in clone detection.
AST_FP_SELF_BODY_TYPES = frozenset({"macro_definition"})

# Byte separators framing a node's token and child digests in the Merkle hash.
AST_FP_HASH_OPEN = b"("
AST_FP_HASH_CLOSE = b")"
AST_FP_DIGEST_SIZE = 8

# Analysis defaults (CLI/tool overridable).
DUPLICATES_DEFAULT_THRESHOLD = 0.8
DUPLICATES_DEFAULT_MIN_NODES = 15
# Reported groups, largest first. Named rather than inlined because the CLI
# tool and the MCP tool must default alike: parity means the same call gives
# the same answer on both surfaces (issue #1342), which two literals agreeing
# today would not guarantee tomorrow.
DUPLICATES_DEFAULT_GROUP_LIMIT = 20
# Candidate generation is exact prefix filtering (AllPairs/PPJoin): each
# function is indexed only under its rarest prefix branches, sized so any
# pair clearing the Jaccard threshold is guaranteed to co-occur in a posting
# list. The epsilon guards the ceil of threshold*size against float error;
# erring toward a longer prefix only adds candidates, never loses one.
DUPLICATES_PREFIX_EPSILON = 1e-9
# Hard budget on materialized candidate pairs: a repo of near-identical
# boilerplate bodies makes the true pair set quadratic, so generation stops
# here and the scan reports truncation instead of hanging.
DUPLICATES_MAX_CANDIDATE_PAIRS = 1_000_000
# Hard budget on reported similar groups. Clustering is linear in the links,
# so this no longer guards against a hang; it bounds the report, keeping the
# largest clusters and flagging truncation. A dropped cluster's exact copies
# are still reported as exact groups.
DUPLICATES_MAX_SIMILAR_GROUPS = 1000
# Member pairs a JSON report lists per similar group. A link between two
# clone classes stands for their whole cross product (1,000 copies a side is
# a million pairs), so the report keeps the strongest and flags truncation.
DUPLICATES_MAX_GROUP_LINKS = 10_000

KIND_EXACT = "exact"
KIND_SIMILAR = "similar"
# Per-site arity verdicts in a structural delta (issue #1525).
DELTA_ARITY_OK = "ok"
DELTA_ARITY_TOO_MANY = "too_many"
# Fewer arguments than the required parameters, where the signature declares
# which are optional and the language rejects the call (issue #2517).
DELTA_ARITY_TOO_FEW = "too_few"
DELTA_ARITY_POSSIBLY_MISSING = "possibly_missing"
DELTA_ARITY_UNKNOWN = "unknown"
# Definite only where the callee's header was read back (issues #2853,
# #2845): a keyword the new signature does not accept, with no `**kwargs`,
# and a required parameter no argument fills, with no splat to supply it.
DELTA_ARITY_UNEXPECTED_KEYWORD = "unexpected_keyword"
# A Python callee turned `async def` or back (issue #2860): a call written
# for the old kind gets a coroutine that never runs, or awaits a value.
DELTA_ARITY_ASYNC_CHANGED = "async_changed"
# The verdicts that fail `--fail-on-found`: each is a certain failure.
DELTA_ARITY_DEFINITE = frozenset(
    {
        DELTA_ARITY_TOO_MANY,
        DELTA_ARITY_UNEXPECTED_KEYWORD,
        DELTA_ARITY_TOO_FEW,
        DELTA_ARITY_ASYNC_CHANGED,
    }
)
# Edges whose callee is a guess, by name or by fan-out: an arity verdict
# against one judges a function the site may not call, so it reads
# `unknown` and never fails `--fail-on-found` (issue #2639).
DELTA_GUESSED_RESOLUTIONS = frozenset({"heuristic", "overload"})
# A signature change's `async_change`: the definition became async, or
# stopped being so (issue #2860).
DELTA_ENDPOINT_REMOVED = "removed"
DELTA_ENDPOINT_MOVED = "moved"
DELTA_ENDPOINT_METHOD_CHANGED = "method_changed"
DELTA_ASYNC_ADDED = "added"
DELTA_ASYNC_REMOVED = "removed"
# Decorators that hand the call to the def as written; any other may change
# what a caller must pass, so the header alone settles nothing.
PY_STATICMETHOD = "staticmethod"
PY_SIGNATURE_PRESERVING_DECORATORS = frozenset(
    {
        PY_STATICMETHOD,
        "classmethod",
        "abstractmethod",
        "abc.abstractmethod",
        "override",
        "typing.override",
        "typing_extensions.override",
    }
)

# How a definition's decorators or modifiers changed the way it is called
# (issue #3259): one entry per change in `convention_changes[].changes`.
DELTA_CONVENTION_BECAME_ACCESSOR = "became_accessor"
DELTA_CONVENTION_NO_LONGER_ACCESSOR = "no_longer_accessor"
DELTA_CONVENTION_BECAME_STATIC = "became_static"
DELTA_CONVENTION_NO_LONGER_STATIC = "no_longer_static"
DELTA_CONVENTION_BECAME_CLASSMETHOD = "became_classmethod"
DELTA_CONVENTION_NO_LONGER_CLASSMETHOD = "no_longer_classmethod"
DELTA_CONVENTION_VISIBILITY_NARROWED = "visibility_narrowed"
# Per-site verdicts of such a change; `ok` and `unknown` are the arity ones.
# A call of what is now a property or getter.
DELTA_CONVENTION_CALLS_ACCESSOR = "calls_accessor"
# A read of what was a property and is now a method.
DELTA_CONVENTION_READS_METHOD = "reads_method"
# A call through the class of what is now an instance method.
DELTA_CONVENTION_NEEDS_INSTANCE = "needs_instance"
# A call through an instance of what is now static, where the language
# rejects it.
DELTA_CONVENTION_NEEDS_CLASS = "needs_class"
# A Python call whose receiver is bound where it was not, or no longer bound
# where it was, so every argument lands one parameter over.
DELTA_CONVENTION_REBOUND = "rebound"
# A caller outside what the narrower visibility admits.
DELTA_CONVENTION_INACCESSIBLE = "inaccessible"
# What a method binds as its receiver, and the receiver a call is written
# with: an instance (`Cart().total()`, `this.total()`) or the class
# (`Cart.tax(3)`).
DELTA_RECEIVER_INSTANCE = "instance"
DELTA_RECEIVER_CLASS = "class"
DELTA_RECEIVER_NONE = "none"


# What still names a removed or renamed symbol in a structural delta's
# `dangling_importers` (issue #2516): an import statement binding it, or a
# Python `__all__` string entry exporting it. `module` is an import of a
# module the edit deleted or moved (issue #3266): `import pkg.signals`,
# `from pkg import util`, `export * from "./util"`.
class DanglingImportKind(StrEnum):
    IMPORT = "import"
    ALL = "__all__"
    MODULE = "module"


# What a newly introduced unresolved reference in a structural delta's
# `unresolved_references` names (issue #3250): a missing named import from a
# first-party module, a missing attribute called on a first-party module object,
# or a bare-name call that binds to nothing in scope.
class UnresolvedRefKind(StrEnum):
    IMPORT = "import"
    MISSING_ATTRIBUTE = "missing_attribute"
    UNKNOWN_NAME = "unknown_name"


# Hops the backward test-reach walk follows before giving up.
DELTA_REACH_MAX_DEPTH = 12
# Source files whose syntax tree the arity verdicts keep while judging one
# delta's sites (issue #2899): one parse per file version, however many sites.
DELTA_PARSED_SOURCES_KEPT = 64

# Cypher return alias for the not-analyzed symbol count.
KEY_SKIPPED = "skipped"

# JSON report envelope fields: the group list plus scan-completeness
# metadata, so a saved artifact never reads as a complete scan when symbols
# went unanalyzed or similar-group enumeration hit its cap.
KEY_DUPLICATE_GROUPS = "groups"
KEY_SKIPPED_SYMBOLS = "skipped_symbols"
KEY_GENERATED_SYMBOLS = "generated_symbols"
MSG_GENERATED_SYMBOLS = "{count} symbols in generated files skipped."
KEY_TRUNCATED = "truncated"

# find_duplicate_code agentic tool output.
MSG_DUPLICATES_NO_PROJECTS = (
    "No projects are indexed in the graph; index a repository first."
)
MSG_DUPLICATES_AMBIGUOUS = (
    "Multiple projects are indexed: {projects}. Pass project=<name> to pick one."
)
MSG_DUPLICATES_NONE = (
    "No duplicated functions or methods found in project '{project}' "
    "(threshold {threshold}, min size {min_size})."
)
MSG_DUPLICATES_HEADER = (
    "Found {count} duplicate group(s) in project '{project}' "
    "(largest first; each function is in one group; 'exact' groups are "
    "certain copies, 'similar' groups link near-copies and carry a score "
    "range):"
)
MSG_DUPLICATES_GROUP = "{number}. {kind} ({similarity:.0%} similar):"
MSG_DUPLICATES_GROUP_RANGE = (
    "{number}. {kind} ({similarity:.0%}-{max_similarity:.0%} similar):"
)
MSG_DUPLICATES_MEMBER = "   - {qualified_name}  {path}:{start}-{end}"
MSG_DUPLICATES_EXACT_SUBGROUP = "   exact copies: {names}"
MSG_DUPLICATES_TRUNCATED = "... {count} more group(s); raise limit to see them."
MSG_DUPLICATES_SKIPPED = (
    "{count} symbol(s) had no structural fingerprint and were not analyzed."
)
MSG_DUPLICATES_GROUPS_TRUNCATED = (
    "Similar-group enumeration reached its cap; some qualifying groups may be "
    "missing. Narrow the scan with a higher threshold or min_size."
)
MSG_DUPLICATES_UNKNOWN_PROJECT = (
    "Project '{project}' is not indexed. Indexed projects: {projects}."
)
MSG_DUPLICATES_BAD_THRESHOLD = (
    "threshold must be between 0 and 1 inclusive; got {threshold}."
)
MSG_DUPLICATES_BAD_MIN_SIZE = "min_size must be at least 1; got {min_size}."
MSG_DUPLICATES_BAD_LIMIT = "limit must be at least 1; got {limit}."
