# Rust tree-sitter node types and resolution constants.

import re

from .ast_java import TS_GENERIC_TYPE
from .ast_nodes import TS_IDENTIFIER, TS_SCOPED_IDENTIFIER, TS_TYPE_IDENTIFIER
from .ast_scala import TS_GENERIC_FUNCTION
from .core import KEYWORD_SELF, KEYWORD_SUPER
from .graph import NodeLabel

TS_RS_SCOPED_TYPE_IDENTIFIER = "scoped_type_identifier"
TS_RS_PRIMITIVE_TYPE = "primitive_type"
TS_RS_USE_AS_CLAUSE = "use_as_clause"
TS_RS_USE_WILDCARD = "use_wildcard"
TS_RS_USE_LIST = "use_list"
TS_RS_SCOPED_USE_LIST = "scoped_use_list"
TS_RS_SOURCE_FILE = "source_file"
TS_RS_MOD_ITEM = "mod_item"
TS_RS_CRATE = "crate"
TS_RS_KEYWORD_AS = "as"
TS_RS_STRUCT_ITEM = "struct_item"
TS_RS_ENUM_ITEM = "enum_item"
TS_RS_TRAIT_ITEM = "trait_item"
TS_RS_TYPE_ITEM = "type_item"
TS_RS_FUNCTION_ITEM = "function_item"
TS_RS_CONST_ITEM = "const_item"
TS_RS_STATIC_ITEM = "static_item"
TS_RS_IMPL_ITEM = "impl_item"
TS_RS_FUNCTION_SIGNATURE_ITEM = "function_signature_item"
TS_RS_CLOSURE_EXPRESSION = "closure_expression"
TS_RS_UNION_ITEM = "union_item"
TS_RS_TYPE_PARAMETERS = "type_parameters"
TS_RS_TYPE_PARAMETER = "type_parameter"
TS_RS_WHERE_CLAUSE = "where_clause"
TS_RS_WHERE_PREDICATE = "where_predicate"
# Items whose generic parameter lists and where clauses put trait bounds in
# scope for the calls beneath them.
RS_GENERIC_SCOPE_ITEMS = (TS_RS_FUNCTION_ITEM, TS_RS_IMPL_ITEM, TS_RS_TRAIT_ITEM)
TS_RS_USE_DECLARATION = "use_declaration"
TS_RS_EXTERN_CRATE_DECLARATION = "extern_crate_declaration"
TS_RS_CALL_EXPRESSION = "call_expression"
TS_RS_MACRO_INVOCATION = "macro_invocation"
TS_RS_MACRO_DEFINITION = "macro_definition"
RS_MACRO_EXPORT_ATTR = "macro_export"
TS_RS_LINE_COMMENT = "line_comment"
TS_RS_BLOCK_COMMENT = "block_comment"
RS_COMMENT_TYPES = (TS_RS_LINE_COMMENT, TS_RS_BLOCK_COMMENT)
TS_RS_ATTRIBUTE_ITEM = "attribute_item"
TS_RS_INNER_ATTRIBUTE_ITEM = "inner_attribute_item"
# The `#[cfg(test)]` gate in whitespace-normalised form: attributes are
# token streams, so extracted text is compared after dropping ALL
# whitespace (`#[cfg( test )]` names the same gate). Recorded on a mod
# declaration's TARGET module and read by dead-code test detection
# (issue #1010).
RS_CFG_TEST_ATTRIBUTE = "#[cfg(test)]"

# Rust I/O direct-sink walk node types (issue #714). call_expression keeps a
# `function` field (a scoped_identifier like `std::fs::write`), so call_name works
# unchanged; `macro_invocation` (`println!`) needs its own handling via macro_type.
# A string_literal wraps a `string_content`; `block` is the fn-body lexical scope.
TS_RS_STRING_LITERAL = "string_literal"
TS_RS_STRING_CONTENT = "string_content"
TS_RS_BLOCK = "block"
TS_RS_FIELD_MACRO = "macro"
# A macro body is a flat `token_tree` of raw tokens, not a parse tree, so a
# call inside `println!(..)` has no call_expression node.
TS_RS_TOKEN_TREE = "token_tree"
TS_RS_TOKEN_SCOPE = "::"
# An attribute's arguments are a `token_tree` too (`attribute` owns it), and
# inside a macro body an attribute is raw tokens: `#` (or `#!`) and a `[...]`
# group. Neither holds calls (issue #2541).
TS_RS_ATTRIBUTE = "attribute"
TS_RS_TOKEN_HASH = "#"
TS_RS_TOKEN_BANG = "!"
TS_RS_TOKEN_BRACKET_OPEN = "["
# `s.field` is a field_expression; `arr[i]` an index_expression. Inert for I/O
# (Rust env access is a call), wired for correctness and future value sinks.
TS_RS_INDEX_EXPRESSION = "index_expression"
RS_FIELD_FIELD = "field"
RS_FIELD_INDEX = "index"

# Rust node types for local-variable type inference (receiver-dispatch)
TS_RS_LET_DECLARATION = "let_declaration"
TS_RS_PARAMETER = "parameter"
TS_RS_SELF_PARAMETER = "self_parameter"
TS_RS_REFERENCE_PATTERN = "reference_pattern"
TS_RS_REF_PATTERN = "ref_pattern"
TS_RS_MUT_PATTERN = "mut_pattern"
TS_RS_MUTABLE_SPECIFIER = "mutable_specifier"
# A function's own parameter list (a closure's is `closure_parameters`) and
# the C-variadic `...` a foreign declaration may end it with.
TS_RS_PARAMETERS = "parameters"
TS_RS_VARIADIC_PARAMETER = "variadic_parameter"
# `<S as Trait>` in a qualified path call `<S as Trait>::m(&s)`.
TS_RS_BRACKETED_TYPE = "bracketed_type"
TS_RS_STRUCT_EXPRESSION = "struct_expression"
TS_RS_FIELD_DECLARATION_LIST = "field_declaration_list"
TS_RS_FIELD_DECLARATION = "field_declaration"
TS_RS_VISIBILITY_MODIFIER = "visibility_modifier"
# The syntax around a `pub(...)` restriction; what is left names its scope:
# `crate`, `self`, `super`, or the path after `in`.
RS_VISIBILITY_SYNTAX_TOKENS = frozenset({"pub", "(", ")", "in"})
# The fn records whose declared visibility is their own: a `fn` item and an
# `extern` block's declaration. A trait's signatures are methods, as
# visible as their trait.
RS_VISIBILITY_FN_TYPES = frozenset({TS_RS_FUNCTION_ITEM, TS_RS_FUNCTION_SIGNATURE_ITEM})
TS_RS_FIELD_IDENTIFIER = "field_identifier"
TS_RS_MATCH_EXPRESSION = "match_expression"
TS_RS_MATCH_ARM = "match_arm"
TS_RS_IF_EXPRESSION = "if_expression"
# `&s` / `&mut s`: a borrow is value-preserving, unwrapped by the lean flow
# walk so the referent's taint carries through (issue #714).
TS_RS_REFERENCE_EXPRESSION = "reference_expression"
TS_RS_FOR_EXPRESSION = "for_expression"
TS_RS_LET_CONDITION = "let_condition"
TS_RS_TYPE_BINDING = "type_binding"
TS_RS_WHILE_EXPRESSION = "while_expression"
TS_RS_LOOP_EXPRESSION = "loop_expression"
# A Rust call node whose callee is descended for chain flattening: a plain call
# or a turbofish generic_function (`f::<T>()`).
RS_CALL_OR_GENERIC_FN = (TS_RS_CALL_EXPRESSION, TS_GENERIC_FUNCTION)
TS_RS_GENERIC_TYPE_WITH_TURBOFISH = "generic_type_with_turbofish"
# A constructor path with type arguments: `Tree::<u8>::Leaf`'s qualifier,
# `Wrapper::<u8> { .. }`'s name, `Pair::<u8>(..)`'s callee.
RS_GENERIC_CONSTRUCTOR_PATHS = (
    TS_GENERIC_TYPE,
    TS_RS_GENERIC_TYPE_WITH_TURBOFISH,
    TS_GENERIC_FUNCTION,
)
TS_RS_TUPLE_STRUCT_PATTERN = "tuple_struct_pattern"
TS_RS_TYPE_ARGUMENTS = "type_arguments"
TS_RS_TRY_EXPRESSION = "try_expression"
TS_RS_FIELD_EXPRESSION = "field_expression"
# Result-unwrapping method names: `File::open(p)?` / `.unwrap()` / `.expect(..)`
# all yield the inner handle, so the I/O handle binder unwraps through them.
RS_RESULT_UNWRAP_METHODS = frozenset({"unwrap", "expect"})
# Value-preserving conversion methods: `s.as_bytes()`, `.as_str()`, `.clone()`,
# `.to_vec()`, ... return a view/copy of the receiver's data, so a tainted
# receiver stays tainted through them (`f.write_all(s.as_bytes())`). Methods that
# derive an UNRELATED value (`.len()`, `.is_empty()`) are deliberately excluded so
# taint is not over-propagated (issue #1204).
RS_VALUE_PRESERVING_METHODS = frozenset(
    {
        "as_bytes",
        "as_bytes_mut",
        "as_str",
        "as_ref",
        "as_mut",
        "as_slice",
        "to_vec",
        "to_owned",
        "to_string",
        "into_bytes",
        "into_string",
        "clone",
    }
)
# Methods a tainted value passes through unchanged: Result unwrapping AND
# value-preserving conversions. The flow walk recurses a method receiver ONLY
# through these, so a terminal method returning an unrelated value (`.len()`,
# `.count()`) never propagates the receiver's taint (issue #1204).
RS_TAINT_TRANSPARENT_METHODS = RS_RESULT_UNWRAP_METHODS | RS_VALUE_PRESERVING_METHODS
TS_RS_FIELD_PATH = "path"
TS_RS_TOKEN_DOT = "."
# A receiver/chain base that is a plain identifier or the `self` keyword (used
# both for macro-token receiver reconstruction and value-chain base flattening).
RS_IDENT_OR_SELF = (TS_IDENTIFIER, KEYWORD_SELF)
RS_MACRO_RECEIVER_TYPES = RS_IDENT_OR_SELF
# The tokens that join a callee to its receiver or path in a macro body
# (`server . run`, `Config :: load`), and the segments a `::` path takes
# (`Self` is an identifier token; `crate`, `super`, `self` are keywords).
RS_MACRO_CHAIN_SEPARATORS = (TS_RS_TOKEN_DOT, TS_RS_TOKEN_SCOPE)
# How far each token moves the nesting of a turbofish's generic arguments in a
# macro token stream, where `Vec<Vec<u8>>` closes with one `>>` token.
RS_MACRO_ANGLE_DEPTH = {"<": 1, ">": -1, ">>": -2}
RS_MACRO_PATH_SEGMENT_TYPES = (TS_IDENTIFIER, KEYWORD_SELF, TS_RS_CRATE, KEYWORD_SUPER)
# Rust `Self` return type resolves to the enclosing impl target.
RS_SELF_TYPE = "Self"
# A bodied fn around a persisted return annotation, so the text parses back
# into the `return_type` node the extraction at parse time reads (issue #2559).
RS_RETURN_TYPE_STUB = "fn stub() -> {annotation} {{}}"
# Transparent smart pointers that auto-deref to their inner type: a method call
# on the pointer dispatches to the inner type's method, so strip them from any
# type name (receiver OR return) to reach the real type.
RS_DEREF_WRAPPERS = frozenset({"Arc", "Rc", "Box", "Pin"})
# Guard containers that do NOT deref-coerce: the inner value is only reachable
# through a lock/borrow guard accessor. Stripped to the inner type ONLY in field
# extraction (the field is nearly always via a lock chain, e.g.
# `self.shared.state.lock().unwrap()`); a bare local/param/return guard type is
# preserved so a direct wrapper call (`m.is_poisoned()`) is not mis-resolved.
RS_GUARD_WRAPPERS = frozenset({"Mutex", "RwLock", "RefCell", "Cell"})
# Result<T>/Option<T>: stripped to their inner T only for a RETURN type (the
# value a `?`/`.unwrap()` yields). NOT stripped for a receiver type, where a
# method call `opt.map(..)` dispatches to Option itself.
RS_RESULT_WRAPPERS = frozenset({"Result", "Option"})
# Full strip set for return types (deref pointers + Result/Option unwrap).
RS_RETURN_STRIP_WRAPPERS = RS_DEREF_WRAPPERS | RS_RESULT_WRAPPERS
TS_RS_REFERENCE_TYPE = "reference_type"
TS_RS_POINTER_TYPE = "pointer_type"
# Trait-object and impl-Trait wrappers: `dyn Svc` / `impl Svc` / `dyn Svc + Send`.
# The trait IS the value's static type (a method call dispatches through it), so
# type walkers descend through these to the trait name, like the Java
# interface-receiver design.
TS_RS_DYNAMIC_TYPE = "dynamic_type"
TS_RS_ABSTRACT_TYPE = "abstract_type"
TS_RS_BOUNDED_TYPE = "bounded_type"
# A parenthesized type (`&(dyn Svc + Send)`) parses as tuple_type; only a
# single-element one is grouping (a real tuple has no single bare type).
TS_RS_TUPLE_TYPE = "tuple_type"
# Node types that can stand for a Rust return/field type. Reference/pointer
# wrappers (`&Frame`, `*const T`) let a generic inner argument (`Result<&Frame>`)
# and a bare `-> &Frame` descend to the referent; dyn/impl/bounded wrappers let a
# trait-object type descend to its trait.
RS_RETURN_TYPE_NODE_TYPES = (
    TS_TYPE_IDENTIFIER,
    TS_RS_PRIMITIVE_TYPE,
    TS_GENERIC_TYPE,
    TS_RS_SCOPED_TYPE_IDENTIFIER,
    TS_RS_REFERENCE_TYPE,
    TS_RS_POINTER_TYPE,
    TS_RS_DYNAMIC_TYPE,
    TS_RS_ABSTRACT_TYPE,
    TS_RS_BOUNDED_TYPE,
    TS_RS_TUPLE_TYPE,
)
# Wrapper-passthrough methods: they return the receiver's own (inner) type, so
# a call-bound local keeps its type across them (`Type::mk().unwrap().m()`).
RS_IDENTITY_METHODS = frozenset(
    {
        "unwrap",
        "expect",
        "clone",
        "unwrap_or_default",
        "to_owned",
        "borrow",
        "borrow_mut",
        "as_ref",
        "as_mut",
        "as_deref",
        "as_deref_mut",
    }
)
# Guard accessors: called on a guard container (Mutex/RwLock/RefCell) to obtain a
# guard that derefs to the inner type. In a receiver chain, one immediately after
# a guard-wrapped field unwraps the wrapper to its inner type (recorded in
# class_field_guard_inner), the only sound unwrap point, since guard containers
# do not deref-coerce.
RS_GUARD_ACCESSORS = frozenset(
    {"lock", "read", "write", "try_lock", "borrow", "borrow_mut"}
)

RS_IDENTIFIER_TYPES = (TS_IDENTIFIER, TS_TYPE_IDENTIFIER)
RS_SCOPED_TYPES = (TS_SCOPED_IDENTIFIER, TS_RS_SCOPED_TYPE_IDENTIFIER)
RS_PATH_KEYWORDS = (TS_RS_CRATE, KEYWORD_SUPER, KEYWORD_SELF)

RS_USE_LIST_DELIMITERS = frozenset({"{", "}", ","})

RS_ENCODING_UTF8 = "utf8"

RS_WILDCARD_PREFIX = "*"
# Marks a `use path::{self}` entry, whose name the base path supplies rather
# than the source. Rust keeps types and values in separate namespaces while
# the import map holds one slot per name, so such a binding is WEAK: it never
# displaces a name another `use` in the same scope already claimed (#1054).
# No Rust identifier can contain the marker character.
RS_SELF_MODULE_PREFIX = "@"

RS_FIELD_ARGUMENT = "argument"

# Cargo target layout (issue #1007 crate-root discovery). Auto-target
# directories root every .rs file directly inside them; explicit target
# `path` overrides in the manifest sections below root the named file
# wherever it sits. Entry stems never root themselves as file targets.
RS_AUTO_TARGET_DIRS = frozenset({"examples", "tests", "benches"})
RS_BIN_DIR = "bin"
RS_BUILD_STEM = "build"
RS_ENTRY_STEMS = frozenset({"lib", "main", "mod"})
RS_MANIFEST_TARGET_SECTIONS = ("bin", "lib", "example", "test", "bench")
RS_MANIFEST_PATH_KEY = "path"
RS_MANIFEST_PACKAGE_KEY = "package"
RS_MANIFEST_BUILD_KEY = "build"
RS_MANIFEST_AUTOLIB_KEY = "autolib"
RS_MANIFEST_AUTOBINS_KEY = "autobins"
RS_MANIFEST_AUTOEXAMPLES_KEY = "autoexamples"
RS_MANIFEST_AUTOTESTS_KEY = "autotests"
RS_MANIFEST_AUTOBENCHES_KEY = "autobenches"
RS_MANIFEST_AUTO_KEYS = (
    RS_MANIFEST_AUTOLIB_KEY,
    RS_MANIFEST_AUTOBINS_KEY,
    RS_MANIFEST_AUTOEXAMPLES_KEY,
    RS_MANIFEST_AUTOTESTS_KEY,
    RS_MANIFEST_AUTOBENCHES_KEY,
)
RS_AUTO_DIR_KEYS = {
    "examples": RS_MANIFEST_AUTOEXAMPLES_KEY,
    "tests": RS_MANIFEST_AUTOTESTS_KEY,
    "benches": RS_MANIFEST_AUTOBENCHES_KEY,
}
# Candidate locations of a PATHLESS manifest target table, matched against
# the files that actually exist (cargo errors on an ambiguous pair, so only
# a single existing candidate resolves). [lib] is fixed at src/lib.rs; a bin
# whose name equals the package name may be src/main.rs.
RS_DEFAULT_LIB_PATH = "src/lib.rs"
RS_DEFAULT_MAIN_PATH = "src/main.rs"
RS_MANIFEST_BIN_SECTION = "bin"
RS_MANIFEST_KIND_DIRS = {
    "bin": "src/bin",
    "example": "examples",
    "test": "tests",
    "bench": "benches",
}
RS_MANIFEST_WORKSPACE_KEY = "workspace"
RS_MANIFEST_MEMBERS_KEY = "members"
# A workspace member that is the root package itself, and its `./` prefix.
RS_CURRENT_DIR = "."
RS_CURRENT_DIR_PREFIX = "./"
RS_MANIFEST_NAME_KEY = "name"
RS_MANIFEST_LIB_SECTION = "lib"
RS_MANIFEST_DEP_SECTIONS = ("dependencies", "dev-dependencies", "build-dependencies")
RS_MANIFEST_TARGET_TABLE_KEY = "target"
# A dependency entry's source keys, and the registry an entry with none
# fetches from; root `[patch.<source>]` tables substitute per source.
RS_MANIFEST_GIT_KEY = "git"
RS_MANIFEST_REGISTRY_KEY = "registry"
RS_MANIFEST_REGISTRY_INDEX_KEY = "registry-index"
RS_MANIFEST_DEP_SOURCE_KEYS = (
    RS_MANIFEST_GIT_KEY,
    RS_MANIFEST_REGISTRY_INDEX_KEY,
    RS_MANIFEST_REGISTRY_KEY,
)
RS_MANIFEST_PATCH_KEY = "patch"
RS_MANIFEST_VERSION_KEY = "version"
RS_DEFAULT_REGISTRY = "crates-io"
# Crates shipped with the toolchain: external by construction, no
# manifest needed to know a use head naming one is outside the project.
RS_STDLIB_CRATES = frozenset({"std", "core", "alloc", "proc_macro"})

# Node labels a Rust qn segment carries when it is a TYPE the caller sits
# inside (an impl block), not an inline `mod`. An impl adds no module level,
# so `super::` inside a method counts from the file module's parent (#1093).
RS_TYPE_SCOPE_LABELS = frozenset(
    {
        NodeLabel.CLASS.value,
        NodeLabel.INTERFACE.value,
        NodeLabel.ENUM.value,
        NodeLabel.TYPE.value,
        NodeLabel.UNION.value,
    }
)

# Traits the Rust prelude puts in scope with no `use`: an impl naming one
# without importing it and without a same-named first-party declaration
# implements the standard trait, whose dispatch lives outside the graph
# (issue #1048). Marker traits with no methods are omitted as pointless.
RS_PRELUDE_TRAITS = frozenset(
    {
        "AsMut",
        "AsRef",
        "Clone",
        "Default",
        "DoubleEndedIterator",
        "Drop",
        "ExactSizeIterator",
        "Extend",
        "Fn",
        "FnMut",
        "FnOnce",
        "From",
        "FromIterator",
        "Into",
        "IntoIterator",
        "Iterator",
        "Ord",
        "PartialEq",
        "PartialOrd",
        "ToOwned",
        "ToString",
        "TryFrom",
        "TryInto",
    }
)
# Types the Rust prelude puts in scope with no `use`. A `Type::f()` path
# through one of them names std's associated function unless a first-party
# type of that name is in scope (issue #2543).
RS_PRELUDE_TYPES = frozenset({"Box", "Option", "Result", "String", "Vec"})
RS_STR_TYPE = "str"
RS_CHAR_TYPE = "char"
RS_BOOL_TYPE = "bool"
RS_BYTE_TYPE = "u8"
RS_NUMERIC_TYPES = frozenset(
    {
        "i8",
        "i16",
        "i32",
        "i64",
        "i128",
        "isize",
        RS_BYTE_TYPE,
        "u16",
        "u32",
        "u64",
        "u128",
        "usize",
        "f32",
        "f64",
    }
)
RS_PRIMITIVE_TYPES = RS_NUMERIC_TYPES | {RS_STR_TYPE, RS_CHAR_TYPE, RS_BOOL_TYPE}
# Every name a Rust scope holds from the prelude or the language itself.
RS_PRELUDE_NAMES = RS_PRELUDE_TYPES | RS_PRELUDE_TRAITS | RS_PRIMITIVE_TYPES
# Literal receivers of a Rust method call, as the call name spells them. A
# byte string (`b"..."`, `br#"..."#`) is a `[u8; N]` array, which no impl
# block is keyed by; a string (`"..."`, `r#"..."#`) is a `str`.
RS_BYTE_STRING_LITERAL = re.compile(r'^br?#*"')
RS_STRING_LITERAL = re.compile(r'^r?#*"')
RS_BYTE_LITERAL_PREFIX = "b'"
RS_CHAR_LITERAL_PREFIX = "'"
RS_BOOL_LITERALS = frozenset({"true", "false"})
# A numeric literal's type suffix (`1u32`, `2.5f64`); an unsuffixed one may
# be any numeric type.
RS_NUMERIC_SUFFIX = re.compile(
    r"(?:i8|i16|i32|i64|i128|isize|u8|u16|u32|u64|u128|usize|f32|f64)$"
)

# Iterator-adaptor closure typing (issue #1045): a closure argument of one
# of these adaptors receives the sequence's element (by value or
# reference, indistinguishable for method binding), so its parameter can
# type from the iterated collection's element type.
RS_ITER_ADAPTORS = frozenset(
    {
        "map",
        "filter",
        "for_each",
        "inspect",
        "take_while",
        "skip_while",
        "filter_map",
        "find",
        "position",
        "any",
        "all",
    }
)
# Chain hops between the collection and the adaptor that preserve the
# element type. Element-changing adaptors (enumerate, zip, flat_map) are
# deliberately absent: crossing one loses the element.
RS_ITER_NEUTRAL_HOPS = frozenset(
    {"iter", "into_iter", "iter_mut", "by_ref", "rev", "cloned", "copied", "filter"}
)
# Sequence containers whose FIRST generic argument is the element type.
RS_ELEMENT_CONTAINERS = frozenset({"Vec", "VecDeque"})
RS_ITER_TYPES = frozenset({"Iter", "IterMut", "IntoIter"})
RS_ITER_TRAIT = "Iterator"
RS_ITER_ITEM = "Item"
RS_ITER_NEXT = "next"
RS_PAYLOAD_VARIANTS = {"Option": "Some", "Result": "Ok"}
RS_ITER_MAP = "map"
RS_ITER_COLLECT = "collect"
TS_RS_ARRAY_TYPE = "array_type"
RS_FIELD_ELEMENT = "element"
# Rust spells a `return x;` node return_expression, NOT return_statement:
# the shared TS_RETURN_STATEMENT never matches it (issue #1365).
TS_RS_RETURN_EXPRESSION = "return_expression"

# `self: Box<Self>`: the receiver spelt as a typed `parameter` whose pattern
# is the `self` node rather than a `self_parameter`.
TS_RS_SELF = "self"
# An enum body and its variants (issue #1807).
TS_RS_ENUM_VARIANT_LIST = "enum_variant_list"
TS_RS_ORDERED_FIELD_DECLARATION_LIST = "ordered_field_declaration_list"
# Patterns that wrap a binding without changing what it names: `ref s`,
# `ref mut s`, `mut s`, `&s` (issue #2923).
RS_BINDING_WRAPPER_PATTERNS = frozenset(
    {TS_RS_REF_PATTERN, TS_RS_MUT_PATTERN, TS_RS_REFERENCE_PATTERN}
)
TS_RS_ENUM_VARIANT = "enum_variant"
