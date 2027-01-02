# JavaScript/TypeScript tree-sitter node types, queries, and captures.

from .ast_nodes import (
    TS_CLASS_DECLARATION,
    TS_INTERFACE_DECLARATION,
    TS_PARENTHESIZED_EXPRESSION,
    TS_TYPE_ALIAS_DECLARATION,
)

TS_LOCALS_PATTERN = """
; Variable definitions (TypeScript has multiple declaration types)
(variable_declarator name: (identifier) @local.definition)
(lexical_declaration (variable_declarator name: (identifier) @local.definition))
(variable_declaration (variable_declarator name: (identifier) @local.definition))

; Function definitions
(function_declaration name: (identifier) @local.definition)

; Class definitions (uses type_identifier for class names)
(class_declaration name: (type_identifier) @local.definition)

; Variable references
(identifier) @local.reference
"""


# TypeScript's CommonJS export (`export = value`) is an export_statement whose
# token after `export` is `=`.
TS_EXPORT_ASSIGNMENT_TOKEN = "="
IMPORT_EXPORT_ASSIGNMENT_SUFFIX = ".="
# A type-only export (`export type { T }`, `export interface I`) is erased at
# runtime, so it says nothing about the module's value exports.
TS_TYPE_ONLY_TOKEN = "type"
TS_TYPE_ONLY_EXPORT_DECLARATIONS = frozenset(
    {TS_INTERFACE_DECLARATION, TS_TYPE_ALIAS_DECLARATION}
)
# What a `createRequire` loader resolves from: the module's own file when it
# is given `import.meta.url`, `import.meta.filename` or CommonJS's
# `__filename`, or the file a `new URL("../plugins/entry.js",
# import.meta.url)` names. `import.meta`'s first token tells it from the
# other meta property, `new.target`.
TS_JS_IMPORT_META_KEYWORD = "import"
TS_JSX_OPENING_ELEMENT = "jsx_opening_element"

# TS "cast" wrappers transparent for reference resolution: `x as T`,
# `x satisfies T`, and non-null `x!`. Their first named child is the wrapped
# value, so unwrapping reaches the referenced expression
# (`persistImpl as unknown as Persist`).
TS_AS_EXPRESSION = "as_expression"
TS_SATISFIES_EXPRESSION = "satisfies_expression"
TS_NON_NULL_EXPRESSION = "non_null_expression"
TS_CAST_WRAPPER_TYPES = frozenset(
    {TS_AS_EXPRESSION, TS_SATISFIES_EXPRESSION, TS_NON_NULL_EXPRESSION}
)
# The angle-bracket cast `<T>x`: transparent too, but its value is its LAST
# named child (the first is the type, held in its type_arguments).
TS_TYPE_ASSERTION = "type_assertion"

# JS/TS ingest node types
TS_PAIR = "pair"
TS_OBJECT = "object"
TS_TEMPLATE_STRING = "template_string"
TS_TEMPLATE_SUBSTITUTION = "template_substitution"
TS_ARRAY = "array"
# Literal values no call can run on (`export default { ... }`), as Python's
# `name = None` is.
JS_LITERAL_VALUE_TYPES = frozenset(
    {
        TS_OBJECT,
        TS_ARRAY,
        TS_TEMPLATE_STRING,
        "string",
        "number",
        "regex",
        "true",
        "false",
        "null",
        "undefined",
    }
)

TS_FUNCTION_EXPRESSION = "function_expression"
# The `get` accessor keyword prefixing a getter `method_definition`
# (`get thing() {...}`); its presence marks the method as a property whose
# reads are member accesses, not invocations.
TS_GET_ACCESSOR_KEYWORD = "get"
TS_SET_ACCESSOR_KEYWORD = "set"
TS_ARROW_FUNCTION = "arrow_function"
TS_REQUIRED_PARAMETER = "required_parameter"
TS_OPTIONAL_PARAMETER = "optional_parameter"
# TypeScript `this` pseudo-parameter (`function f(this: T, ...)`): a type-only
# annotation, not a runtime argument, so it occupies no positional slot.
TS_THIS_PARAMETER = "this"
TS_ASSIGNMENT_PATTERN = "assignment_pattern"
TS_JS_ASSIGNMENT_EXPRESSION = "assignment_expression"
# A class field holding a value (`log = noop`); `name` is the property, `value`
# is the initializer. Used to reference a NAMED function a field binds.
TS_PUBLIC_FIELD_DEFINITION = "public_field_definition"
# `x += v` and friends: reads the old value AND writes the new one.
TS_JS_AUGMENTED_ASSIGNMENT_EXPRESSION = "augmented_assignment_expression"
# `x++` / `--x`: also a read-then-write; the operand is the `argument` field.
TS_JS_UPDATE_EXPRESSION = "update_expression"
TS_JS_FIELD_ARGUMENT = "argument"
TS_FIELD_PATTERN = "pattern"
TS_FIELD_PARAMETER = "parameter"
TS_FIELD_INITIALIZER = "initializer"
TS_CLASS_BODY = "class_body"

TS_PROPERTY_IDENTIFIER = "property_identifier"
# A quoted member's name is the string the runtime reads, so its escapes are
# decoded: `\uXXXX`, `\u{X}` and `\xXX` name a code point, a backslash before
# a line terminator continues the line, these letters stand for control
# characters, and any other escaped character is itself.
JS_HEX_ESCAPE_PREFIXES = frozenset({"u", "x"})
JS_LINE_CONTINUATIONS = frozenset({"\n", "\r\n", "\r", "\u2028", "\u2029"})
JS_CHAR_ESCAPES: dict[str, str] = {
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
    "0": "\0",
}
# Escapes name UTF-16 code units, so a surrogate pair joins into one character.
JS_STRING_ENCODING = "utf-16"
# `[expr]` as an object-literal / class-member key.
TS_JS_COMPUTED_PROPERTY_NAME = "computed_property_name"
# The `(a, b = 1, ...rest)` parameter list of a function.
TS_JS_FORMAL_PARAMETERS = "formal_parameters"
# A class field in the JS grammar (`[k] = v` in a class body); TS spells it
# public_field_definition. Its key sits in the `property` field.
TS_JS_FIELD_DEFINITION = "field_definition"

JS_OBJECT_NAME = "Object"
# `Object.assign(module.exports, { Svc })` publishes the keys it copies.
JS_OBJECT_ASSIGN_METHOD = "assign"
# The other `Object` calls the CommonJS export reader models.
JS_OBJECT_FREEZE_METHOD = "freeze"
TS_JS_ASYNC_KEYWORD = "async"
JS_ARGUMENTS_NAME = "arguments"


# JS/TS control-flow node types + fields for the path-sensitive taint walk
# (issue #714 follow-up). Each if/else, loop, and try branch is evaluated against
# a COPY of the incoming taint state and unioned at the merge, so taint surviving
# on ANY path survives and a kill counts only when it happens on EVERY path. The
# values coincide with the Python grammar's but stay JS-scoped per the per-language
# constants convention.
TS_JS_IF_STATEMENT = "if_statement"
# Switch family: cases may fall through into the next case.
TS_JS_SWITCH_STATEMENT = "switch_statement"
TS_JS_SWITCH_CASE = "switch_case"
TS_JS_SWITCH_DEFAULT = "switch_default"
# `c ? a : b` (shared name with the Java grammar); C++ spells it
# conditional_expression.
TS_JS_TERNARY_EXPRESSION = "ternary_expression"
# tree-sitter-javascript parses `await (X)()` as a CALL to an identifier
# spelled `await` with X as its argument (the TS grammar does not); climbs
# treat that call as the transparent await it denotes.
JS_AWAIT_IDENTIFIER = "await"
# tree-sitter-typescript binds `await` / a unary operator tighter than a call
# with type arguments: `await f<T>(x)` is a call whose `function` is the
# await_expression `await f` (issue #2930).
TS_JS_AWAIT_EXPRESSION = "await_expression"
TS_JS_UNARY_EXPRESSION = "unary_expression"
JS_OPERATOR_LOGICAL_AND = "&&"
JS_OPERATOR_LOGICAL_OR = "||"
# Short-circuit operators whose result IS one of the operands, so a
# bind through them unions both operands' taints.
JS_SHORT_CIRCUIT_OPERATORS: frozenset[str] = frozenset(
    {JS_OPERATOR_LOGICAL_OR, "??", JS_OPERATOR_LOGICAL_AND}
)
# The computed-name leaf prefix of a well-known-symbol class member
# (`[Symbol.iterator]`, `[Symbol.toStringTag]`) as the definition pass
# registers it; user symbol keys register without the `Symbol.` path.
JS_WELL_KNOWN_SYMBOL_NAME_PREFIX = "[Symbol."
JS_COMPUTED_NAME_SUFFIX = "]"
JS_WELL_KNOWN_SYMBOL_BRACKET_PREFIX = "[Symbol["
JS_SYMBOL_FOR_PREFIX = "for("
# Registry symbols whose members RUNTIMES invoke themselves; an
# application-defined Symbol.for(...) key is reached only by visible code.
JS_RUNTIME_REGISTRY_SYMBOL_KEYS = frozenset(
    {
        "nodejs.util.inspect.custom",
        "nodejs.rejection",
    }
)
TS_JS_WHILE_STATEMENT = "while_statement"
TS_JS_FOR_STATEMENT = "for_statement"
TS_JS_FOR_IN_STATEMENT = "for_in_statement"
TS_JS_TRY_STATEMENT = "try_statement"
TS_JS_CATCH_CLAUSE = "catch_clause"
TS_JS_SWITCH_BODY = "switch_body"
# `for (var x of xs)` hoists x to the function; only this `kind` widens the
# loop binding's scope past the for statement itself.
TS_JS_VAR_KIND = "var"
TS_JS_FINALLY_CLAUSE = "finally_clause"
FIELD_ALTERNATIVE = "alternative"
FIELD_CONSEQUENCE = "consequence"

# JS/TS module system node types
TS_TYPE_ANNOTATION = "type_annotation"
TS_TYPE_IDENTIFIER = "type_identifier"
TS_PARENTHESIZED_TYPE = "parenthesized_type"
TS_FIELD_TYPE_ARGUMENTS = "type_arguments"
TS_JS_WITH_STATEMENT = "with_statement"
TS_CLASS_STATIC_BLOCK = "class_static_block"
TS_OBJECT_PATTERN = "object_pattern"
TS_ARRAY_PATTERN = "array_pattern"
TS_REST_PATTERN = "rest_pattern"
# `f(...xs)`: an argument passing as many values as `xs` holds.
# Bodiless TS declarations: an overload, an interface member, an abstract or
# ambient one. A call matches one of possibly several such signatures.
TS_SHORTHAND_PROPERTY_IDENTIFIER_PATTERN = "shorthand_property_identifier_pattern"
TS_SHORTHAND_PROPERTY_IDENTIFIER = "shorthand_property_identifier"
TS_PAIR_PATTERN = "pair_pattern"
# `{ a = dflt }` in a destructuring pattern: `left` binds, `right` is a READ.
TS_OBJECT_ASSIGNMENT_PATTERN = "object_assignment_pattern"
# `process.env.X` is a member_expression; `process.env['X']` a subscript, used
# to detect environment-variable reads (issue #714 process.env follow-up).
TS_SUBSCRIPT_EXPRESSION = "subscript_expression"
TS_FIELD_INDEX = "index"
TS_FUNCTION_DECLARATION = "function_declaration"
TS_GENERATOR_FUNCTION_DECLARATION = "generator_function_declaration"
TS_GENERATOR_FUNCTION = "generator_function"
# The values that make an object-literal `pair` a function definition
# (`arrowProp: () => 1`, `fnProp: function () {}`): its `key` is then the
# function's name token, which `rename` must rewrite (issue #2768).
JS_PAIR_FUNCTION_VALUE_TYPES = frozenset(
    {TS_ARROW_FUNCTION, TS_FUNCTION_EXPRESSION, TS_GENERATOR_FUNCTION}
)

# The callable-parameter scan (`parsers/utils.py`, and the tree bridge's port
# of it for the interface fingerprint): the scopes that capture an enclosing
# function's parameters, and the ones it never enters.
JS_TS_CALLABLE_CLOSURE_TYPES = frozenset(
    {TS_ARROW_FUNCTION, TS_FUNCTION_EXPRESSION, TS_FUNCTION_DECLARATION}
)
JS_TS_CALLABLE_OPAQUE_TYPES = frozenset({TS_CLASS_DECLARATION})
# A TypeScript parameter, whose name sits in its `pattern` field.
JS_TS_TYPED_PARAMETER_TYPES = frozenset({TS_REQUIRED_PARAMETER, TS_OPTIONAL_PARAMETER})

# Tree-sitter field names for module system
FIELD_FUNCTION = "function"
FIELD_KEY = "key"

# JS/TS module system keywords
JS_REQUIRE_KEYWORD = "require"
JS_EXPORTS_KEYWORD = "exports"
JS_MODULE_KEYWORD = "module"
# A `lexical_declaration`'s `kind`: only a `const` binding can never be
# reassigned, which is what lets a request URL fold its value (issue #2521).
JS_CONST_KEYWORD = "const"


# Inline-function evaluation checks (PR #2058).
TS_JS_YIELD_EXPRESSION = "yield_expression"
# Value nodes a call argument can be without running code, and the methods
# through which a function is called with an explicit receiver, for
# change_signature (issue #1908).
TS_JS_NUMBER = "number"
TS_JS_NULL = "null"
TS_JS_UNDEFINED = "undefined"
TS_JS_ACCESSOR_KEYWORDS = frozenset({"get", "set"})
JS_RECEIVER_METHODS = frozenset({"call", "apply"})
JS_ESCAPE_MARK = "\\"
JS_EVAL_NAME = "eval"
# The argument passed for a default a call skips: undefined even where the
# caller has bound the name `undefined` to something else.
JS_SKIPPED_ARGUMENT = "void 0"
# A function body opening with either of these, exactly as written, runs in
# strict mode, and JavaScript then refuses a default among its parameters.
JS_USE_STRICT_DIRECTIVES = frozenset({"'use strict'", '"use strict"'})
# How the structural check reads an `export default` value (#3312). An
# expression that evaluates to one of its operands, by that operand's index:
# the first for `(x)`, `x as T`, `x satisfies T`, `x!` and `f<T>`, the last
# for `<T>x`, `(a, x)` and `y = x`.
TS_SEQUENCE_EXPRESSION = "sequence_expression"
TS_INSTANTIATION_EXPRESSION = "instantiation_expression"
JS_VALUE_WRAPPER_OPERAND: dict[str, int] = {
    TS_PARENTHESIZED_EXPRESSION: 0,
    TS_AS_EXPRESSION: 0,
    TS_SATISFIES_EXPRESSION: 0,
    TS_NON_NULL_EXPRESSION: 0,
    TS_INSTANTIATION_EXPRESSION: 0,
    TS_TYPE_ASSERTION: -1,
    TS_SEQUENCE_EXPRESSION: -1,
    TS_JS_ASSIGNMENT_EXPRESSION: -1,
}
# Values no call can run on: a literal, or the primitive a unary or update
# operator yields.
JS_INERT_VALUE_TYPES = JS_LITERAL_VALUE_TYPES | {
    TS_JS_UNARY_EXPRESSION,
    TS_JS_UPDATE_EXPRESSION,
}
# The binary operators that yield one of their operands, not a primitive.
JS_OPERAND_OPERATORS = JS_SHORT_CIRCUIT_OPERATORS
