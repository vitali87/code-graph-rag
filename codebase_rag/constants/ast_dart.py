# Dart tree-sitter node types.
# The tree-sitter-dart grammar splits a function/method into a `*_signature`
# node and a sibling `function_body` (no single node spans both), and has no
# call-expression node (calls are an identifier plus a following
# `argument_part`/`selector`). cgr captures the signature nodes and derives
# spans from the sibling body.

# Call-site nodes: the grammar has no call-expression node; an invocation is
# whatever selector chain precedes a `selector` holding an `argument_part`
# (`f(x)` = identifier + selector(argument_part); `a.b()` = identifier +
# selector(.b) + selector(argument_part)). A cascade (`obj..m()`) holds its
# argument_part directly inside the `cascade_section`.
TS_DART_SELECTOR = "selector"
TS_DART_ARGUMENT_PART = "argument_part"
# Inside an argument_part: `arguments` holds `argument` wrappers for
# positional values and `named_argument` (label + expression) for named ones.
TS_DART_ARGUMENTS = "arguments"
TS_DART_ARGUMENT = "argument"
TS_DART_NAMED_ARGUMENT = "named_argument"
TS_DART_LABEL = "label"
# First-class value containers in argument position: `handlers: [a, b]` and
# `{...}` literals hold tear-offs one level down. Dart's ternary shares
# Python's `conditional_expression` node TYPE but orders operands
# [condition, consequence, alternative], not [body, condition, alternative].
TS_DART_LIST_LITERAL = "list_literal"
# `await expr` parses as unary_expression > await_expression > chain; the
# awaited value carries the chain's taint and handle (issue #1224).
TS_DART_UNARY_EXPRESSION = "unary_expression"
TS_DART_AWAIT_EXPRESSION = "await_expression"
TS_DART_SET_OR_MAP_LITERAL = "set_or_map_literal"
# Inside a set_or_map_literal: a MAP entry is a `pair` whose `value` field
# holds the stored expression; `type_arguments` (`<String, T>{...}`) carry
# types, never values.
TS_DART_PAIR = "pair"
TS_DART_TYPE_ARGUMENTS = "type_arguments"
TS_DART_CASCADE_SECTION = "cascade_section"
TS_DART_CASCADE_SELECTOR = "cascade_selector"
TS_DART_UNCONDITIONAL_ASSIGNABLE_SELECTOR = "unconditional_assignable_selector"
TS_DART_CONDITIONAL_ASSIGNABLE_SELECTOR = "conditional_assignable_selector"
TS_DART_THIS = "this"
TS_DART_SUPER = "super"
TS_DART_IDENTIFIER = "identifier"
# Constructions the grammar DOES give a node: `new X(...)` and `const X(...)`
# hold a type_identifier, optional type_arguments, an `identifier` for a
# named constructor and `arguments`; `X<T>.named(...)` is a
# constructor_invocation with the same children. A bare `X(...)` or
# `X<T, U>(...)` stays a selector chain (issue #2010).
TS_DART_NEW_EXPRESSION = "new_expression"
TS_DART_CONST_OBJECT_EXPRESSION = "const_object_expression"
TS_DART_CONSTRUCTOR_INVOCATION = "constructor_invocation"
DART_CONSTRUCTION_NODE_TYPES = frozenset(
    {
        TS_DART_NEW_EXPRESSION,
        TS_DART_CONST_OBJECT_EXPRESSION,
        TS_DART_CONSTRUCTOR_INVOCATION,
    }
)
# A bare call with ONE simple type argument (`Box<int>(1)`) is parsed as a
# chained comparison: relational_expression(relational_expression(X < T),
# >, parenthesized_expression). Dart forbids chaining relational operators,
# so that shape can only be a generic invocation (issues #2010, #2015).
TS_DART_RELATIONAL_EXPRESSION = "relational_expression"
TS_DART_RELATIONAL_OPERATOR = "relational_operator"
TS_DART_PARENTHESIZED_EXPRESSION = "parenthesized_expression"
DART_ANGLE_OPEN = "<"
DART_ANGLE_CLOSE = ">"

DART_CALL_QUERY = """
(selector (argument_part)) @call
(cascade_section (argument_part)) @call
(new_expression) @call
(const_object_expression) @call
(constructor_invocation) @call
(relational_expression
  (relational_expression)
  (relational_operator)
  (parenthesized_expression)) @call
"""

# Declaration shapes for receiver typing: a class field is
# declaration(type_identifier, initialized_identifier_list); a body local is
# initialized_variable_definition (leading type_identifier declared, or
# inferred_type plus construction initializer); a parameter is
# formal_parameter(type_identifier, identifier).
TS_DART_CLASS_BODY = "class_body"
TS_DART_BLOCK = "block"
# Local binders beyond plain declarations: a for-in loop variable is the
# FIRST identifier of for_loop_parts (the second is the iterable), catch
# parameters bind every identifier, and a pattern declaration binds the
# identifiers inside its *_pattern subtree. Their enclosing statements bound
# the shadow scope.
TS_DART_FOR_STATEMENT = "for_statement"
TS_DART_FOR_LOOP_PARTS = "for_loop_parts"
TS_DART_TRY_STATEMENT = "try_statement"
TS_DART_CATCH_PARAMETERS = "catch_parameters"
TS_DART_PATTERN_VARIABLE_DECLARATION = "pattern_variable_declaration"
DART_PATTERN_NODE_SUFFIX = "_pattern"
# The grammar's flat operator nodes (additive_expression, if_null_expression,
# logical_and_expression, ...) share this suffix; a low-precedence operator
# swallows a trailing ternary as its LAST named child.
DART_EXPRESSION_NODE_SUFFIX = "_expression"
TS_DART_FUNCTION_EXPRESSION = "function_expression"
TS_DART_FUNCTION_EXPRESSION_BODY = "function_expression_body"
TS_DART_LOCAL_FUNCTION_DECLARATION = "local_function_declaration"

# Nodes opening their OWN variable scope: the local-type walk must not descend,
# or a nested function's same-named local conflict-drops the outer binding.
DART_NESTED_SCOPE_NODE_TYPES = frozenset(
    {
        TS_DART_FUNCTION_EXPRESSION,
        TS_DART_LOCAL_FUNCTION_DECLARATION,
    }
)
TS_DART_INITIALIZED_IDENTIFIER_LIST = "initialized_identifier_list"
TS_DART_STATIC_FINAL_DECLARATION_LIST = "static_final_declaration_list"
TS_DART_STATIC_FINAL_DECLARATION = "static_final_declaration"
TS_DART_CONST_BUILTIN = "const_builtin"
TS_DART_FINAL_BUILTIN = "final_builtin"
TS_DART_LATE = "late"
TS_DART_INITIALIZED_IDENTIFIER = "initialized_identifier"
TS_DART_INITIALIZED_VARIABLE_DEFINITION = "initialized_variable_definition"
TS_DART_FORMAL_PARAMETER = "formal_parameter"

# FLOWS_TO lean-walk node types (issue #1173). Dart has no call-expression node:
# calls/members/bindings are flat sibling `selector` chains reconstructed by the
# dart/utils.py helpers (dart_call_name, dart_member_read_name, dart_body_node).
TS_DART_STRING_LITERAL = "string_literal"
TS_DART_INDEX_SELECTOR = "index_selector"
TS_DART_ASSIGNMENT_EXPRESSION = "assignment_expression"
TS_DART_EXPRESSION_STATEMENT = "expression_statement"
TS_DART_LOCAL_VARIABLE_DECLARATION = "local_variable_declaration"
TS_DART_ASSIGNABLE_EXPRESSION = "assignable_expression"
TS_DART_FORMAL_PARAMETER_LIST = "formal_parameter_list"
TS_DART_SWITCH_STATEMENT_CASE = "switch_statement_case"
TS_DART_SWITCH_STATEMENT_DEFAULT = "switch_statement_default"
TS_DART_TEMPLATE_SUBSTITUTION = "template_substitution"
# The bare `$name` interpolation form wraps its name in this node type.
TS_DART_IDENTIFIER_DOLLAR_ESCAPED = "identifier_dollar_escaped"
# `[String m]` (optional positional) and `{String? m}` (named) both wrap their
# `formal_parameter`s in an `optional_formal_parameters` node (issue #1173).
TS_DART_OPTIONAL_FORMAL_PARAMETERS = "optional_formal_parameters"

# Type/class-like declarations (all captured as @class)
TS_DART_CLASS_DEFINITION = "class_definition"
TS_DART_MIXIN_DECLARATION = "mixin_declaration"
TS_DART_ENUM_DECLARATION = "enum_declaration"
# An enum's constants (issue #2583), plain or enhanced: `earth(1.0)` is still
# one `enum_constant`; constructors, fields and methods are other body nodes.
TS_DART_ENUM_BODY = "enum_body"
TS_DART_ENUM_CONSTANT = "enum_constant"
TS_DART_EXTENSION_DECLARATION = "extension_declaration"
TS_DART_EXTENSION_TYPE_DECLARATION = "extension_type_declaration"

# Dart privacy is lexical: a leading underscore marks a library-private
# symbol; every other name is public. Export detection walks the enclosing
# type chain, so a public member of a private type is still unreachable.
DART_PRIVATE_PREFIX = "_"
DART_TYPE_DECLARATION_NODE_TYPES = frozenset(
    {
        TS_DART_CLASS_DEFINITION,
        TS_DART_MIXIN_DECLARATION,
        TS_DART_ENUM_DECLARATION,
        TS_DART_EXTENSION_DECLARATION,
        TS_DART_EXTENSION_TYPE_DECLARATION,
    }
)

# Function/method signature nodes (all captured as @function)
TS_DART_FUNCTION_SIGNATURE = "function_signature"
TS_DART_GETTER_SIGNATURE = "getter_signature"
TS_DART_SETTER_SIGNATURE = "setter_signature"
TS_DART_FACTORY_CONSTRUCTOR_SIGNATURE = "factory_constructor_signature"
TS_DART_CONSTRUCTOR_SIGNATURE = "constructor_signature"
TS_DART_CONSTANT_CONSTRUCTOR_SIGNATURE = "constant_constructor_signature"

# Wrappers whose sibling `function_body` completes a captured signature's span:
# `method_signature` wraps class members, `declaration` wraps constructors; a
# signature under either takes the wrapper's following `function_body` sibling.
TS_DART_METHOD_SIGNATURE = "method_signature"
TS_DART_DECLARATION = "declaration"
TS_DART_FUNCTION_BODY = "function_body"

# `@override`-style metadata: a preceding SIBLING of the (wrapped)
# signature, not a child, so the highlights walk collects it explicitly.
TS_DART_ANNOTATION = "annotation"
# The decorator string as captured on Method nodes; when the enclosing class
# has an external base, a method carrying it is framework-invoked and roots
# the dead-code walk.
DART_OVERRIDE_ANNOTATION = "@override"

# Module and import/directive nodes
TS_DART_PROGRAM = "program"
TS_DART_IMPORT_OR_EXPORT = "import_or_export"
TS_DART_PART_DIRECTIVE = "part_directive"
TS_DART_PART_OF_DIRECTIVE = "part_of_directive"
# `export '...';` sits under `import_or_export` as this child; with a
# `part` directive it is how a library exposes ANOTHER file's names to
# its importers (issue #2482).
TS_DART_LIBRARY_EXPORT = "library_export"
TS_DART_URI = "uri"
TS_DART_IDENTIFIER_LIST = "dotted_identifier_list"

# Inheritance clause nodes: `extends A`, `with M`, `implements I`, `on T`.
TS_DART_SUPERCLASS = "superclass"
TS_DART_MIXINS = "mixins"
TS_DART_INTERFACES = "interfaces"
TS_DART_TYPE_IDENTIFIER = "type_identifier"

# `import '...' as name;` alias
TS_DART_IMPORT_SPECIFICATION = "import_specification"
DART_IMPORT_ALIAS_KEYWORD = "as"
# `show A, B` / `hide C` after a directive's URI: the keyword is the
# combinator's first child, the names it lists are its identifiers.
TS_DART_COMBINATOR = "combinator"
TS_DART_SHOW = "show"

# URI scheme prefixes distinguishing external (dart:/package:) from
# first-party (relative path) imports.
DART_SCHEME_DART = "dart:"
DART_SCHEME_PACKAGE = "package:"
DART_QUOTE_CHARS = "'\""
DART_EXT = ".dart"
# A `package:<name>/<path>` import names `<path>` under the `lib/` beside the
# pubspec whose top-level `name:` is `<name>` (issue #3278). The name is a
# Dart identifier, optionally quoted, optionally followed by a comment.
DART_PACKAGE_LIB_DIR = "lib"
DART_PUBSPEC_NAME_PATTERN = (
    r"^name:[ \t]*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?[ \t]*(?:#.*)?$"
)

# Node types whose captured signature needs the sibling-body span fix.
DART_SIGNATURE_TYPES = frozenset(
    {
        TS_DART_FUNCTION_SIGNATURE,
        TS_DART_GETTER_SIGNATURE,
        TS_DART_SETTER_SIGNATURE,
        TS_DART_FACTORY_CONSTRUCTOR_SIGNATURE,
        TS_DART_CONSTRUCTOR_SIGNATURE,
        TS_DART_CONSTANT_CONSTRUCTOR_SIGNATURE,
    }
)
DART_SIGNATURE_WRAPPERS = frozenset({TS_DART_METHOD_SIGNATURE, TS_DART_DECLARATION})

# Constructor clauses between the signature and the body: `: this(...)` /
# `: this.named(...)` is a `redirection`; `: super(...)`, field initializers
# and asserts are `initializer_list_entry` nodes under `initializers`. Both
# sit BESIDE the signature inside its wrapper, so neither the signature nor
# the sibling body spans them, and neither holds a selector call node: the
# delegated-to constructor is named by a `this`/`super` keyword child, an
# optional `identifier` and the `arguments` (issue #2482).
TS_DART_REDIRECTION = "redirection"
TS_DART_INITIALIZERS = "initializers"
TS_DART_INITIALIZER_LIST_ENTRY = "initializer_list_entry"
DART_CONSTRUCTOR_CLAUSE_TYPES = frozenset({TS_DART_REDIRECTION, TS_DART_INITIALIZERS})
DART_CONSTRUCTOR_DELEGATION_TYPES = frozenset(
    {TS_DART_REDIRECTION, TS_DART_INITIALIZER_LIST_ENTRY}
)

# `extension E on T { ... }` names its extended type after this keyword
# token; the call resolver reaches E's members through a `T` receiver.
DART_EXTENSION_ON_KEYWORD = "on"
# `class C extends B with M`: the `superclass` node names B after this
# keyword token; only B declares constructors a `: super(...)` can run.
DART_EXTENDS_KEYWORD = "extends"

# Constructor signatures whose grammar `name` field is the CLASS identifier,
# not the declared name: `C.named` must take its LAST bare identifier or every
# named constructor collapses into a duplicate of the default one.
DART_CONSTRUCTOR_SIGNATURE_TYPES = frozenset(
    {
        TS_DART_CONSTRUCTOR_SIGNATURE,
        TS_DART_CONSTANT_CONSTRUCTOR_SIGNATURE,
        TS_DART_FACTORY_CONSTRUCTOR_SIGNATURE,
    }
)

# `C(this.x)`: an initialising formal, named after the field it assigns.
TS_DART_CONSTRUCTOR_PARAM = "constructor_param"
# Keywords that may precede a formal parameter's type and are not part of it.
DART_PARAMETER_MODIFIERS = frozenset({"final", "const", "var", "covariant"})

# `C(super.x)`: an initialising formal forwarded to the superclass constructor.
TS_DART_SUPER_FORMAL_PARAMETER = "super_formal_parameter"

# The static type that opts out of typing: a `dynamic p` has no type a
# member call on it can resolve through.
DART_DYNAMIC_TYPE = "dynamic"

DART_ITERABLE_TYPES = frozenset({"List", "Iterable", "Set"})
