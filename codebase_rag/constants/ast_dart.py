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
TS_DART_NULL_ASSERTION = "!"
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
TS_DART_SET_OR_MAP_LITERAL = "set_or_map_literal"
TS_DART_PAIR = "pair"
TS_DART_FUNCTION_EXPRESSION_BODY = "function_expression_body"
TS_DART_STATIC_FINAL_DECLARATION_LIST = "static_final_declaration_list"
TS_DART_CONST_BUILTIN = "const_builtin"
TS_DART_FINAL_BUILTIN = "final_builtin"
TS_DART_NULLABLE_TYPE = "nullable_type"
TS_DART_STATIC_FINAL_DECLARATION = "static_final_declaration"
TS_DART_IF_ELEMENT = "if_element"
TS_DART_FOR_ELEMENT = "for_element"
TS_DART_IF_NULL_EXPRESSION = "if_null_expression"
# `await expr` parses as unary_expression > await_expression > chain; the
# awaited value carries the chain's taint and handle (issue #1224).
TS_DART_UNARY_EXPRESSION = "unary_expression"
TS_DART_POSTFIX_EXPRESSION = "postfix_expression"
TS_DART_AWAIT_EXPRESSION = "await_expression"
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
TS_DART_STATIC_FINAL_DECLARATION_LIST = "static_final_declaration_list"
TS_DART_STATIC_FINAL_DECLARATION = "static_final_declaration"
TS_DART_ENUM_CONSTANT = "enum_constant"
TS_DART_ENUM_BODY = "enum_body"
TS_DART_EXTENSION_BODY = "extension_body"
TS_DART_NEW_EXPRESSION = "new_expression"
TS_DART_CONST_OBJECT_EXPRESSION = "const_object_expression"
DART_PATTERN_NODE_SUFFIX = "_pattern"
TS_DART_FUNCTION_EXPRESSION = "function_expression"
TS_DART_LOCAL_FUNCTION_DECLARATION = "local_function_declaration"
TS_DART_LAMBDA_EXPRESSION = "lambda_expression"

# Nodes opening their OWN variable scope: the local-type walk must not descend,
# or a nested function's same-named local conflict-drops the outer binding.
DART_NESTED_SCOPE_NODE_TYPES = frozenset(
    {
        TS_DART_FUNCTION_EXPRESSION,
        TS_DART_LOCAL_FUNCTION_DECLARATION,
    }
)
TS_DART_INITIALIZED_IDENTIFIER_LIST = "initialized_identifier_list"
DART_FIELD_LIST_TYPES = frozenset(
    {TS_DART_INITIALIZED_IDENTIFIER_LIST, TS_DART_STATIC_FINAL_DECLARATION_LIST}
)
TS_DART_FIELD_INITIALIZER = "field_initializer"
TS_DART_SUPER_FORMAL_PARAMETER = "super_formal_parameter"
TS_DART_INITIALIZED_IDENTIFIER = "initialized_identifier"
TS_DART_INITIALIZED_VARIABLE_DEFINITION = "initialized_variable_definition"
TS_DART_FORMAL_PARAMETER = "formal_parameter"

# FLOWS_TO lean-walk node types (issue #1173). Dart has no call-expression node:
# calls/members/bindings are flat sibling `selector` chains reconstructed by the
# dart/utils.py helpers (dart_call_name, dart_member_read_name, dart_body_node).
TS_DART_STRING_LITERAL = "string_literal"
TS_DART_INDEX_SELECTOR = "index_selector"
TS_DART_ASSIGNMENT_EXPRESSION = "assignment_expression"
TS_DART_ASSIGNABLE_EXPRESSION = "assignable_expression"
TS_DART_FORMAL_PARAMETER_LIST = "formal_parameter_list"
TS_DART_SWITCH_STATEMENT_CASE = "switch_statement_case"
TS_DART_SWITCH_STATEMENT_DEFAULT = "switch_statement_default"
TS_DART_TEMPLATE_SUBSTITUTION = "template_substitution"
# `[String m]` (optional positional) and `{String? m}` (named) both wrap their
# `formal_parameter`s in an `optional_formal_parameters` node (issue #1173).
TS_DART_OPTIONAL_FORMAL_PARAMETERS = "optional_formal_parameters"

# Type/class-like declarations (all captured as @class)
TS_DART_CLASS_DEFINITION = "class_definition"
TS_DART_MIXIN_DECLARATION = "mixin_declaration"
TS_DART_ENUM_DECLARATION = "enum_declaration"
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
TS_DART_OPERATOR_SIGNATURE = "operator_signature"
DART_OPERATOR_NAMES = {
    "[]=": "operator_subscript_assign",
    "~/": "operator_truncating_divide",
    ">>>": "operator_unsigned_right_shift",
}
DART_MINUS = "-"
DART_OPERATOR_NEGATE = "operator_negate"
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

# Module and import/directive nodes
TS_DART_PROGRAM = "program"
TS_DART_IMPORT_OR_EXPORT = "import_or_export"
TS_DART_PART_DIRECTIVE = "part_directive"
TS_DART_PART_OF_DIRECTIVE = "part_of_directive"

# Inheritance clause nodes: `extends A`, `with M`, `implements I`, `on T`.
TS_DART_SUPERCLASS = "superclass"
TS_DART_TYPE_IDENTIFIER = "type_identifier"
TS_DART_TYPE_PARAMETERS = "type_parameters"


DART_SCHEME_PACKAGE = "package:"
DART_QUOTE_CHARS = "'\""
DART_EXT = ".dart"
# A `package:<name>/<path>` import names `<path>` under the `lib/` beside the
# pubspec whose top-level `name:` is `<name>` (issue #3278). The name is a
# Dart identifier, optionally quoted, optionally followed by a comment.
DART_PACKAGE_LIB_DIR = "lib"

# Node types whose captured signature needs the sibling-body span fix.
DART_SIGNATURE_TYPES = frozenset(
    {
        TS_DART_FUNCTION_SIGNATURE,
        TS_DART_GETTER_SIGNATURE,
        TS_DART_OPERATOR_SIGNATURE,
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

# Keywords that may precede a formal parameter's type and are not part of it.
DART_PARAMETER_MODIFIERS = frozenset({"final", "const", "var", "covariant"})

DART_LITERAL_TYPES = {
    TS_DART_STRING_LITERAL: "String",
    "decimal_integer_literal": "int",
    "hex_integer_literal": "int",
    "decimal_floating_point_literal": "double",
    "true": "bool",
    "false": "bool",
}
# A space cannot occur in an identifier. Keep literal receivers distinct
# from static calls on a same-named class and from a shadowing local.
DART_LITERAL_PREFIX = "literal "

# The SDK's own instance members take precedence over an extension on their
# type, even though the SDK itself has no nodes in the project.
_DART_OBJECT_MEMBERS = frozenset(
    {"hashCode", "noSuchMethod", "runtimeType", "toString"}
)
_DART_NUMBER_MEMBERS = _DART_OBJECT_MEMBERS | frozenset(
    (
        "abs ceil ceilToDouble clamp compareTo floor floorToDouble isFinite "
        "isInfinite isNaN isNegative remainder round roundToDouble sign toDouble "
        "toInt toStringAsExponential toStringAsFixed toStringAsPrecision "
        "truncate truncateToDouble"
    ).split()
)
_DART_ITERABLE_MEMBERS = _DART_OBJECT_MEMBERS | frozenset(
    (
        "any cast contains elementAt every expand first firstWhere fold "
        "followedBy forEach isEmpty isNotEmpty iterator join last lastWhere "
        "length map reduce single singleWhere skip skipWhile take takeWhile "
        "toList toSet where whereType"
    ).split()
)
DART_CORE_MEMBERS = {
    "Object": _DART_OBJECT_MEMBERS,
    "bool": _DART_OBJECT_MEMBERS,
    "double": _DART_NUMBER_MEMBERS,
    "int": _DART_NUMBER_MEMBERS
    | frozenset(
        "bitLength gcd isEven isOdd modInverse modPow toRadixString toSigned toUnsigned".split()
    ),
    "num": _DART_NUMBER_MEMBERS,
    "String": _DART_OBJECT_MEMBERS
    | frozenset(
        (
            "allMatches codeUnitAt codeUnits compareTo contains endsWith indexOf "
            "isEmpty isNotEmpty lastIndexOf length matchAsPrefix padLeft padRight "
            "replaceAll replaceAllMapped replaceFirst replaceFirstMapped replaceRange "
            "runes split splitMapJoin startsWith substring toLowerCase toUpperCase "
            "trim trimLeft trimRight"
        ).split()
    ),
    "Iterable": _DART_ITERABLE_MEMBERS,
    "List": _DART_ITERABLE_MEMBERS
    | frozenset(
        (
            "add addAll asMap clear fillRange getRange indexOf indexWhere insert "
            "insertAll lastIndexOf lastIndexWhere remove removeAt removeLast "
            "removeRange removeWhere replaceRange retainWhere reversed setAll "
            "setRange shuffle sort sublist"
        ).split()
    ),
    "Set": _DART_ITERABLE_MEMBERS
    | frozenset(
        (
            "add addAll clear containsAll difference intersection lookup remove "
            "removeAll removeWhere retainAll retainWhere union"
        ).split()
    ),
    "Map": _DART_OBJECT_MEMBERS
    | frozenset(
        (
            "addAll addEntries cast clear containsKey containsValue entries "
            "forEach isEmpty isNotEmpty keys length map putIfAbsent remove "
            "removeWhere update updateAll values"
        ).split()
    ),
    "Future": _DART_OBJECT_MEMBERS
    | frozenset("asStream catchError then timeout whenComplete".split()),
    "Stream": _DART_OBJECT_MEMBERS
    | frozenset(
        (
            "any asBroadcastStream asyncExpand asyncMap cast contains distinct "
            "drain elementAt every expand first firstWhere fold forEach "
            "handleError isBroadcast isEmpty join last lastWhere length listen "
            "map pipe reduce single singleWhere skip skipWhile take takeWhile "
            "timeout toList toSet transform where"
        ).split()
    ),
    "DateTime": _DART_OBJECT_MEMBERS
    | frozenset(
        (
            "add compareTo day difference hour isAfter isAtSameMomentAs isBefore "
            "isUtc microsecond microsecondsSinceEpoch millisecond "
            "millisecondsSinceEpoch minute month second subtract timeZoneName "
            "timeZoneOffset toIso8601String toLocal toUtc weekday year"
        ).split()
    ),
    "Duration": _DART_OBJECT_MEMBERS
    | frozenset(
        (
            "abs compareTo inDays inHours inMicroseconds inMilliseconds "
            "inMinutes inSeconds isNegative"
        ).split()
    ),
    "Uri": _DART_OBJECT_MEMBERS
    | frozenset(
        (
            "authority data fragment hasAbsolutePath hasAuthority hasEmptyPath "
            "hasFragment hasPort hasQuery hasScheme host isAbsolute isScheme "
            "normalizePath origin path pathSegments port query queryParameters "
            "queryParametersAll removeFragment replace resolve resolveUri scheme "
            "toFilePath userInfo"
        ).split()
    ),
}
# What these types extend or implement between themselves and `Object`,
# which an extension can be `on` too.
DART_CORE_SUPERTYPES = {
    "int": "num",
    "double": "num",
    "List": "Iterable",
    "Set": "Iterable",
}

# The static type that opts out of typing: a `dynamic p` has no type a
# member call on it can resolve through.
DART_DYNAMIC_TYPE = "dynamic"

DART_ITERABLE_TYPES = frozenset({"List", "Iterable", "Set"})

DART_CONSTANT_TYPE_PARTS = frozenset(
    {TS_DART_TYPE_IDENTIFIER, TS_DART_TYPE_ARGUMENTS, TS_DART_NULLABLE_TYPE}
)
