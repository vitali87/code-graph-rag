# PHP tree-sitter node types.

from enum import StrEnum

TS_PHP_FUNCTION_DEFINITION = "function_definition"
TS_PHP_METHOD_DECLARATION = "method_declaration"
TS_PHP_TRAIT_DECLARATION = "trait_declaration"
TS_PHP_NAME = "name"
# PHP fully-qualified base (`\Exception`, `\App\Base`); its trailing `name`
# child is the simple name cgr resolves against.
TS_PHP_QUALIFIED_NAME = "qualified_name"
TS_PHP_ANONYMOUS_FUNCTION = "anonymous_function"
TS_PHP_CLONE_EXPRESSION = "clone_expression"
TS_PHP_CONDITIONAL_EXPRESSION = "conditional_expression"
TS_PHP_ERROR_SUPPRESSION_EXPRESSION = "error_suppression_expression"
TS_PHP_THROW_EXPRESSION = "throw_expression"
TS_PHP_SCOPED_PROPERTY_ACCESS_EXPRESSION = "scoped_property_access_expression"
TS_PHP_NULL = "null"
TS_PHP_BOOLEAN = "boolean"
PHP_NULL_COALESCING = "??"
PHP_NULL_COALESCING_ASSIGNMENT = "??="
# `new class (...) extends B implements I { ... }`: a class with no `name`
# field. It is named after its position, like the closures beside it
# (issue #2538).
TS_PHP_ANONYMOUS_CLASS = "anonymous_class"
TS_PHP_ARROW_FUNCTION = "arrow_function"
PHP_CLOSURES = frozenset({TS_PHP_ANONYMOUS_FUNCTION, TS_PHP_ARROW_FUNCTION})
TS_PHP_MEMBER_CALL_EXPRESSION = "member_call_expression"
TS_PHP_SCOPED_CALL_EXPRESSION = "scoped_call_expression"
TS_PHP_FUNCTION_CALL_EXPRESSION = "function_call_expression"
TS_PHP_NULLSAFE_MEMBER_CALL_EXPRESSION = "nullsafe_member_call_expression"
TS_PHP_OBJECT_CREATION_EXPRESSION = "object_creation_expression"
TS_PHP_NAMESPACE_DEFINITION = "namespace_definition"
TS_PHP_NAMESPACE_USE_DECLARATION = "namespace_use_declaration"
TS_PHP_NAMESPACE_USE_CLAUSE = "namespace_use_clause"
TS_PHP_CLOSURE_USE_CLAUSE = "anonymous_function_use_clause"
TS_PHP_BY_REF = "by_ref"
TS_PHP_FUNCTION = "function"
TS_PHP_INCLUDE_EXPRESSION = "include_expression"
TS_PHP_INCLUDE_ONCE_EXPRESSION = "include_once_expression"
TS_PHP_REQUIRE_EXPRESSION = "require_expression"
TS_PHP_REQUIRE_ONCE_EXPRESSION = "require_once_expression"
TS_PHP_VISIBILITY_MODIFIER = "visibility_modifier"
TS_PHP_DECLARATION_LIST = "declaration_list"
TS_PHP_USE_DECLARATION = "use_declaration"
TS_PHP_ARRAY_CREATION_EXPRESSION = "array_creation_expression"
TS_PHP_ARRAY_ELEMENT_INITIALIZER = "array_element_initializer"
TS_PHP_INTEGER = "integer"
TS_PHP_FLOAT = "float"
TS_PHP_RELATIVE_SCOPE = "relative_scope"
TS_PHP_NAMED_TYPE = "named_type"
TS_PHP_PRIMITIVE_TYPE = "primitive_type"
# `$this` is case-sensitive. The relative scopes are not: PHP folds them.
PHP_THIS = "$this"


class PhpNameKind(StrEnum):
    FUNCTION = "function"
    CLASS = "class"
    METHOD = "method"
    NEW = "new"
    INSTANCEOF = "instanceof"
    BASE = "base"


PHP_LANGUAGE_CONSTRUCTS = frozenset(
    {"empty", "isset", "unset", "eval", "exit", "die", "list"}
)
PHP_VENDOR = "vendor"
PHP_AUTOLOAD = "autoload.php"
PHP_PARSER_FACTORY = "nikic/php-parser/lib/PhpParser/ParserFactory.php"
PHPSTAN_CLI = "bin/phpstan"
PHPSTAN_OUTPUT = "CGR_PHPSTAN_OUTPUT"
PHPSTAN_CONFIG = "cgr.neon"
PHPSTAN_SERVICES = r"""
services:
    -
        class: Cgr\PhpStan\Receivers
        tags: [phpstan.collector]
    -
        class: Cgr\PhpStan\Export
        tags: [phpstan.rules.rule]
"""


class PhpRelativeScope(StrEnum):
    SELF = "self"
    STATIC = "static"
    PARENT = "parent"


# FLOWS_TO lean-walk node types (issue #1174). PHP variables carry a `$` prefix
# (`variable_name` -> `.text == "$s"`), so a local can never shadow a builtin sink.
TS_PHP_VARIABLE_NAME = "variable_name"
TS_PHP_ENCAPSED_STRING = "encapsed_string"
TS_PHP_STRING_CONTENT = "string_content"
TS_PHP_SIMPLE_PARAMETER = "simple_parameter"
TS_PHP_ARGUMENT = "argument"
# `f(...$xs)`, inside an `argument`: unpacks an array into the call.
TS_PHP_VARIADIC_UNPACKING = "variadic_unpacking"
TS_PHP_MEMBER_ACCESS_EXPRESSION = "member_access_expression"
TS_PHP_NULLSAFE_MEMBER_ACCESS_EXPRESSION = "nullsafe_member_access_expression"
TS_PHP_PROPERTY_DECLARATION = "property_declaration"
TS_PHP_PROPERTY_ELEMENT = "property_element"
PHP_METHOD_CONSTRUCT = "__construct"
TS_PHP_DEFAULT_STATEMENT = "default_statement"

# Formal parameters beside `simple_parameter`: `...$rest`, and a constructor's
# `private int $x` promotion, which declares a parameter AND a property.
TS_PHP_VARIADIC_PARAMETER = "variadic_parameter"
TS_PHP_PROPERTY_PROMOTION_PARAMETER = "property_promotion_parameter"
TS_PHP_FIELD_DEFAULT_VALUE = "default_value"

# `new` names its class as a `name` (`Box`), a `qualified_name` (`\App\Box`,
# `Models\Box`) or a `relative_name` (`namespace\Box`), resolved through the
# enclosing namespace and the `use` imports in force (issue #2466).
TS_PHP_RELATIVE_NAME = "relative_name"
TS_PHP_NAMESPACE_NAME = "namespace_name"
TS_PHP_CONST = "const"
TS_PHP_ASSIGNMENT_EXPRESSION = "assignment_expression"
TS_PHP_REFERENCE_ASSIGNMENT_EXPRESSION = "reference_assignment_expression"
TS_PHP_AUGMENTED_ASSIGNMENT_EXPRESSION = "augmented_assignment_expression"
PHP_NAMESPACE_SEPARATOR = "\\"
# Names `new` accepts that are not classes: the enclosing class, its late
# static binding and its parent, compared ASCII-lowercased.
PHP_RESERVED_CLASS_NAMES = frozenset({"self", "static", "parent"})
# Parents under which a `$var` is (re)bound by something other than
# `$var = new C(...)`, so the variable no longer holds one known class.
# `$a =& $b` aliases BOTH operands: a later write through either rebinds the
# other, so the right-hand `$b` is a rebinding too, not a read.
TS_PHP_FOREACH_STATEMENT = "foreach_statement"
PHP_VARIABLE_REBINDING_PARENTS = frozenset(
    {
        TS_PHP_FOREACH_STATEMENT,
        # `$key => $value` of a `foreach`.
        "pair",
        TS_PHP_BY_REF,
        "list_literal",
        "global_declaration",
        "static_variable_declaration",
        "catch_clause",
        "unset_statement",
        TS_PHP_REFERENCE_ASSIGNMENT_EXPRESSION,
    }
)
PHP_ASSIGNMENT_TYPES = frozenset(
    {TS_PHP_ASSIGNMENT_EXPRESSION, TS_PHP_AUGMENTED_ASSIGNMENT_EXPRESSION}
)
PHP_MEMBER_CALL_TYPES = frozenset(
    {TS_PHP_MEMBER_CALL_EXPRESSION, TS_PHP_NULLSAFE_MEMBER_CALL_EXPRESSION}
)

TS_PHP_CONST_DECLARATION = "const_declaration"
TS_PHP_CONST_ELEMENT = "const_element"
