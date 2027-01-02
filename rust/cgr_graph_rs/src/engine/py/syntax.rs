//! The Python grammar's node kinds, tokens and field names the Python engine
//! reads, as constants (docs/reports/PHASE4_PYTHON.md, section 3): every one
//! `codebase_rag/constants/ast_python.py` names, and the ones the engine's
//! walks read besides. A test asks the compiled grammar for each
//! (`Language::id_for_node_kind`, `field_id_for_name`), so a name it lacks
//! fails the build's tests instead of matching nothing;
//! `codebase_rag/tests/test_python_engine_definition_props.py` checks that
//! every one `ast_python.py` names is here.

/// The constants of one table and the table of them, in one place, so no
/// constant can be left out of what the tests check.
macro_rules! names {
    ($(#[$doc:meta])* $table:ident { $($name:ident = $text:literal,)* }) => {
        $(pub const $name: &str = $text;)*
        $(#[$doc])*
        pub const $table: &[&str] = &[$($name),*];
    };
}

names! {
    /// The grammar's named node kinds.
    NODE_KINDS {
        ALIASED_IMPORT = "aliased_import",
        ARGUMENT_LIST = "argument_list",
        AS_PATTERN = "as_pattern",
        AS_PATTERN_TARGET = "as_pattern_target",
        ASSERT_STATEMENT = "assert_statement",
        ASSIGNMENT = "assignment",
        ATTRIBUTE = "attribute",
        AUGMENTED_ASSIGNMENT = "augmented_assignment",
        AWAIT = "await",
        BINARY_OPERATOR = "binary_operator",
        BLOCK = "block",
        BOOLEAN_OPERATOR = "boolean_operator",
        BREAK_STATEMENT = "break_statement",
        CALL = "call",
        CASE_CLAUSE = "case_clause",
        CASE_PATTERN = "case_pattern",
        CLASS_DEFINITION = "class_definition",
        CLASS_PATTERN = "class_pattern",
        COMMENT = "comment",
        COMPARISON_OPERATOR = "comparison_operator",
        CONCATENATED_STRING = "concatenated_string",
        CONDITIONAL_EXPRESSION = "conditional_expression",
        CONSTRAINED_TYPE = "constrained_type",
        CONTINUE_STATEMENT = "continue_statement",
        DECORATED_DEFINITION = "decorated_definition",
        DECORATOR = "decorator",
        DEFAULT_PARAMETER = "default_parameter",
        DELETE_STATEMENT = "delete_statement",
        DICT_PATTERN = "dict_pattern",
        DICTIONARY = "dictionary",
        DICTIONARY_COMPREHENSION = "dictionary_comprehension",
        DICTIONARY_SPLAT = "dictionary_splat",
        DICTIONARY_SPLAT_PATTERN = "dictionary_splat_pattern",
        DOTTED_NAME = "dotted_name",
        ELIF_CLAUSE = "elif_clause",
        ELSE_CLAUSE = "else_clause",
        EXCEPT_CLAUSE = "except_clause",
        EXPRESSION_LIST = "expression_list",
        EXPRESSION_STATEMENT = "expression_statement",
        FALSE = "false",
        FINALLY_CLAUSE = "finally_clause",
        FLOAT = "float",
        FOR_IN_CLAUSE = "for_in_clause",
        FOR_STATEMENT = "for_statement",
        FORMAT_EXPRESSION = "format_expression",
        FUNCTION_DEFINITION = "function_definition",
        FUTURE_IMPORT_STATEMENT = "future_import_statement",
        GENERATOR_EXPRESSION = "generator_expression",
        GENERIC_TYPE = "generic_type",
        GLOBAL_STATEMENT = "global_statement",
        IDENTIFIER = "identifier",
        IF_CLAUSE = "if_clause",
        IF_STATEMENT = "if_statement",
        IMPORT_FROM_STATEMENT = "import_from_statement",
        IMPORT_PREFIX = "import_prefix",
        IMPORT_STATEMENT = "import_statement",
        INTEGER = "integer",
        INTERPOLATION = "interpolation",
        KEYWORD_ARGUMENT = "keyword_argument",
        KEYWORD_PATTERN = "keyword_pattern",
        KEYWORD_SEPARATOR = "keyword_separator",
        LAMBDA = "lambda",
        LAMBDA_PARAMETERS = "lambda_parameters",
        LIST = "list",
        LIST_COMPREHENSION = "list_comprehension",
        LIST_PATTERN = "list_pattern",
        LIST_SPLAT = "list_splat",
        LIST_SPLAT_PATTERN = "list_splat_pattern",
        MATCH_STATEMENT = "match_statement",
        MODULE = "module",
        NAMED_EXPRESSION = "named_expression",
        NONE = "none",
        NONLOCAL_STATEMENT = "nonlocal_statement",
        NOT_OPERATOR = "not_operator",
        PAIR = "pair",
        PARAMETERS = "parameters",
        PARENTHESIZED_EXPRESSION = "parenthesized_expression",
        PASS_STATEMENT = "pass_statement",
        PATTERN_LIST = "pattern_list",
        POSITIONAL_SEPARATOR = "positional_separator",
        RAISE_STATEMENT = "raise_statement",
        RELATIVE_IMPORT = "relative_import",
        RETURN_STATEMENT = "return_statement",
        SET = "set",
        SET_COMPREHENSION = "set_comprehension",
        SLICE = "slice",
        SPLAT_PATTERN = "splat_pattern",
        STRING = "string",
        STRING_CONTENT = "string_content",
        STRING_START = "string_start",
        SUBSCRIPT = "subscript",
        TRUE = "true",
        TRY_STATEMENT = "try_statement",
        TUPLE = "tuple",
        TUPLE_PATTERN = "tuple_pattern",
        TYPE = "type",
        TYPE_ALIAS_STATEMENT = "type_alias_statement",
        TYPE_PARAMETER = "type_parameter",
        TYPED_DEFAULT_PARAMETER = "typed_default_parameter",
        TYPED_PARAMETER = "typed_parameter",
        UNARY_OPERATOR = "unary_operator",
        UNION_PATTERN = "union_pattern",
        WHILE_STATEMENT = "while_statement",
        WILDCARD_IMPORT = "wildcard_import",
        WITH_CLAUSE = "with_clause",
        WITH_ITEM = "with_item",
        WITH_STATEMENT = "with_statement",
        YIELD = "yield",
    }
}

names! {
    /// Its unnamed tokens.
    TOKENS {
        ASYNC = "async",
        FROM = "from",
        RETURN = "return",
        WILDCARD = "_",
    }
}

names! {
    /// Its fields.
    FIELDS {
        FIELD_ALIAS = "alias",
        FIELD_ALTERNATIVE = "alternative",
        FIELD_ARGUMENT = "argument",
        FIELD_ARGUMENTS = "arguments",
        FIELD_ATTRIBUTE = "attribute",
        FIELD_BODY = "body",
        FIELD_CONDITION = "condition",
        FIELD_CONSEQUENCE = "consequence",
        FIELD_DEFINITION = "definition",
        FIELD_EXPRESSION = "expression",
        FIELD_FUNCTION = "function",
        FIELD_GUARD = "guard",
        FIELD_LEFT = "left",
        FIELD_MODULE_NAME = "module_name",
        FIELD_NAME = "name",
        FIELD_OBJECT = "object",
        FIELD_OPERATOR = "operator",
        FIELD_OPERATORS = "operators",
        FIELD_PARAMETERS = "parameters",
        FIELD_RETURN_TYPE = "return_type",
        FIELD_RIGHT = "right",
        FIELD_SUBJECT = "subject",
        FIELD_SUBSCRIPT = "subscript",
        FIELD_SUPERCLASSES = "superclasses",
        FIELD_TYPE = "type",
        FIELD_TYPE_PARAMETERS = "type_parameters",
        FIELD_VALUE = "value",
    }
}
