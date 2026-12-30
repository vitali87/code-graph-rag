//! The JavaScript, TypeScript and TSX grammars' node kinds and field names
//! the JS/TS engine reads, as constants (docs/reports/PHASE4_JSTS.md,
//! section 3): every one `codebase_rag/constants/ast_js.py` names, and the
//! ones the engine's walks read besides. Each table names the grammars that
//! hold its names, and a test asks each of those compiled grammars for each
//! (`Language::id_for_node_kind`, `field_id_for_name`), so a name a grammar
//! lacks fails the build's tests instead of matching nothing;
//! `codebase_rag/tests/test_js_ts_engine_definition_props.py` checks that
//! every one `ast_js.py` names is here.

/// The constants of one table and the table of them, in one place, so no
/// constant can be left out of what the tests check.
macro_rules! names {
    ($(#[$doc:meta])* $table:ident { $($(#[$item:meta])* $name:ident = $text:literal,)* }) => {
        $($(#[$item])* pub const $name: &str = $text;)*
        $(#[$doc])*
        pub const $table: &[&str] = &[$($name),*];
    };
}

names! {
    /// Named node kinds TypeScript's and TSX's grammars have, and JavaScript's lacks.
    TYPESCRIPT_NODE_KINDS {
        ABSTRACT_CLASS_DECLARATION = "abstract_class_declaration",
        ABSTRACT_METHOD_SIGNATURE = "abstract_method_signature",
        ACCESSIBILITY_MODIFIER = "accessibility_modifier",
        AMBIENT_DECLARATION = "ambient_declaration",
        ARRAY_TYPE = "array_type",
        AS_EXPRESSION = "as_expression",
        CALL_SIGNATURE = "call_signature",
        CONDITIONAL_TYPE = "conditional_type",
        CONSTRUCTOR_TYPE = "constructor_type",
        CONSTRUCT_SIGNATURE = "construct_signature",
        ENUM_ASSIGNMENT = "enum_assignment",
        ENUM_BODY = "enum_body",
        ENUM_DECLARATION = "enum_declaration",
        EXTENDS_CLAUSE = "extends_clause",
        EXTENDS_TYPE_CLAUSE = "extends_type_clause",
        FUNCTION_SIGNATURE = "function_signature",
        FUNCTION_TYPE = "function_type",
        GENERIC_TYPE = "generic_type",
        IMPLEMENTS_CLAUSE = "implements_clause",
        IMPORT_ALIAS = "import_alias",
        IMPORT_REQUIRE_CLAUSE = "import_require_clause",
        INDEX_SIGNATURE = "index_signature",
        INFER_TYPE = "infer_type",
        INSTANTIATION_EXPRESSION = "instantiation_expression",
        INTERFACE_BODY = "interface_body",
        INTERFACE_DECLARATION = "interface_declaration",
        INTERNAL_MODULE = "internal_module",
        INTERSECTION_TYPE = "intersection_type",
        MAPPED_TYPE_CLAUSE = "mapped_type_clause",
        METHOD_SIGNATURE = "method_signature",
        MODULE = "module",
        NESTED_TYPE_IDENTIFIER = "nested_type_identifier",
        NON_NULL_EXPRESSION = "non_null_expression",
        OBJECT_TYPE = "object_type",
        OPTIONAL_PARAMETER = "optional_parameter",
        PARENTHESIZED_TYPE = "parenthesized_type",
        PREDEFINED_TYPE = "predefined_type",
        PROPERTY_SIGNATURE = "property_signature",
        PUBLIC_FIELD_DEFINITION = "public_field_definition",
        READONLY_TYPE = "readonly_type",
        REQUIRED_PARAMETER = "required_parameter",
        SATISFIES_EXPRESSION = "satisfies_expression",
        THIS_TYPE = "this_type",
        TUPLE_TYPE = "tuple_type",
        TYPE = "type",
        TYPE_ALIAS_DECLARATION = "type_alias_declaration",
        TYPE_ANNOTATION = "type_annotation",
        TYPE_ARGUMENTS = "type_arguments",
        TYPE_IDENTIFIER = "type_identifier",
        TYPE_PARAMETER = "type_parameter",
        TYPE_PARAMETERS = "type_parameters",
        TYPE_QUERY = "type_query",
        UNION_TYPE = "union_type",
    }
}

names! {
    /// Named node kinds every grammar of the family has.
    NODE_KINDS {
        ARGUMENTS = "arguments",
        ARRAY = "array",
        ARRAY_PATTERN = "array_pattern",
        ARROW_FUNCTION = "arrow_function",
        ASSIGNMENT_EXPRESSION = "assignment_expression",
        ASSIGNMENT_PATTERN = "assignment_pattern",
        AUGMENTED_ASSIGNMENT_EXPRESSION = "augmented_assignment_expression",
        AWAIT_EXPRESSION = "await_expression",
        BINARY_EXPRESSION = "binary_expression",
        BREAK_STATEMENT = "break_statement",
        CALL_EXPRESSION = "call_expression",
        CATCH_CLAUSE = "catch_clause",
        CLASS = "class",
        CLASS_BODY = "class_body",
        CLASS_DECLARATION = "class_declaration",
        CLASS_HERITAGE = "class_heritage",
        CLASS_STATIC_BLOCK = "class_static_block",
        COMMENT = "comment",
        COMPUTED_PROPERTY_NAME = "computed_property_name",
        CONTINUE_STATEMENT = "continue_statement",
        DECORATOR = "decorator",
        DO_STATEMENT = "do_statement",
        ELSE_CLAUSE = "else_clause",
        ESCAPE_SEQUENCE = "escape_sequence",
        EXPORT_CLAUSE = "export_clause",
        EXPORT_SPECIFIER = "export_specifier",
        EXPORT_STATEMENT = "export_statement",
        EXPRESSION_STATEMENT = "expression_statement",
        FALSE = "false",
        FINALLY_CLAUSE = "finally_clause",
        FORMAL_PARAMETERS = "formal_parameters",
        FOR_IN_STATEMENT = "for_in_statement",
        FOR_STATEMENT = "for_statement",
        FUNCTION_DECLARATION = "function_declaration",
        FUNCTION_EXPRESSION = "function_expression",
        GENERATOR_FUNCTION = "generator_function",
        GENERATOR_FUNCTION_DECLARATION = "generator_function_declaration",
        HASH_BANG_LINE = "hash_bang_line",
        IDENTIFIER = "identifier",
        IF_STATEMENT = "if_statement",
        IMPORT = "import",
        IMPORT_CLAUSE = "import_clause",
        IMPORT_SPECIFIER = "import_specifier",
        IMPORT_STATEMENT = "import_statement",
        LEXICAL_DECLARATION = "lexical_declaration",
        MEMBER_EXPRESSION = "member_expression",
        META_PROPERTY = "meta_property",
        METHOD_DEFINITION = "method_definition",
        NAMED_IMPORTS = "named_imports",
        NAMESPACE_EXPORT = "namespace_export",
        NAMESPACE_IMPORT = "namespace_import",
        NEW_EXPRESSION = "new_expression",
        NULL = "null",
        NUMBER = "number",
        OBJECT = "object",
        OBJECT_ASSIGNMENT_PATTERN = "object_assignment_pattern",
        OBJECT_PATTERN = "object_pattern",
        PAIR = "pair",
        PAIR_PATTERN = "pair_pattern",
        PARENTHESIZED_EXPRESSION = "parenthesized_expression",
        PATTERN = "pattern",
        PRIVATE_PROPERTY_IDENTIFIER = "private_property_identifier",
        PROGRAM = "program",
        PROPERTY_IDENTIFIER = "property_identifier",
        REGEX = "regex",
        REST_PATTERN = "rest_pattern",
        RETURN_STATEMENT = "return_statement",
        SEQUENCE_EXPRESSION = "sequence_expression",
        SHORTHAND_PROPERTY_IDENTIFIER = "shorthand_property_identifier",
        SHORTHAND_PROPERTY_IDENTIFIER_PATTERN = "shorthand_property_identifier_pattern",
        SPREAD_ELEMENT = "spread_element",
        STATEMENT = "statement",
        STATEMENT_BLOCK = "statement_block",
        STRING = "string",
        STRING_FRAGMENT = "string_fragment",
        SUBSCRIPT_EXPRESSION = "subscript_expression",
        SUPER = "super",
        SWITCH_BODY = "switch_body",
        SWITCH_CASE = "switch_case",
        SWITCH_DEFAULT = "switch_default",
        SWITCH_STATEMENT = "switch_statement",
        TEMPLATE_STRING = "template_string",
        TEMPLATE_SUBSTITUTION = "template_substitution",
        TERNARY_EXPRESSION = "ternary_expression",
        THIS = "this",
        THROW_STATEMENT = "throw_statement",
        TRUE = "true",
        TRY_STATEMENT = "try_statement",
        UNARY_EXPRESSION = "unary_expression",
        UNDEFINED = "undefined",
        UPDATE_EXPRESSION = "update_expression",
        VARIABLE_DECLARATION = "variable_declaration",
        VARIABLE_DECLARATOR = "variable_declarator",
        WHILE_STATEMENT = "while_statement",
        WITH_STATEMENT = "with_statement",
        YIELD_EXPRESSION = "yield_expression",
    }
}

names! {
    /// Named node kinds JavaScript's grammar alone has.
    JAVASCRIPT_ONLY_NODE_KINDS {
        FIELD_DEFINITION = "field_definition",
    }
}

names! {
    /// Named node kinds JavaScript's and TSX's grammars have, and TypeScript's lacks: JSX.
    JSX_NODE_KINDS {
        JSX_CLOSING_ELEMENT = "jsx_closing_element",
        JSX_ELEMENT = "jsx_element",
        JSX_EXPRESSION = "jsx_expression",
        JSX_OPENING_ELEMENT = "jsx_opening_element",
        JSX_SELF_CLOSING_ELEMENT = "jsx_self_closing_element",
    }
}

names! {
    /// Named node kinds TypeScript's grammar alone has: TSX reads `<T>x` as JSX.
    TYPESCRIPT_ONLY_NODE_KINDS {
        TYPE_ASSERTION = "type_assertion",
    }
}

names! {
    /// Anonymous node kinds, the tokens read by their text, every grammar of the family has.
    TOKENS {
        ASYNC = "async",
        CONST = "const",
        DEFAULT = "default",
        DELETE = "delete",
        EQUALS = "=",
        EQUAL = "==",
        EXTENDS = "extends",
        GET = "get",
        NOT = "!",
        NOT_EQUAL = "!=",
        OF = "of",
        SET = "set",
        STAR = "*",
        STATIC = "static",
        STRICT_EQUAL = "===",
        STRICT_NOT_EQUAL = "!==",
        TYPEOF = "typeof",
        VAR = "var",
    }
}

names! {
    /// Anonymous node kinds, the tokens read by their text, TypeScript's and TSX's grammars have, and JavaScript's lacks.
    TYPESCRIPT_TOKENS {
        ABSTRACT = "abstract",
        DECLARE = "declare",
        OVERRIDE = "override",
        PRIVATE = "private",
        READONLY = "readonly",
    }
}

names! {
    /// Field names every grammar of the family has.
    FIELDS {
        FIELD_ALIAS = "alias",
        FIELD_ALTERNATIVE = "alternative",
        FIELD_ARGUMENT = "argument",
        FIELD_ARGUMENTS = "arguments",
        FIELD_BODY = "body",
        FIELD_CONDITION = "condition",
        FIELD_CONSEQUENCE = "consequence",
        FIELD_CONSTRUCTOR = "constructor",
        FIELD_DECLARATION = "declaration",
        FIELD_FINALIZER = "finalizer",
        FIELD_FUNCTION = "function",
        FIELD_HANDLER = "handler",
        FIELD_INCREMENT = "increment",
        FIELD_INDEX = "index",
        FIELD_INITIALIZER = "initializer",
        FIELD_KEY = "key",
        FIELD_KIND = "kind",
        FIELD_LEFT = "left",
        FIELD_NAME = "name",
        FIELD_OBJECT = "object",
        FIELD_OPERATOR = "operator",
        FIELD_PARAMETER = "parameter",
        FIELD_PARAMETERS = "parameters",
        FIELD_PATTERN = "pattern",
        FIELD_PROPERTY = "property",
        FIELD_RIGHT = "right",
        FIELD_SOURCE = "source",
        FIELD_VALUE = "value",
    }
}

names! {
    /// Field names JavaScript's and TSX's grammars have, and TypeScript's lacks: JSX.
    JSX_FIELDS {
        FIELD_CLOSE_TAG = "close_tag",
    }
}

names! {
    /// Field names TypeScript's and TSX's grammars have, and JavaScript's lacks.
    TYPESCRIPT_FIELDS {
        FIELD_MODULE = "module",
        FIELD_RETURN_TYPE = "return_type",
        FIELD_TYPE = "type",
        FIELD_TYPE_ARGUMENTS = "type_arguments",
        FIELD_TYPE_PARAMETERS = "type_parameters",
    }
}
