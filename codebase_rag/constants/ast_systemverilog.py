"""Node kinds of the SystemVerilog grammar."""

SV_MODULE = "module_declaration"
SV_INTERFACE = "interface_declaration"
SV_PROGRAM = "program_declaration"
SV_PACKAGE = "package_declaration"
SV_CLASS = "class_declaration"
SV_DESIGN_UNITS = (SV_MODULE, SV_INTERFACE, SV_PROGRAM)
SV_CONTAINERS = (*SV_DESIGN_UNITS, SV_PACKAGE, SV_CLASS)
SV_HEADERS = (
    "module_ansi_header",
    "module_nonansi_header",
    "interface_ansi_header",
    "interface_nonansi_header",
    "program_ansi_header",
    "program_nonansi_header",
)
SV_ROUTINE_BODIES = ("function_body_declaration", "task_body_declaration")
SV_CONSTRUCTOR = "class_constructor_declaration"
SV_ROUTINES = ("function_declaration", "task_declaration", SV_CONSTRUCTOR)
SV_CALLABLES = (*SV_HEADERS, *SV_ROUTINES)
SV_INSTANCE = "hierarchical_instance"
SV_TF_CALL = "tf_call"
SV_METHOD_CALL = "method_call"
SV_CALLS = (SV_INSTANCE, SV_TF_CALL, SV_METHOD_CALL)
SV_INCLUDE_DIR = "include"
SV_INCLUDE = "include_compiler_directive"
SV_IMPORT = "package_import_item"
SV_PACKAGE_SCOPE = "package_scope"
SV_CLASS_TYPE = "class_type"
SV_DEFINE = "text_macro_definition"
SV_MACRO_USAGE = "text_macro_usage"
SV_UNDEF = "undefine_compiler_directive"
SV_UNDEF_ALL = "undefineall_compiler_directive"
SV_MACROS = (SV_DEFINE, SV_MACRO_USAGE, SV_UNDEF, SV_UNDEF_ALL)
SV_MACRO_NAME = "text_macro_name"
SV_MACRO_TEXT = "macro_text"
SV_MACRO_FORMALS = "list_of_formal_arguments"
SV_MACRO_ACTUALS = "list_of_actual_arguments"
SV_MACRO_ARGUMENT = "actual_argument"
SV_MACRO_FORMAL = "formal_argument"
SV_MACRO_ITEM_SCOPES = ("source_file", *SV_CONTAINERS, "package_item", "class_item")
SV_MACRO_MAX_BYTES = 4096
SV_IMPORTS = (
    SV_INCLUDE,
    SV_IMPORT,
    SV_PACKAGE_SCOPE,
    SV_CLASS_TYPE,
    SV_METHOD_CALL,
    *SV_MACROS,
)
SV_SOURCE = "source_file"
SV_IDENTIFIERS = frozenset({"simple_identifier", "escaped_identifier"})
SV_LEXICAL_SCOPES = frozenset(
    (*SV_CONTAINERS, *SV_ROUTINES, "seq_block", "par_block", "generate_block")
)
SV_METHOD_BODY = "method_call_body"
SV_HIERARCHY = "hierarchical_identifier"
SV_PRIMARY = "primary"
SV_ARGUMENTS = "list_of_arguments"
SV_NAME_OF_INSTANCE = "name_of_instance"
SV_INSTANCE_NAME = "instance_name"
SV_INSTANCE_TYPE = "instance_type"
SV_QUOTED_STRING = "quoted_string"
SV_SYSTEM_STRING = "system_lib_string"
SV_COMMENT = "comment"
SV_PORTS = "list_of_port_connections"
SV_NAMED_PORT = "named_port_connection"
SV_PORT_NAME = "port_name"
SV_INSTANTIATIONS = (
    "module_instantiation",
    "interface_instantiation",
    "program_instantiation",
)
