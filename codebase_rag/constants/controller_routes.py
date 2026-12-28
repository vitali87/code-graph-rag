"""Controller annotations and syntax shared by the endpoint extractors."""

import re

KOTLIN = "kotlin"
ATTRIBUTE_ARGUMENTS = "attribute_argument_list"
ATTRIBUTE_LIST = "attribute_list"
ATTRIBUTE_SUFFIX = "Attribute"
MARKER_ANNOTATION = "marker_annotation"
CONSTRUCTOR_INVOCATION = "constructor_invocation"
KOTLIN_FUNCTION = "function_declaration"
CONTROLLER = "Controller"
SPRING_CONTROLLERS = frozenset({CONTROLLER, "RestController"})
REQUEST_MAPPING = "RequestMapping"
SPRING_METHODS = {
    f"{verb}Mapping": verb.upper() for verb in ("Get", "Put", "Post", "Patch", "Delete")
}
REQUEST_METHOD = re.compile(
    r"(?:[\w.]*RequestMethod\.)?(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS|TRACE)"
)
DOTNET_CONTROLLERS = frozenset({CONTROLLER, "ApiController", "Route"})
NON_CONTROLLER = "NonController"
NON_ACTION = "NonAction"
ROUTE = "Route"
HTTP_METHODS = ("Get", "Post", "Put", "Delete", "Patch", "Head", "Options")
DOTNET_METHODS = {f"Http{verb}": verb.upper() for verb in HTTP_METHODS}
ABSOLUTE_PREFIX = "~/"
CONTROLLER_TOKEN = re.compile(r"\[controller\]", re.I)
ACTION_TOKEN = re.compile(r"\[action\]", re.I)
ROUTE_CONSTRAINT = re.compile(r"\{(\w+):[^{}]+\}")
NEST_METHODS = {verb: verb.upper() for verb in HTTP_METHODS} | {"All": "ANY"}
NEST_DECORATORS = tuple(f"@{verb}(" for verb in NEST_METHODS)
PATH = "path"
VALUE = "value"
METHOD = "method"
NAMED_ARGUMENT = re.compile(r"(\w+)\s*=\s*(.*)", re.S)
QUOTED = re.compile(r"""(?:"([^"\\]*)"|'([^'\\]*)'|`([^`\\]*)`)""")
ARRAYS = {"{": "}", "[": "]"}
