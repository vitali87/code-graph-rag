"""Router derivations and registration scopes for JS and Go."""

from . import ast_go as go
from . import ast_js as js
from . import ast_nodes as ast

GROUP = "Group"
MOUNT = "Mount"
ROUTE = "Route"
USE = "use"
REGISTER = "register"
PREFIX = "prefix"
GO_MOUNTS = frozenset({ROUTE, MOUNT})
JS_MOUNTS = frozenset({USE, REGISTER})
FUNCTIONS = frozenset(
    {
        js.TS_FUNCTION_EXPRESSION,
        js.TS_ARROW_FUNCTION,
        js.TS_FUNCTION_DECLARATION,
        ast.TS_METHOD_DEFINITION,
        go.TS_GO_FUNC_LITERAL,
        go.TS_GO_METHOD_DECLARATION,
    }
)
DECLARATIONS = FUNCTIONS | {
    ast.TS_VARIABLE_DECLARATOR,
    go.TS_GO_SHORT_VAR_DECLARATION,
    go.TS_GO_VAR_SPEC,
}
SCOPES = FUNCTIONS | {go.TS_GO_BLOCK, ast.TS_STATEMENT_BLOCK}
MAX_PREFIXES = 256
