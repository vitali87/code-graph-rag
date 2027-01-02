# Python tree-sitter node types and language constants.

from enum import StrEnum

# Python tree-sitter node types for type inference
TS_PY_IDENTIFIER = "identifier"
TS_PY_TYPED_PARAMETER = "typed_parameter"
TS_PY_TYPED_DEFAULT_PARAMETER = "typed_default_parameter"
TS_PY_ATTRIBUTE = "attribute"
TS_PY_FIELD_ATTRIBUTE = "attribute"
TS_PY_CALL = "call"
TS_PY_LIST = "list"
TS_PY_DICTIONARY = "dictionary"
TS_PY_PAIR = "pair"
TS_PY_SET = "set"
TS_PY_TUPLE = "tuple"
TS_PY_PARENTHESIZED_EXPRESSION = "parenthesized_expression"
TS_PY_EXPRESSION_LIST = "expression_list"
TS_PY_LIST_COMPREHENSION = "list_comprehension"
TS_PY_FOR_STATEMENT = "for_statement"
TS_PY_FOR_IN_CLAUSE = "for_in_clause"
TS_PY_ASSIGNMENT = "assignment"
# Unpacking targets: `a, b = ...`, `(a, b) = ...`, `[a, b] = ...`.
TS_PY_PATTERN_LIST = "pattern_list"
TS_PY_TUPLE_PATTERN = "tuple_pattern"
TS_PY_LIST_PATTERN = "list_pattern"
PY_UNPACKING_TARGET_TYPES = frozenset(
    {TS_PY_PATTERN_LIST, TS_PY_TUPLE_PATTERN, TS_PY_LIST_PATTERN}
)
TS_PY_CLASS_DEFINITION = "class_definition"
TS_PY_BLOCK = "block"
TS_PY_FUNCTION_DEFINITION = "function_definition"
TS_PY_LAMBDA = "lambda"
TS_PY_RETURN_STATEMENT = "return_statement"
TS_PY_MODULE = "module"
TS_PY_IMPORT_STATEMENT = "import_statement"
TS_PY_IMPORT_FROM_STATEMENT = "import_from_statement"
TS_PY_WITH_STATEMENT = "with_statement"
TS_PY_AS_PATTERN = "as_pattern"
TS_PY_AS_PATTERN_TARGET = "as_pattern_target"
# The keyword child of an `async with` (and of `async for` / `async def`).
TS_PY_ASYNC = "async"
# What a with statement calls on its context manager, whose result its `as`
# target is bound to: `with` calls `__enter__`, `async with` awaits `__aenter__`.
PY_DUNDER_ENTER = "__enter__"
PY_DUNDER_AENTER = "__aenter__"
# ...and what it calls when the block is left, however it is left.
PY_DUNDER_EXIT = "__exit__"
PY_DUNDER_AEXIT = "__aexit__"
# The `if TYPE_CHECKING:` guard (bare or `typing.`-qualified): its body is
# read by type checkers only and binds nothing at runtime.
TS_PY_EXPRESSION_STATEMENT = "expression_statement"
TS_PY_STRING = "string"
TS_PY_INTERPOLATION = "interpolation"
TS_PY_DECORATED_DEFINITION = "decorated_definition"
TS_PY_DECORATOR = "decorator"
# `@x.setter`, `@x.getter` and `@x.deleter` add an accessor to the property
# `x`; the decorated `def` takes the same name and so does the property.
PY_PROPERTY_GETTER = "getter"
PY_PROPERTY_SETTER = "setter"
PY_PROPERTY_DELETER = "deleter"
PY_PROPERTY_ACCESSOR_ATTRS = frozenset(
    {PY_PROPERTY_GETTER, PY_PROPERTY_SETTER, PY_PROPERTY_DELETER}
)
# `@property`, also spelled through the module it lives in (bot review on
# PR #2725).
PY_PROPERTY_DECORATORS = frozenset({"property", "builtins.property"})
TS_PY_KEYWORD_ARGUMENT = "keyword_argument"
TS_PY_DEFAULT_PARAMETER = "default_parameter"
TS_PY_LIST_SPLAT_PATTERN = "list_splat_pattern"
# Where an assignment can write an attribute inside its target: the
# unpacking forms, a starred item and parentheses.
PY_ATTRIBUTE_TARGET_CONTAINERS = PY_UNPACKING_TARGET_TYPES | {
    TS_PY_LIST_SPLAT_PATTERN,
    TS_PY_PARENTHESIZED_EXPRESSION,
}
# The literal sequence values an unpacking assignment pairs its targets with
# by position (`a, b = x, y`, `(a, b) = (x, y)`, `[a, b] = [x, y]`).
PY_UNPACKING_VALUE_TYPES = frozenset({"expression_list", "tuple", "list"})
TS_PY_DICTIONARY_SPLAT_PATTERN = "dictionary_splat_pattern"
# Early exits an extracted span may not contain (issue #1535).
TS_PY_BREAK_STATEMENT = "break_statement"
TS_PY_CONTINUE_STATEMENT = "continue_statement"
TS_PY_POSITIONAL_SEPARATOR = "positional_separator"
TS_PY_KEYWORD_SEPARATOR = "keyword_separator"
# A definition's parameter list node, and the splats an argument list can
# carry (`f(*args)`, `f(**opts)`); the `_pattern` forms above are the
# definition-side spellings.
TS_PY_PARAMETERS = "parameters"
TS_PY_LAMBDA_PARAMETERS = "lambda_parameters"
# Scopes nested in a function body, where a parameter's name may be re-bound
# rather than read, and the statements that re-bind a name in place.
# `typing` names a literal-versus-annotation check understands.
PY_TYPING_OPTIONAL = "Optional"
# `Annotated[T, metadata]` (PEP 593), however it is imported: its type is `T`
# and the rest is metadata (issue #2873).
PY_ANNOTATED_NAMES = frozenset(
    {"Annotated", "typing.Annotated", "typing_extensions.Annotated"}
)
# The annotation of an annotated assignment (`v: T = x`), which a function
# body never evaluates (issue #2873).
CAPTURE_PY_ANNOTATION = "annotation"
PY_ANNOTATED_ASSIGNMENT_QUERY = f"(assignment type: (type) @{CAPTURE_PY_ANNOTATION})"
# The first parameter of a method that names the instance or class; a
# signature change keeps it in place and never remaps it.
PY_RECEIVER_NAMES = frozenset({"self", "cls"})
TS_PY_SUBSCRIPT = "subscript"
TS_PY_SLICE = "slice"
# The `subscript` node's index field (`os.environ["K"]` -> the `"K"` string).
TS_PY_FIELD_SUBSCRIPT = "subscript"
TS_PY_AUGMENTED_ASSIGNMENT = "augmented_assignment"
# Walrus operator `(os := value)` -- a `name` field binds the identifier.
TS_PY_NAMED_EXPRESSION = "named_expression"
TS_PY_COMPARISON_OPERATOR = "comparison_operator"
TS_FIELD_OPERATORS = "operators"
TS_PY_IF_STATEMENT = "if_statement"
# `if TYPE_CHECKING:` and `if typing.TYPE_CHECKING:` guard imports that only a
# type checker runs (issue #2685).
PY_TYPE_CHECKING = "TYPE_CHECKING"
TS_PY_TRY_STATEMENT = "try_statement"
TS_PY_GLOBAL_STATEMENT = "global_statement"
# What a source holds when it can hold one: cheaper than a walk to find none.
PY_GLOBAL_BYTES = b"global"
PY_WALRUS_BYTES = b":="
# `del x` and `type X = ...`: both bind (or unbind) the name they hold.
TS_PY_DELETE_STATEMENT = "delete_statement"
TS_PY_TYPE_ALIAS_STATEMENT = "type_alias_statement"
TS_PY_NONLOCAL_STATEMENT = "nonlocal_statement"
# Match statement: arms are exclusive; an UNGUARDED `case _` (empty
# case_pattern) always matches, removing the implicit no-match path.
TS_PY_MATCH_STATEMENT = "match_statement"
# The soft keyword opening one, which a body must hold to have one.
PY_MATCH_KEYWORD = b"match"
TS_PY_CASE_CLAUSE = "case_clause"
TS_PY_CASE_PATTERN = "case_pattern"
TS_PY_FIELD_GUARD = "guard"
FIELD_SUBJECT = "subject"
# A bare name in a case pattern parses as dotted_name with ONE identifier
# and is a CAPTURE (irrefutable); multi-part dotted names are value
# patterns that compare.
TS_PY_DOTTED_NAME = "dotted_name"
# `a | b` case alternatives; the bare `_` alternative is an ANONYMOUS
# node, invisible to named_children.
TS_PY_UNION_PATTERN = "union_pattern"
# `Foo(x=<pattern>)`, `*rest` / `**rest` inside a case pattern.
TS_PY_KEYWORD_PATTERN = "keyword_pattern"
TS_PY_SPLAT_PATTERN = "splat_pattern"
# `import x as y` / `from m import x as y`; the alias is a local binding.
TS_PY_ALIASED_IMPORT = "aliased_import"
TS_PY_WILDCARD_NODE = "_"
TS_PY_WHILE_STATEMENT = "while_statement"
TS_PY_ELIF_CLAUSE = "elif_clause"
TS_PY_ELSE_CLAUSE = "else_clause"
TS_PY_EXCEPT_CLAUSE = "except_clause"
TS_PY_FINALLY_CLAUSE = "finally_clause"
# Statements whose bodies hold further statements: the walk that finds every
# block of a module descends through these and never into an expression.
PY_STATEMENT_CONTAINERS = frozenset(
    {
        TS_PY_BLOCK,
        TS_PY_IF_STATEMENT,
        TS_PY_ELIF_CLAUSE,
        TS_PY_ELSE_CLAUSE,
        TS_PY_TRY_STATEMENT,
        TS_PY_EXCEPT_CLAUSE,
        TS_PY_FINALLY_CLAUSE,
        TS_PY_WITH_STATEMENT,
        TS_PY_FOR_STATEMENT,
        TS_PY_WHILE_STATEMENT,
        TS_PY_MATCH_STATEMENT,
        TS_PY_CASE_CLAUSE,
        TS_PY_FUNCTION_DEFINITION,
        TS_PY_CLASS_DEFINITION,
        TS_PY_DECORATED_DEFINITION,
    }
)
# Module-level statements whose bodies still run at import, where an
# `__all__` update counts (issue #2855).
PY_MODULE_LEVEL_BLOCKS = frozenset(
    {
        TS_PY_IF_STATEMENT,
        TS_PY_ELIF_CLAUSE,
        TS_PY_ELSE_CLAUSE,
        TS_PY_TRY_STATEMENT,
        TS_PY_EXCEPT_CLAUSE,
        TS_PY_FINALLY_CLAUSE,
        TS_PY_WITH_STATEMENT,
        TS_PY_BLOCK,
    }
)
# `typing.overload` and the modules exporting it: a stub it decorates is
# folded into the implementation that follows (issue #2590).
PY_OVERLOAD = "overload"
PY_OVERLOAD_MODULES = frozenset({"typing", "typing_extensions"})
PY_ABC_MODULE = "collections.abc"
TS_PY_CONDITIONAL_EXPRESSION = "conditional_expression"
TS_PY_BOOLEAN_OPERATOR = "boolean_operator"
TS_PY_BINARY_OPERATOR = "binary_operator"
# The shapes of an optional annotation (`Optional[X]`; `X | None` is a
# binary operator over TS_PY_NONE, inside a TS_PY_TYPE wrapper).
TS_PY_GENERIC_TYPE = "generic_type"
TS_PY_TYPE_PARAMETER = "type_parameter"
TS_PY_NOT_OPERATOR = "not_operator"
TS_FIELD_CONDITION = "condition"
TS_FIELD_CONSEQUENCE = "consequence"
TS_FIELD_ARGUMENT = "argument"
TS_PY_UNARY_OPERATOR = "unary_operator"
TS_PY_CONCATENATED_STRING = "concatenated_string"
# Argument values that run no code when evaluated, so `change_signature` may
# reorder a call site made only of them (issue #1533).
TS_PY_TRUE = "true"
TS_PY_FALSE = "false"
TS_PY_ASSERT_STATEMENT = "assert_statement"
TS_PY_IF_CLAUSE = "if_clause"
TS_PY_RAISE_STATEMENT = "raise_statement"
TS_PY_YIELD = "yield"
TS_PY_FROM = "from"
TS_PY_WITH_ITEM = "with_item"
TS_PY_TYPE = "type"
TS_PY_AWAIT = "await"
TS_PY_LIST_SPLAT = "list_splat"
TS_PY_DICTIONARY_SPLAT = "dictionary_splat"
TS_PY_GENERATOR_EXPRESSION = "generator_expression"
TS_PY_SET_COMPREHENSION = "set_comprehension"
TS_PY_DICTIONARY_COMPREHENSION = "dictionary_comprehension"
# The `interpolation` node's value field (`f"{t!r:>8}"` -> `t`).
TS_PY_FIELD_EXPRESSION = "expression"
TS_PY_FORMAT_EXPRESSION = "format_expression"

# The FLOWS_TO walk carries taint through any call it cannot see into, but
# these results reveal nothing of their input's content (a size, a truth
# value, an identity or type, a one-way digest), so taint stops at them
# (issue #2588). Escaping and quoting are deliberately absent: FLOWS_TO
# tracks where a value came from, and an escaped secret written to stdout
# still leaks the secret.
PY_TAINT_CLEARING_CALLS = frozenset(
    {
        "len",
        "bool",
        "id",
        "hash",
        "type",
        "isinstance",
        "issubclass",
        "callable",
        "hasattr",
        "any",
        "all",
        "hashlib.new",
        "hashlib.md5",
        "hashlib.sha1",
        "hashlib.sha224",
        "hashlib.sha256",
        "hashlib.sha384",
        "hashlib.sha512",
        "hashlib.sha3_256",
        "hashlib.sha3_512",
        "hashlib.blake2b",
        "hashlib.blake2s",
        "hashlib.pbkdf2_hmac",
        "hashlib.scrypt",
        "hmac.new",
        "hmac.digest",
        "hmac.compare_digest",
        "secrets.compare_digest",
    }
)
# str predicates and position/count lookups return a bool or an int, so on a
# receiver known to be a string they clear both the receiver's and the
# arguments' taint. On any other object (`client.find(secret)`) the method is
# that object's own, and its result may carry the object's data or the
# argument, so nothing clears.
PY_TAINT_CLEARING_METHODS = frozenset(
    {
        "startswith",
        "endswith",
        "isalnum",
        "isalpha",
        "isascii",
        "isdecimal",
        "isdigit",
        "isidentifier",
        "islower",
        "isnumeric",
        "isprintable",
        "isspace",
        "istitle",
        "isupper",
        "count",
        "find",
        "rfind",
        "index",
        "rindex",
    }
)
# The annotation that makes a parameter or local a string.
PY_TYPE_STR = "str"
# Builtins whose result is always a string, so a name bound to one is a
# string receiver for the lookups above, as long as nothing the call can see
# rebinds the name (keyed by import-normalised name).
PY_STR_RESULT_CALLS = frozenset(
    {
        "str",
        "repr",
        "input",
        "builtins.str",
        "builtins.repr",
        "builtins.input",
    }
)
# str (and bytes) methods that return a str or bytes when their receiver is
# one: `t.strip().lower()` on a string is still a string.
PY_STR_RESULT_METHODS = frozenset(
    {
        "strip",
        "lstrip",
        "rstrip",
        "lower",
        "upper",
        "casefold",
        "title",
        "capitalize",
        "swapcase",
        "replace",
        "removeprefix",
        "removesuffix",
        "format",
        "join",
        "zfill",
        "center",
        "ljust",
        "rjust",
        "encode",
        "decode",
    }
)

PY_OP_AND = "and"
PY_OP_IN = "in"
PY_OP_ADD = "+"
PY_OP_MUL = "*"
PY_EQUALITY_OPERATORS = frozenset({"==", "!="})
# `left <op> right` dispatches to `left.__dunder__`, so the expression's type is
# whatever that method returns -- which an overloaded operator can make a
# different class from either operand (`Factory / Config -> Product`).
PY_BINARY_OPERATOR_DUNDERS: dict[str, str] = {
    "+": "__add__",
    "-": "__sub__",
    "*": "__mul__",
    "/": "__truediv__",
    "//": "__floordiv__",
    "%": "__mod__",
    "@": "__matmul__",
    "**": "__pow__",
    "|": "__or__",
    "&": "__and__",
    "^": "__xor__",
    "<<": "__lshift__",
    ">>": "__rshift__",
}
PY_BUILTIN_GETATTR = "getattr"

# These calls inspect or store a class object. The exception assertions
# below can also take a callable, so only their first argument is a type.
PY_CLASS_VALUE_CALLS = frozenset(
    {
        "isinstance",
        "issubclass",
        "type",
        "super",
        "id",
        "repr",
        "vars",
        "dir",
        "hasattr",
        "getattr",
        "setattr",
        "delattr",
        "typing.cast",
        "typing_extensions.cast",
        "contextlib.suppress",
        "self.assertIsInstance",
        "self.assertNotIsInstance",
    }
)
PY_EXCEPTION_TYPE_CALLS = frozenset(
    {
        "pytest.raises",
        "pytest.warns",
        "self.assertRaises",
        "self.assertRaisesRegex",
        "self.assertWarns",
        "self.assertWarnsRegex",
    }
)
PY_CLASS_ARG_WRAPPERS = frozenset(
    {
        TS_PY_KEYWORD_ARGUMENT,
        TS_PY_TUPLE,
        TS_PY_LIST,
        TS_PY_SET,
        TS_PY_PARENTHESIZED_EXPRESSION,
        TS_PY_CONDITIONAL_EXPRESSION,
        TS_PY_BOOLEAN_OPERATOR,
    }
)
TS_PY_STRING_CONTENT = "string_content"
PY_DUNDER_LEN = "__len__"
# `obj(...)` on an instance runs `type(obj).__call__`.
PY_DUNDER_CALL = "__call__"
# `a < b` calls `a.__lt__(b)`, else the reflection `b.__gt__(a)`.
PY_COMPARISON_DUNDERS: dict[str, tuple[str, str]] = {
    "<": ("__lt__", "__gt__"),
    "<=": ("__le__", "__ge__"),
    ">": ("__gt__", "__lt__"),
    ">=": ("__ge__", "__le__"),
    "==": ("__eq__", "__eq__"),
    "!=": ("__ne__", "__ne__"),
}
PY_UNARY_OPERATOR_DUNDERS: dict[str, str] = {
    "-": "__neg__",
    "+": "__pos__",
    "~": "__invert__",
}
PY_DUNDER_MARK = "__"
# Operands with these characters are not simple attribute/name chains (calls,
# nested subscripts, whitespace), so the operator-dispatch synthesiser skips them.
PY_OPERAND_REJECT_CHARS = "()[]{}\n\t "
# Optional annotation handling: X | None names a single concrete class.
PY_UNION_SEPARATOR = "|"
PY_NONE = "None"
# `-> Self` names the enclosing class, not a class called Self.
PY_ANNOTATION_SELF = "Self"
PY_RECEIVER_ANNOTATIONS = frozenset(
    {PY_ANNOTATION_SELF, "typing.Self", "typing_extensions.Self"}
)
# Homogeneous-container return annotations (`-> list[Widget]`): the container
# spelling is irrelevant downstream, only "iterable of element" survives, in
# the canonical `list[<element>]` marker consumed by loop-variable inference.
PY_ITERABLE_LITERALS = frozenset({TS_PY_LIST, TS_PY_SET, TS_PY_TUPLE})
_PY_CONTAINER_ARGUMENTS = (
    r"(?P<name>list|List|set|Set|frozenset|FrozenSet|tuple|Tuple|deque|Deque|"
    r"Sequence|MutableSequence|Collection|Iterable|Iterator|AbstractSet|MutableSet|"
    r"Generator|AsyncGenerator|AsyncIterator|AsyncIterable)\[(?P<inner>.+)\]$"
)
PY_GENERIC_CONTAINER_PATTERN = r"^(?:typing\.)?" + _PY_CONTAINER_ARGUMENTS
PY_ITERATION_CONTAINER_PATTERN = r"^(?:\w+\.)*" + _PY_CONTAINER_ARGUMENTS
# Where a container named in an annotation has to come from: a project's own
# `Sequence[Widget]` says nothing of what it iterates.
PY_STANDARD_CONTAINER_MODULES = frozenset(
    {"builtins", "collections", PY_ABC_MODULE, "typing", "typing_extensions"}
)
# The operators whose result holds the elements of both operands.
PY_JOINING_DUNDERS = frozenset({"__add__", "__or__", "__xor__"})
PY_TUPLE_CONTAINERS = frozenset({"tuple", "Tuple"})
# Yield type first; Generator[Y, S, R] takes up to three parameters while
# AsyncGenerator[Y, S] takes up to two.
PY_GENERATOR_ARG_LIMITS = {"Generator": 3, "AsyncGenerator": 2}
PY_ELLIPSIS = "..."
PY_OPTIONAL_PATTERN = r"^(?:typing\.)?Optional\[(?P<inner>.+)\]$"
PY_ANNOTATION_ARGS_OPEN = "["
PY_ANNOTATION_ARGS_CLOSE = "]"
# A forward reference is the annotation as a string literal (`"Repo"`).
PY_ANNOTATION_QUOTES = "\"'"
# `type[A]` and `typing.Type[A]` annotate the class `A` itself.
PY_CLASS_OBJECT_TYPES = frozenset({"type", "Type"})
PY_CLASS_OBJECT_QNS = PY_CLASS_OBJECT_TYPES | {
    "builtins.type",
    "typing.Type",
    "typing_extensions.Type",
}
PY_FACTORY_STAR_MODULES = {
    "Type": PY_OVERLOAD_MODULES,
    "Callable": PY_OVERLOAD_MODULES | {PY_ABC_MODULE},
}
PY_TYPEVAR_QNS = frozenset({"typing.TypeVar", "typing_extensions.TypeVar"})
PY_TYPEVAR_BOUND = "bound"
PY_CALLABLE_QNS = frozenset(
    {
        "Callable",
        "typing.Callable",
        "typing_extensions.Callable",
        "collections.abc.Callable",
    }
)
PY_LIST_TYPE_PREFIX = "list["
PY_LIST_TYPE_FORMAT = "list[{element}]"

PY_KEYWORD_SELF = "self"
PY_KEYWORD_CLS = "cls"
# Visibility by naming convention: a leading underscore marks a private
# symbol, while a dunder (__x__) is public API invoked by the runtime.
PY_NAME_UNDERSCORE = "_"
PY_NAME_DUNDER = "__"
# `enum` classes whose subclasses are enums (issue #2583), as a base resolves
# through the module's imports: `from enum import IntFlag as F` and
# `import enum as e; e.Flag` both land here.
PY_ENUM_BASE_QNS: frozenset[str] = frozenset(
    {
        "enum.Enum",
        "enum.IntEnum",
        "enum.StrEnum",
        "enum.Flag",
        "enum.IntFlag",
        "enum.ReprEnum",
        "django.db.models.Choices",
        "django.db.models.TextChoices",
        "django.db.models.IntegerChoices",
        "django.db.models.enums.Choices",
        "django.db.models.enums.TextChoices",
        "django.db.models.enums.IntegerChoices",
    }
)
# Callables whose result is a descriptor or an explicit non-member, so an
# enum body assignment of their call stays a plain attribute. `member()` is
# the opposite wrapper and is deliberately absent. Matched by what the callee
# resolves to through the module's imports, so an alias (`cached_property as
# cp`) still counts and a same-named first-party function does not; a bare
# name the module does not import is a builtin.
PY_ENUM_NON_MEMBER_CALLEES: frozenset[str] = frozenset(
    {
        "builtins.property",
        "builtins.staticmethod",
        "builtins.classmethod",
        "functools.cached_property",
        "enum.nonmember",
        "enum.property",
        "types.DynamicClassAttribute",
    }
)
PY_BUILTINS_MODULE = "builtins"
# typing.Protocol base name and the conventional XxxProtocol class suffix
# used to map a Protocol to its concrete implementer.
PY_PROTOCOL = "Protocol"
PY_METHOD_INIT = "__init__"
DECORATOR_AT = "@"
PY_DUNDER_GET = "__get__"
PROPERTY_DECORATORS: frozenset[str] = frozenset(
    {
        "property",
        "cached_property",
        "DynamicClassAttribute",
        "reify",
        "classproperty",
        "hybrid_property",
        "lazy_property",
        "memoized_property",
        "memoized_attribute",
        "non_memoized_property",
        "ro_memoized_property",
        "ro_non_memoized_property",
    }
)
ABSTRACT_DECORATORS: frozenset[str] = frozenset({"abstractmethod", "abstractproperty"})
# A static method takes no receiver: a first parameter named `self` is explicit.
STATIC_DECORATORS: frozenset[str] = frozenset({"staticmethod"})
# A class method binds `cls` even when called through its class.
CLASSMETHOD_DECORATORS: frozenset[str] = frozenset({"classmethod"})
PY_CLASS_PROPERTY_DECORATORS = frozenset({"classproperty"})
# Methods Python binds to the class without a decorator.
PY_IMPLICIT_CLASS_RECEIVERS: frozenset[str] = frozenset(
    {"__new__", "__init_subclass__", "__class_getitem__"}
)
# contextlib's generator-based context manager factories: a `with` target
# takes the generator's yield type, not the factory's return type (#3340).
PY_CONTEXTLIB_MODULE = "contextlib"
# Where generator annotations live: an aliased annotation base counts only
# when the import map resolves it here (#3340).
PY_GENERATOR_ANNOTATION_MODULES: frozenset[str] = frozenset(
    {"typing", "typing_extensions", PY_ABC_MODULE}
)
CONTEXTMANAGER_DECORATORS: frozenset[str] = frozenset(
    {"contextmanager", "asynccontextmanager"}
)
# The return annotations a contextmanager factory carries, each yielding
# its first type argument.
PY_GENERATOR_ANNOTATIONS: frozenset[str] = frozenset(
    {"Iterator", "Generator", "AsyncIterator", "AsyncGenerator"}
)
# The fully qualified spellings, precomputed once: the decorator and
# yield-type checks rebuilt these sets on every call (#3340).
PY_CONTEXTMANAGER_DECORATOR_QNS: frozenset[str] = frozenset(
    f"{PY_CONTEXTLIB_MODULE}.{name}" for name in CONTEXTMANAGER_DECORATORS
)
PY_GENERATOR_ANNOTATION_QNS: frozenset[str] = frozenset(
    f"{module}.{name}"
    for module in PY_GENERATOR_ANNOTATION_MODULES
    for name in PY_GENERATOR_ANNOTATIONS
)

PY_SELF_PREFIX = "self."

PY_CLASS_REPOSITORY = "Repository"

# The bound receiver is the enclosing class, never what its name resembles:
# `"self".endswith("f")` typed every `self` as an imported `F` (issue #2608).
PY_RECEIVER_PARAM_NAMES: frozenset[str] = frozenset({PY_KEYWORD_SELF, PY_KEYWORD_CLS})
# Shortest class name an untyped parameter's own name may type: `a` or `f` is
# an ordinary variable far more often than an `A` or `F` (issue #2608).
PY_PARAM_NAME_MIN_CLASS_LEN = 3

TYPE_INFERENCE_LIST = "list"
PY_TYPE_BYTES = "bytes"
PY_TYPE_DICT = "dict"
PY_TYPE_SET = "set"
PY_TYPE_TUPLE = "tuple"
PY_TYPE_INT = "int"
PY_TYPE_FLOAT = "float"
TS_PY_INTEGER = "integer"
TS_PY_FLOAT = "float"
TS_PY_NONE = "none"
PY_HARMLESS_SCALAR_TYPES = frozenset(
    {
        TS_PY_INTEGER,
        TS_PY_FLOAT,
        TS_PY_TRUE,
        TS_PY_FALSE,
        TS_PY_NONE,
        TS_PY_STRING,
        TS_PY_CONCATENATED_STRING,
    }
)
PY_HARMLESS_CONTAINER_TYPES = frozenset(
    {TS_PY_LIST, TS_PY_TUPLE, TS_PY_SET, TS_PY_DICTIONARY}
)
PY_LITERAL_BUILTIN_TYPES: dict[str, str] = {
    TS_PY_STRING: PY_TYPE_STR,
    TS_PY_CONCATENATED_STRING: PY_TYPE_STR,
    TS_PY_DICTIONARY: PY_TYPE_DICT,
    TS_PY_DICTIONARY_COMPREHENSION: PY_TYPE_DICT,
    TS_PY_LIST: TYPE_INFERENCE_LIST,
    TS_PY_SET: PY_TYPE_SET,
    TS_PY_SET_COMPREHENSION: PY_TYPE_SET,
    TS_PY_TUPLE: PY_TYPE_TUPLE,
    TS_PY_INTEGER: PY_TYPE_INT,
    TS_PY_FLOAT: PY_TYPE_FLOAT,
}
# A receiver literal written inline (`"-".join`, `[x for x in y].count`) is
# its builtin too, a list comprehension included.
PY_RECEIVER_LITERAL_TYPES: dict[str, str] = {
    **PY_LITERAL_BUILTIN_TYPES,
    TS_PY_LIST_COMPREHENSION: TYPE_INFERENCE_LIST,
}
PY_BUILTIN_VALUE_TYPES = frozenset(PY_LITERAL_BUILTIN_TYPES.values()) | {PY_TYPE_BYTES}
# The operators a builtin answers for any right operand, so the right
# operand's reflected method never runs: `"%s" % obj` is string formatting
# whatever `obj` is, and stays a `str` (Greptile, PR #2912).
PY_BUILTIN_TOTAL_OPERATORS: dict[str, frozenset[str]] = {
    PY_TYPE_STR: frozenset({PY_BINARY_OPERATOR_DUNDERS["%"]}),
    PY_TYPE_BYTES: frozenset({PY_BINARY_OPERATOR_DUNDERS["%"]}),
}


class PyLayoutKey(StrEnum):
    """The fields of the Python layout a run keeps (`python_layout.py`)."""

    PACKAGE = "package"
    NAMED = "named"
    TOPS = "tops"
    ROOTS = "roots"


class PyTypeQuestion(StrEnum):
    """What the inference asks the type of, or the types by name."""

    FUNCTION = "function"
    METHOD = "method"
    FIXTURE = "fixture"
    # The `self.x = ...` writes of a class, or of a whole module.
    ASSIGNED = "assigned"
    # A class's attributes, its bases' too.
    MEMBERS = "members"


# Java type inference and call resolution recurse once per step of a call
# chain and once per nesting level of call arguments; generated code reaches
# hundreds of either. Past this depth a step is left untyped rather than
# letting a RecursionError discard the whole method's variable types.
GUARD_JAVA_INFERENCE_DEPTH = "_java_inference_depth_guard"
JAVA_MAX_INFERENCE_DEPTH = 64
# A Python `__all__` assignment (group 1 is the bracketed body) and one string
# entry in it. Shared by the rename that rewrites the entries, its rollback
# check, and the structural delta that reports entries naming a removed symbol
# (issue #2516), so the three cannot disagree about what an entry is.
PY_DUNDER_ALL_BLOCK_PATTERN = r"__all__\s*(?::[^=]+)?=\s*[\[(]([^\])]*)[\])]"
PY_DUNDER_ALL_ENTRY_PATTERN = r"""(['"])(?P<name>[A-Za-z_]\w*)\1"""
# The module attribute `from module import *` reads, its two list methods a
# module may grow it with, the builtin whose call makes a fresh list, and the
# prefix that keeps a name out of a wildcard import of a module without one.
PY_DUNDER_ALL = "__all__"
PY_LIST_EXTEND = "extend"
PY_LIST_APPEND = "append"
PY_BUILTIN_LIST = "list"
PY_AUG_ASSIGN_ADD = "+="
# Builtins that inspect or copy a sequence without mutating it or returning
# the same mutable list, so calling one on `__all__` keeps it readable (#3580).
PY_READONLY_SEQUENCE_BUILTINS: frozenset[str] = frozenset(
    {
        PY_BUILTIN_LIST,
        PY_TYPE_TUPLE,
        PY_TYPE_SET,
        "frozenset",
        "len",
        "sorted",
        "reversed",
        "iter",
        "enumerate",
        "bool",
        "repr",
        PY_TYPE_STR,
        "any",
        "all",
    }
)
# The list methods that add to a module's declared API, `__all__`, so a name
# they list is exported (issue #2855).
PY_DUNDER_ALL_MUTATORS = frozenset({PY_LIST_APPEND, PY_LIST_EXTEND})
PY_PRIVATE_PREFIX = "_"

PY_BUILTIN_ISINSTANCE = "isinstance"
PY_BUILTIN_ENUMERATE = "enumerate"
PY_BUILTIN_ZIP = "zip"
PY_BUILTIN_NEXT = "next"
PY_BUILTIN_ITER = "iter"
PY_MAPPING_ITEMS = "items"
PY_MAPPING_VALUES = "values"
PY_MAPPING_ANNOTATIONS = frozenset({"dict", "Dict", "Mapping", "MutableMapping"})
PY_INDEXABLE_ANNOTATIONS = frozenset(
    {"list", "List", "Sequence", "MutableSequence", "tuple", "Tuple", "deque", "Deque"}
)
PY_RECEIVER_BUILTINS = frozenset(
    {
        PY_BUILTIN_ISINSTANCE,
        PY_BUILTIN_ENUMERATE,
        PY_BUILTIN_ZIP,
        PY_BUILTIN_NEXT,
        PY_BUILTIN_ITER,
    }
)
PY_CAST_MODULES = frozenset({"typing", "typing_extensions"})
PY_TYPEVAR_FUNCTIONS = frozenset({"typing.TypeVar", "typing_extensions.TypeVar"})
PY_TYPEVAR_BOUND = "bound"
PY_CAST_NAME = "cast"
PY_CAST_FUNCTIONS = frozenset(f"{module}.{PY_CAST_NAME}" for module in PY_CAST_MODULES)

# A forward reference is read as the one expression its string spells
# (parsers/py/forward_refs.py): the strings that can be one, the statements of
# an `expression_statement` that are no expression by themselves, and the two
# names whose brackets hold something else than types.
PY_STRING_LITERAL_TYPES = frozenset({TS_PY_STRING, TS_PY_CONCATENATED_STRING})
PY_NO_EXPRESSION_TYPES = frozenset(
    {
        TS_PY_ASSIGNMENT,
        TS_PY_AUGMENTED_ASSIGNMENT,
        TS_PY_LIST_SPLAT,
        TS_PY_NAMED_EXPRESSION,
        TS_PY_YIELD,
    }
)
PY_LITERAL_TYPE = "Literal"
PY_ANNOTATED_TYPE = "Annotated"

# The Python scope walks (parsers/py/ast_analyzer.py), which the Rust tree
# bridge applies too (native_trees.rules).
# The def, class or module whose body a node sits in directly.
PY_SCOPE_TYPES = frozenset(
    {TS_PY_FUNCTION_DEFINITION, TS_PY_CLASS_DEFINITION, TS_PY_MODULE}
)
# Target shapes that bind plain names, and so are descended into for them:
# `a, (b, c)`, `[a, b]`, `a, *rest`, and a with statement's `as` target,
# which tree-sitter parses as a `tuple` / `list` EXPRESSION, not a pattern.
# An attribute or subscript target (`self.x = ...`, `p[0] = ...`) binds no
# local.
PY_BINDING_PATTERN_TYPES = PY_UNPACKING_TARGET_TYPES | {
    TS_PY_LIST_SPLAT_PATTERN,
    TS_PY_AS_PATTERN_TARGET,
    TS_PY_TUPLE,
    TS_PY_LIST,
}
# Statements whose `left` field is the target they bind.
PY_LEFT_BINDERS = frozenset(
    {TS_PY_ASSIGNMENT, TS_PY_AUGMENTED_ASSIGNMENT, TS_PY_FOR_STATEMENT}
)
# Nodes whose `name` field is the one identifier they bind: a walrus, and a
# def or class, whose NAME is the enclosing body's while its body is not.
PY_NAME_BINDERS = frozenset(
    {TS_PY_NAMED_EXPRESSION, TS_PY_FUNCTION_DEFINITION, TS_PY_CLASS_DEFINITION}
)
PY_IMPORT_TYPES = frozenset({TS_PY_IMPORT_STATEMENT, TS_PY_IMPORT_FROM_STATEMENT})
# A body of its own: what is bound inside it is not the enclosing body's.
PY_NESTED_SCOPE_TYPES = frozenset(
    {TS_PY_FUNCTION_DEFINITION, TS_PY_CLASS_DEFINITION, TS_PY_LAMBDA}
)
PY_DECLARATION_TYPES = frozenset({TS_PY_GLOBAL_STATEMENT, TS_PY_NONLOCAL_STATEMENT})
# A comprehension is a scope of its own; a lambda is one too, but unlike a
# def its calls are the enclosing function's (issue #2666).
PY_COMPREHENSION_TYPES = frozenset(
    {
        TS_PY_LIST_COMPREHENSION,
        TS_PY_SET_COMPREHENSION,
        TS_PY_DICTIONARY_COMPREHENSION,
        TS_PY_GENERATOR_EXPRESSION,
    }
)
# Nodes whose parts may not be evaluated at all: the right operand of
# `and` / `or`, either arm of `a if c else b`, a comprehension's body and
# filters, an `elif` condition and a `case` pattern or guard. A binding
# inside one may never run (#3340).
PY_MAYBE_SKIPPED_TYPES = (
    frozenset(
        {
            TS_PY_BOOLEAN_OPERATOR,
            TS_PY_CONDITIONAL_EXPRESSION,
            TS_PY_ELIF_CLAUSE,
            TS_PY_CASE_CLAUSE,
        }
    )
    | PY_COMPREHENSION_TYPES
)
# Trees whose scope walks stay cached (`ast_analyzer.scope_facts`). A cached
# tree stays alive outside the AST cache's memory cap, so the cache holds a
# few trees, all of whose scopes it keeps, rather than a number of scopes.
PY_SCOPE_CACHE_TREES = 8
# Modules whose `ast` trees stay for call resolution
# (`CallResolver._python_module_ast`), which reads them mostly one file's calls
# at a time. Django's 1,879 held 572 MB together.
PY_MODULE_TREES_KEPT = 64
# Trees whose definition indexes stay cached (`PythonDefinitionIndexes`), for
# the same reason. Lookups cluster by file: indexing code-graph-rag's own tree
# made 12,944 lookups into 1,375 files, and keeping 8 trees answered 83% of
# them from an index (keeping every tree, 89%).
PY_DEFINITION_INDEX_TREES = 8
# The callable-parameter scan (`parsers/utils.py`, and the tree bridge's port
# of it for the interface fingerprint): the scopes that capture an enclosing
# def's parameters, and the ones it never enters.
PY_CALLABLE_CLOSURE_TYPES = frozenset({TS_PY_FUNCTION_DEFINITION, TS_PY_LAMBDA})
PY_CALLABLE_OPAQUE_TYPES = frozenset({TS_PY_CLASS_DEFINITION})
# Parameters whose name sits in their `name` field.
PY_NAMED_PARAMETER_TYPES = frozenset(
    {TS_PY_DEFAULT_PARAMETER, TS_PY_TYPED_DEFAULT_PARAMETER}
)
# A nested def or class: its name binds in the enclosing body, its body is a
# scope of its own.
PY_SCOPE_BOUNDARY_TYPES = frozenset(
    {TS_PY_FUNCTION_DEFINITION, TS_PY_CLASS_DEFINITION, TS_PY_DECORATED_DEFINITION}
)
# Statements whose `left` binds names in a nested function that shadow a
# parameter it would otherwise capture (the callable-parameter scan).
PY_CAPTURE_SHADOW_BINDERS = frozenset({TS_PY_ASSIGNMENT, TS_PY_FOR_STATEMENT})
# The definitions a `decorated_definition` wraps, whose name it binds.
PY_DECORATED_DEFINITION_TYPES = frozenset(
    {TS_PY_FUNCTION_DEFINITION, TS_PY_CLASS_DEFINITION}
)

PYTEST_MODULE = "pytest"
# What a fixture decorator's name resolves to through the module's imports.
PYTEST_FIXTURE_NAMES = frozenset({"pytest.fixture", "pytest_asyncio.fixture"})
# The same on a node's `decorators`, which hold them as they are written.
PYTEST_FIXTURE_DECORATORS = PYTEST_FIXTURE_NAMES | {"fixture"}
PYTEST_CONFTEST = "conftest.py"
PYTEST_AUTOUSE = "autouse"
PYTEST_TEST_PREFIX = "test"
# The `via` of a CALLS edge pytest makes by injecting a fixture, and the
# prefix of a requested fixture's name among a module's unresolved
# references: `fixture:store` waits for a conftest.py, not for any `store`.
PYTEST_INJECTION = "fixture"
PYTEST_WAITING_PREFIX = f"{PYTEST_INJECTION}:"
PYTEST_USEFIXTURES = "pytest.mark.usefixtures"
PYTEST_MODULE_MARKS = "pytestmark"
PYTEST_PARAMETRIZE = "pytest.mark.parametrize"
PYTEST_ARGNAMES = "argnames"
PYTEST_INDIRECT = "indirect"
# `parametrize(argnames, argvalues, indirect)` by position.
PYTEST_ARGNAMES_INDEX = 0
PYTEST_INDIRECT_INDEX = 2

# The nodes `ast` nodes are made from where `ast.parse` makes none
# (parsers/py/grammar_ast.py).
TS_PY_STRING_START = "string_start"
TS_PY_FUTURE_IMPORT_STATEMENT = "future_import_statement"
TS_PY_IMPORT_PREFIX = "import_prefix"
TS_PY_WITH_CLAUSE = "with_clause"
TS_PY_CLASS_PATTERN = "class_pattern"
TS_PY_DICT_PATTERN = "dict_pattern"
PY_FUTURE_MODULE = "__future__"
# How an escape in a string may write a character of `__all__`, in lower case. A
# line end behind a backslash writes none.
PY_DUNDER_ALL_ESCAPES = {
    **dict.fromkeys((r"\x5f", r"\u005f", r"\u0000005f", r"\137", r"\n{low line}"), "_"),
    **dict.fromkeys(
        (r"\x61", r"\u0061", r"\u00000061", r"\141", r"\n{latin small letter a}"),
        "a",
    ),
    **dict.fromkeys(
        (r"\x6c", r"\u006c", r"\u0000006c", r"\154", r"\n{latin small letter l}"),
        "l",
    ),
    **dict.fromkeys(("\\\n", "\\\r\n", "\\\r"), ""),
}
PY_ASSIGNMENT_TYPES = frozenset({TS_PY_ASSIGNMENT, TS_PY_AUGMENTED_ASSIGNMENT})
# What binds each name in it, and what binds the one thing in it.
PY_TARGET_LIST_TYPES = frozenset(
    {
        TS_PY_EXPRESSION_LIST,
        TS_PY_LIST,
        TS_PY_LIST_PATTERN,
        TS_PY_PATTERN_LIST,
        TS_PY_TUPLE,
        TS_PY_TUPLE_PATTERN,
    }
)
PY_TARGET_WRAPPER_TYPES = frozenset(
    {
        TS_PY_AS_PATTERN_TARGET,
        TS_PY_LIST_SPLAT,
        TS_PY_LIST_SPLAT_PATTERN,
        TS_PY_PARENTHESIZED_EXPRESSION,
    }
)
PY_PARAMETER_TYPES = frozenset(
    {
        TS_PY_DEFAULT_PARAMETER,
        TS_PY_TYPED_DEFAULT_PARAMETER,
        TS_PY_TYPED_PARAMETER,
    }
)
PY_PARAMETER_NAME_TYPES = frozenset(
    {
        TS_PY_DICTIONARY_SPLAT_PATTERN,
        TS_PY_IDENTIFIER,
        TS_PY_LIST_SPLAT_PATTERN,
        TS_PY_TUPLE_PATTERN,
    }
)
PY_PATTERN_LIST_TYPES = frozenset(
    {
        TS_PY_CASE_PATTERN,
        TS_PY_LIST_PATTERN,
        TS_PY_TUPLE_PATTERN,
        TS_PY_UNION_PATTERN,
    }
)
