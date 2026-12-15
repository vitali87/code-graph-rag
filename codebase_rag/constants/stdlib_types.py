# Language stdlib entity tables for external-call classification.

# JavaScript built-in types
JS_BUILTIN_TYPES: frozenset[str] = frozenset(
    {
        "Array",
        "Object",
        "String",
        "Number",
        "Date",
        "RegExp",
        "Function",
        "Map",
        "Set",
        "Promise",
        "Error",
        "Boolean",
    }
)

# JavaScript built-in function patterns
# JS/TS runtime global classes usable as `extends` bases with no import.
# A base matching one that resolves to no first-party class is positively
# external (builtin.<Name>), not an unresolvable guess.
JS_GLOBAL_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "Error",
        "TypeError",
        "RangeError",
        "SyntaxError",
        "ReferenceError",
        "EvalError",
        "URIError",
        "AggregateError",
        "Object",
        "Array",
        "Function",
        "Promise",
        "Map",
        "Set",
        "WeakMap",
        "WeakSet",
        "Date",
        "RegExp",
        "ArrayBuffer",
        "SharedArrayBuffer",
        "DataView",
        "EventTarget",
        "Event",
        "HTMLElement",
    }
)

# Platform types a JS/TS receiver may be declared as with no import, none
# of whose methods the project defines: a member call on one never binds a
# first-party method by name (issue #2609). Absence from this list proves
# nothing; an unlisted, unresolved name stays unknown.
JS_TS_GLOBAL_RECEIVER_TYPES: frozenset[str] = (
    JS_BUILTIN_TYPES
    | JS_GLOBAL_CLASS_NAMES
    | frozenset(
        {
            "ReadonlyArray",
            "ReadonlyMap",
            "ReadonlySet",
            "WeakRef",
            "Symbol",
            "BigInt",
            "Iterable",
            "Iterator",
            "IterableIterator",
            "AsyncIterable",
            "AsyncIterator",
            "Generator",
            "AsyncGenerator",
            "PromiseLike",
            "Int8Array",
            "Uint8Array",
            "Uint8ClampedArray",
            "Int16Array",
            "Uint16Array",
            "Int32Array",
            "Uint32Array",
            "Float32Array",
            "Float64Array",
            "BigInt64Array",
            "BigUint64Array",
            "URL",
            "URLSearchParams",
            "Headers",
            "Request",
            "Response",
            "FormData",
            "Blob",
            "File",
            "AbortController",
            "AbortSignal",
            "TextEncoder",
            "TextDecoder",
            "ReadableStream",
            "WritableStream",
            "WebSocket",
            "Worker",
            "Storage",
            "Window",
            "Document",
            "Element",
            "Node",
            "NodeList",
            "Buffer",
        }
    )
)

JS_BUILTIN_PATTERNS: frozenset[str] = frozenset(
    {
        "Object.create",
        "Object.keys",
        "Object.values",
        "Object.entries",
        "Object.assign",
        "Object.freeze",
        "Object.seal",
        "Object.defineProperty",
        "Object.getPrototypeOf",
        "Object.setPrototypeOf",
        "Array.from",
        "Array.of",
        "Array.isArray",
        "parseInt",
        "parseFloat",
        "isNaN",
        "isFinite",
        "encodeURIComponent",
        "decodeURIComponent",
        "setTimeout",
        "clearTimeout",
        "setInterval",
        "clearInterval",
        "console.log",
        "console.error",
        "console.warn",
        "console.info",
        "console.debug",
        "JSON.parse",
        "JSON.stringify",
        "Math.random",
        "Math.floor",
        "Math.ceil",
        "Math.round",
        "Math.abs",
        "Math.max",
        "Math.min",
        "Date.now",
        "Date.parse",
    }
)

# The JS/TS global namespace objects: values, but no call runs on one
# (Greptile review on PR #3312).
JS_GLOBAL_NAMESPACE_NAMES: frozenset[str] = frozenset(
    {"Math", "JSON", "Reflect", "Intl", "Atomics", "globalThis", "console"}
)
# The JS/TS global values a module can name with no declaration or import:
# `export default String;` exports one, and it outlives any edit to the
# module (Greptile review on PR #3312). Types alone (`Iterable`) are none.
JS_GLOBAL_VALUE_NAMES: frozenset[str] = (
    JS_BUILTIN_TYPES
    | JS_GLOBAL_CLASS_NAMES
    | JS_GLOBAL_NAMESPACE_NAMES
    | frozenset(name for name in JS_BUILTIN_PATTERNS if "." not in name)
    | frozenset(
        {
            "Symbol",
            "BigInt",
            "WeakRef",
            "Proxy",
            "encodeURI",
            "decodeURI",
            "queueMicrotask",
            "structuredClone",
            "fetch",
        }
    )
)

JS_METHOD_BIND = "bind"
JS_METHOD_CALL = "call"
JS_METHOD_APPLY = "apply"
JS_SUFFIX_BIND = ".bind"
JS_SUFFIX_CALL = ".call"
JS_SUFFIX_APPLY = ".apply"
JS_FUNCTION_PROTOTYPE_SUFFIXES: dict[str, str] = {
    JS_SUFFIX_BIND: JS_METHOD_BIND,
    JS_SUFFIX_CALL: JS_METHOD_CALL,
    JS_SUFFIX_APPLY: JS_METHOD_APPLY,
}
# `fn.bind(ctx)` / `fn.call(...)` / `fn.apply(...)` all use `fn`; in a value
# position (`onError: handleError.bind(toast)`) the `.bind` resolves to the
# Function.prototype builtin, so `fn` must be referenced separately or it
# reports as dead.
JS_FUNCTION_PROTOTYPE_METHODS = frozenset(
    {JS_METHOD_BIND, JS_METHOD_CALL, JS_METHOD_APPLY}
)

# Python stdlib module attributes that are themselves submodules (not leaf entities).
PY_STDLIB_SUBMODULE_ATTRS: frozenset[tuple[str, str]] = frozenset(
    {("os", "path"), ("collections", "abc")}
)
PY_DUNDER_ALL = "__all__"
PY_SYSCONFIG_STDLIB_KEY = "stdlib"
PY_SYSCONFIG_PLATSTDLIB_KEY = "platstdlib"
PY_SYSCONFIG_PURELIB_KEY = "purelib"
PY_SYSCONFIG_PLATLIB_KEY = "platlib"
PY_SYSCONFIG_DESTSHARED_VAR = "DESTSHARED"
PY_LIB_DYNLOAD_DIR = "lib-dynload"
PY_WINDOWS_DLLS_DIR = "DLLs"
PY_EXT_PYI = ".pyi"
PY_PKG_INIT_PYI = "__init__.pyi"
PY_WILDCARD_IMPORT = "*"
PY_WILDCARD_MAX_DEPTH = 2
PY_MULTIPROCESSING_MOD = "multiprocessing"
PY_MULTIPROCESSING_CONTEXT_FILE = "context.py"
PY_MULTIPROCESSING_CONTEXT_CLASSES = frozenset({"BaseContext", "DefaultContext"})
TOOL_VERSION_FLAG = "--version"
GO_TOOL_NAME = "go"
GO_ENV_GOTOOLCHAIN = "GOTOOLCHAIN"
GO_ENV_GOTOOLCHAIN_LOCAL = "local"

# Lua stdlib module names
LUA_STDLIB_MODULES = frozenset(
    {
        "string",
        "math",
        "table",
        "os",
        "io",
        "debug",
        "package",
        "coroutine",
        "utf8",
        "bit32",
    }
)

# Static Lua 5.1-5.4 stdlib table members so Lua classification never spawns `lua -e`.
LUA_STDLIB_MEMBERS: dict[str, frozenset[str]] = {
    "string": frozenset(
        {
            "byte",
            "char",
            "dump",
            "find",
            "format",
            "gfind",
            "gmatch",
            "gsub",
            "len",
            "lower",
            "match",
            "pack",
            "packsize",
            "rep",
            "reverse",
            "sub",
            "unpack",
            "upper",
        }
    ),
    "math": frozenset(
        {
            "abs",
            "acos",
            "asin",
            "atan",
            "atan2",
            "ceil",
            "cos",
            "cosh",
            "deg",
            "exp",
            "floor",
            "fmod",
            "frexp",
            "huge",
            "ldexp",
            "log",
            "log10",
            "max",
            "maxinteger",
            "min",
            "mininteger",
            "modf",
            "pi",
            "pow",
            "rad",
            "random",
            "randomseed",
            "sin",
            "sinh",
            "sqrt",
            "tan",
            "tanh",
            "tointeger",
            "type",
            "ult",
        }
    ),
    "table": frozenset(
        {
            "concat",
            "insert",
            "maxn",
            "move",
            "pack",
            "remove",
            "sort",
            "unpack",
        }
    ),
    "os": frozenset(
        {
            "clock",
            "date",
            "difftime",
            "execute",
            "exit",
            "getenv",
            "remove",
            "rename",
            "setlocale",
            "time",
            "tmpname",
        }
    ),
    "io": frozenset(
        {
            "close",
            "flush",
            "input",
            "lines",
            "open",
            "output",
            "popen",
            "read",
            "stderr",
            "stdin",
            "stdout",
            "tmpfile",
            "type",
            "write",
        }
    ),
    "debug": frozenset(
        {
            "debug",
            "getfenv",
            "gethook",
            "getinfo",
            "getlocal",
            "getmetatable",
            "getregistry",
            "getupvalue",
            "getuservalue",
            "setfenv",
            "sethook",
            "setlocal",
            "setmetatable",
            "setupvalue",
            "setuservalue",
            "traceback",
            "upvalueid",
            "upvaluejoin",
        }
    ),
    "package": frozenset(
        {
            "config",
            "cpath",
            "loaded",
            "loaders",
            "loadlib",
            "path",
            "preload",
            "searchers",
            "searchpath",
            "seeall",
        }
    ),
    "coroutine": frozenset(
        {
            "close",
            "create",
            "isyieldable",
            "resume",
            "running",
            "status",
            "wrap",
            "yield",
        }
    ),
    "utf8": frozenset(
        {
            "char",
            "charpattern",
            "codepoint",
            "codes",
            "len",
            "offset",
        }
    ),
    "bit32": frozenset(
        {
            "arshift",
            "band",
            "bnot",
            "bor",
            "btest",
            "bxor",
            "extract",
            "lrotate",
            "lshift",
            "replace",
            "rrotate",
            "rshift",
        }
    ),
}

# C++ stdlib namespace and type inference prefixes
CPP_STD_NAMESPACE = "std"
CPP_PREFIX_IS = "is_"
CPP_PREFIX_HAS = "has_"

# C++ stdlib entity names for heuristic detection
CPP_STDLIB_ENTITIES = frozenset(
    {
        "vector",
        "string",
        "map",
        "set",
        "list",
        "deque",
        "unique_ptr",
        "shared_ptr",
        "weak_ptr",
        "thread",
        "mutex",
        "condition_variable",
        "future",
        "promise",
        "sort",
        "find",
        "copy",
        "transform",
        "accumulate",
    }
)

# Java stdlib package prefixes for static stdlib detection
JAVA_STDLIB_PREFIXES = (
    "java.",
    "javax.",
    "jdk.",
    "com.sun.",
    "sun.",
    "org.w3c.",
    "org.xml.",
    "org.ietf.",
    "org.omg.",
    "netscape.",
)

# Java common class names for heuristic detection
JAVA_STDLIB_CLASSES = frozenset(
    {
        "String",
        "Object",
        "Integer",
        "Double",
        "Boolean",
        "ArrayList",
        "HashMap",
        "HashSet",
        "LinkedList",
        "File",
        "URL",
        "Pattern",
        "LocalDateTime",
        "BigDecimal",
    }
)

# Java type inference constants
JAVA_LANG_PREFIX = "java.lang."
JAVA_ARRAY_SUFFIX = "[]"
JAVA_SUFFIX_EXCEPTION = "Exception"
JAVA_SUFFIX_ERROR = "Error"
JAVA_SUFFIX_INTERFACE = "Interface"
JAVA_SUFFIX_BUILDER = "Builder"
JAVA_PRIMITIVE_TYPES = frozenset(
    {
        "int",
        "long",
        "double",
        "float",
        "boolean",
        "char",
        "byte",
        "short",
    }
)
JAVA_WRAPPER_TYPES = frozenset(
    {
        "String",
        "Object",
        "Integer",
        "Long",
        "Double",
        "Boolean",
    }
)

# java.lang types Java code names WITHOUT an import (the implicit java.lang
# import). A bare `extends`/`implements` base matching one that resolves to
# no first-party type is positively external (java.lang.<Name>); mirrors the
# JS global class rule (JS_GLOBAL_CLASS_NAMES -> builtin.<Name>).
JAVA_LANG_CLASS_NAMES = JAVA_WRAPPER_TYPES | frozenset(
    {
        "Byte",
        "Short",
        "Float",
        "Character",
        "Number",
        "Void",
        "Enum",
        "Record",
        "Thread",
        "ThreadLocal",
        "ClassLoader",
        "SecurityManager",
        "StringBuilder",
        "StringBuffer",
        "Throwable",
        "Exception",
        "RuntimeException",
        "Error",
        "IllegalArgumentException",
        "IllegalStateException",
        "UnsupportedOperationException",
        "NullPointerException",
        "IndexOutOfBoundsException",
        "ArrayIndexOutOfBoundsException",
        "StringIndexOutOfBoundsException",
        "ClassCastException",
        "ArithmeticException",
        "NumberFormatException",
        "InterruptedException",
        "CloneNotSupportedException",
        "ReflectiveOperationException",
        "ClassNotFoundException",
        "NoSuchMethodException",
        "NoSuchFieldException",
        "InstantiationException",
        "IllegalAccessException",
        "SecurityException",
        "AssertionError",
        "StackOverflowError",
        "OutOfMemoryError",
        "LinkageError",
        "NoClassDefFoundError",
        "Runnable",
        "Comparable",
        "Iterable",
        "Cloneable",
        "AutoCloseable",
        "CharSequence",
        "Appendable",
        "Readable",
    }
)

# The methods a JDK supertype declares for its subtypes and calls by name
# (`Thread.start()` runs `run()`, `try`-with-resources calls `close()`).
# Java asks no @Override of an implementation, so an unmarked one is known
# by its name alone; the keys are the qualified names the Java pass gives
# these supertypes.
JAVA_STDLIB_CONTRACT_METHODS: dict[str, frozenset[str]] = {
    "java.lang.Runnable": frozenset({"run"}),
    "java.lang.Thread": frozenset({"run"}),
    "java.lang.Comparable": frozenset({"compareTo"}),
    "java.lang.Iterable": frozenset({"iterator"}),
    "java.lang.AutoCloseable": frozenset({"close"}),
    "java.io.Closeable": frozenset({"close"}),
    "java.util.concurrent.Callable": frozenset({"call"}),
}

# C# base class library / framework roots. A qualified name under one of
# these namespaces (`System.Collections.Generic.List`) is external stdlib,
# not first-party code, so stdlib extraction folds the trailing PascalCase
# type into its namespace path.
CSHARP_STDLIB_PREFIXES = (
    "System.",
    "Microsoft.",
    "Windows.",
    "Mono.",
)

# Recognized BCL types. ONLY a name in this set folds into its namespace
# (`System.Collections.Generic.List` -> `System.Collections.Generic`); every
# other PascalCase leaf is kept whole as a namespace, because C# namespaces
# are PascalCase too and a case heuristic would misfold them
# (`Microsoft.Extensions.Logging`).
CSHARP_STDLIB_CLASSES = frozenset(
    {
        # System primitives / core types
        "Object",
        "String",
        "Int32",
        "Int64",
        "Boolean",
        "Double",
        "Decimal",
        "Single",
        "Byte",
        "Char",
        "Guid",
        "DateTime",
        "DateTimeOffset",
        "TimeSpan",
        "Uri",
        "Exception",
        "Nullable",
        "Type",
        "Action",
        "Func",
        "Console",
        # System.Threading.Tasks
        "Task",
        "ValueTask",
        "CancellationToken",
        # System.Collections.Generic
        "List",
        "Dictionary",
        "HashSet",
        "Queue",
        "Stack",
        "SortedList",
        "SortedDictionary",
        "LinkedList",
        "IEnumerable",
        "ICollection",
        "IList",
        "IDictionary",
        "IReadOnlyList",
        "IReadOnlyDictionary",
        "KeyValuePair",
        # System.Linq
        "Enumerable",
        "IQueryable",
        # System interfaces
        "IDisposable",
        "IAsyncDisposable",
        "IComparable",
        "IEquatable",
        # Other ubiquitous BCL types (curated common set; a complete list
        # is unbounded, so the tail stays as full type paths rather than risk
        # a case heuristic that would misfold PascalCase namespaces).
        "Math",
        "MathF",
        "Random",
        "Convert",
        "Environment",
        "Array",
        "Span",
        "Memory",
        "Tuple",
        "Lazy",
        "GC",
        "StringBuilder",
        "StringComparer",
        "Regex",
        "Match",
        "Encoding",
        "File",
        "Directory",
        "Path",
        "Stream",
        "MemoryStream",
        "FileStream",
        "StreamReader",
        "StreamWriter",
        "TextReader",
        "TextWriter",
        "HttpClient",
        "HttpResponseMessage",
        "HttpRequestMessage",
        "JsonSerializer",
        "Thread",
        "Mutex",
        "SemaphoreSlim",
        "Stopwatch",
        "Timer",
        "CultureInfo",
        "IServiceProvider",
        "IServiceCollection",
        "ILogger",
    }
)
