"""Lexical markers for the JS/TS view of single-file components."""

import re

MASK = bytes(c if c in b"\r\n" else ord(" ") for c in range(256))
SEPARATOR = ord(";")
MARKER = re.compile(rb"[<{]")
TAG = re.compile(rb"<(/?)([a-zA-Z][\w.:-]*)")
ATTRIBUTE = re.compile(rb"""[^\s/>="'{}]+""")
UNQUOTED_VALUE = re.compile(rb"[^\s>]+")
SPACE = re.compile(rb"\s*")
COMMENT = b"<!--"
COMMENT_END = b"-->"
SELF_CLOSE = b"/>"
CLOSE = b">"
EQUALS = b"="
QUOTE = re.compile(rb"""['"]""")
BRACE = b"{"
END_BRACE = b"}"
NEWLINES = b"\r\n"
VUE_OPEN = b"{{"
VUE_CLOSE = b"}}"
EXPRESSION_TOKEN = re.compile(rb"""[{}()\[\]'"`]|//|/\*|/""")
OPENERS = b"{(["
BRACKETS = frozenset({b"{", b"}", b"(", b")", b"[", b"]"})
BACKTICK = b"`"
SLASH = b"/"
LINE_END = re.compile(rb"[\r\n]")
# A regular expression up to its closing slash; a class may hold a bare one.
REGEX = re.compile(rb"/(?:\\[^\r\n]|\[(?:\\[^\r\n]|[^\]\\\r\n])*\]|[^/\\\[\r\n])+/")
# A slash after one of these starts a regular expression; after a value it
# divides, and after `<` it closes a tag of the markup in an expression.
BEFORE_REGEX = re.compile(
    rb"(?:^|[({\[,;:=!&|?+*%~^-]|=>|\b(?:return|typeof|case|in|of|void|delete|await|yield))\s*\Z"
)
BEFORE_REGEX_BYTES = 32
ESCAPE = b"\\"
LINE_COMMENT = b"//"
BLOCK_COMMENT = b"/*"
BLOCK_END = b"*/"
SCRIPT = b"script"
STYLE = b"style"
TEMPLATE = b"template"
RAW_CLOSE = {
    SCRIPT: re.compile(rb"</script\s*>", re.I),
    STYLE: re.compile(rb"</style\s*>", re.I),
}
SOURCE = b"src"
LANGUAGE = b"lang"
TYPE = b"type"
SCRIPT_LANGUAGES = frozenset(
    {b"", b"js", b"javascript", b"jsx", b"ts", b"typescript", b"tsx"}
)
SCRIPT_TYPES = frozenset(
    {b"", b"module", b"text/javascript", b"application/javascript", b"text/typescript"}
)
VUE_DIRECTIVE_PREFIXES = (b":", b"@", b"v-")
SVELTE_CONTROL = re.compile(
    rb"(?:#(?:each|if|await|key)|:else\s+if|@(?:html|debug|const))\s+"
)
SVELTE_BLOCK_MARKERS = b"#:/@"
SVELTE_EACH = b"#each"
SVELTE_AWAIT = b"#await"
# What follows is a binding, not code of the expression before it.
SVELTE_AWAIT_BINDING = re.compile(rb"\s(?:then|catch)(?=\s|\Z)")
SVELTE_EACH_BINDING = re.compile(rb"\sas\s")
SVELTE_EACH_KEY = re.compile(rb"\((\s*)\)\s*\Z")
# An object, function or class is a value only inside an expression: on its
# own the first is a block and the others are declarations.
STATEMENT_START = re.compile(rb"\s*(?:\{|(?:async\s+)?function\b|class\b)")
OPERATOR = ord("!")
FRONTMATTER = re.compile(rb"(?m)^---[ \t]*\r?$")
FRONTMATTER_OPEN = re.compile(rb"(?:\xef\xbb\xbf)?---[ \t]*\r?(?=\n)")
COMPONENT_TAG = re.compile(rb"[A-Z][\w$]*")

VUE_FOR = b"v-for"
VUE_SLOT = b"v-slot"
VUE_LOOP_SOURCE = re.compile(rb"\s+(?:in|of)\s+")
