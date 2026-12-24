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
QUOTES = b"'\""
BRACE = b"{"
END_BRACE = b"}"
NEWLINES = b"\r\n"
VUE_OPEN = b"{{"
VUE_CLOSE = b"}}"
EXPRESSION_TOKEN = re.compile(rb"""[{}'"`]|//|/\*""")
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
FRONTMATTER = re.compile(rb"(?m)^---[ \t]*\r?$")
FRONTMATTER_OPEN = re.compile(rb"(?:\xef\xbb\xbf)?---[ \t]*\r?(?=\n)")
COMPONENT_TAG = re.compile(rb"[A-Z][\w$]*")

VUE_FOR = b"v-for"
VUE_LOOP_SOURCE = re.compile(rb"\s+(?:in|of)\s+")
