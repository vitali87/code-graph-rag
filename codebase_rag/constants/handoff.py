# What the Python engine hands from one stage of an index to the next, written
# out for the Rust rewrite's parity checks (docs/reports/PHASE1_SEAMS.md,
# section 3). Both engines write these files; their format is the contract.

from enum import StrEnum

HANDOFF_HEADER = "# cgr handoff {file} {version}"


class HandoffFile(StrEnum):
    # Hand-off A, written once discovery and change detection are done.
    FILES = "files.txt"
    # Hand-off B, written when the deferred definitions are resolved.
    INDEX = "index.txt"


# The format version each file's first line names. Each engine writes the
# version it implements, and a comparison of two versions fails naming both.
# The project index was at 2 once it held Go's own sections
# (docs/reports/PHASE3_GO.md, section 6), at 3 once it held JS/TS's too
# (docs/reports/PHASE4_JSTS.md, section 7), and is at 4 since it holds
# Python's (docs/reports/PHASE4_PYTHON.md, section 7); the file plan is as
# phase 1 left it.
HANDOFF_FORMAT_VERSIONS: dict[HandoffFile, int] = {
    HandoffFile.FILES: 1,
    HandoffFile.INDEX: 4,
}


# The first field of a line: what its key names.
class HandoffKind(StrEnum):
    FILE = "file"
    REPARSE = "reparse"
    DELETED = "deleted"
    MODULE = "module"
    DEFINITION = "definition"
    SIMPLE_NAME = "simple_name"
    IMPORTS = "imports"
    INHERITS = "inherits"
    # Go's own tables, read where Python keeps them: each module's package
    # clause, each method's signature, each interface's embeds, each
    # implementation pair, each free function's first result and each file's
    # build constraint.
    GO_PACKAGE = "go_package"
    GO_METHOD = "go_method"
    GO_INTERFACE = "go_interface"
    GO_IMPLEMENTS = "go_implements"
    GO_RETURN_TYPE = "go_return_type"
    GO_BUILD = "go_build"
    # JS/TS's own tables, read where Python keeps them: what each module
    # exports under each name, the sources of its `export *` statements in
    # order, its ESM default export, its CommonJS whole-module export, each
    # workspace package's folder, each tsconfig's rules, and each module's
    # folded overload signatures.
    JS_EXPORT = "js_export"
    JS_STAR_EXPORT = "js_star_export"
    JS_DEFAULT_EXPORT = "js_default_export"
    JS_COMMONJS_EXPORT = "js_commonjs_export"
    JS_PACKAGE = "js_package"
    JS_TSCONFIG = "js_tsconfig"
    TS_OVERLOAD = "ts_overload"
    # Python's own tables, read where Python keeps them: the names each
    # module's `__all__` lists, the names it imports in the order it binds
    # them last, each name two imports bind, each import that does not run
    # when the module is loaded, the names imported under an `if` or `try`,
    # what the module's namespace holds once it has run, its folded
    # `@overload` stubs, each class body's method aliases and its members
    # that are no methods, each source root, and each stub that yields to its
    # implementation.
    PY_ALL = "py_all"
    PY_BINDING_ORDER = "py_binding_order"
    PY_REBIND = "py_rebind"
    PY_IMPORT_SCOPE = "py_import_scope"
    PY_CONDITIONAL = "py_conditional"
    PY_RUNTIME = "py_runtime"
    PY_OVERLOAD = "py_overload"
    PY_CLASS_ALIAS = "py_class_alias"
    PY_NON_METHOD = "py_non_method"
    PY_SOURCE_ROOT = "py_source_root"
    PY_STUB = "py_stub"


# Who paired a Go type with an interface: the go/types helper, or the method
# sets' match by name and arity.
class GoPairSource(StrEnum):
    PROVEN = "proven"
    GUESSED = "guessed"


# What a JS/TS module's exported name stands for: one of its own bindings, a
# name another module exports (`export { a } from`), a whole module
# (`export * as ns from`), or a property a CommonJS module destructured from
# another module's object and publishes (`const { a } = require("./b")`).
class JsExportKind(StrEnum):
    LOCAL = "local"
    REEXPORT = "reexport"
    NAMESPACE = "namespace"
    MEMBER = "member"


# What the registry marks a JS/TS definition as, by the name the Rust engine
# hands each mark's definitions under (js_ts_hand_back.py).
class JsTsMark(StrEnum):
    GETTER = "getter"
    SETTER = "setter"
    STATIC = "static"
    ABSTRACT = "abstract"
    OBJECT_MEMBER = "object_member"
    BODY_SCOPED = "body_scoped"


# Why an incremental run re-parses a file: it is new, its bytes changed, or a
# change elsewhere moves what it binds to.
class ReparseReason(StrEnum):
    NEW = "new"
    CHANGED = "changed"
    DEPENDENT = "dependent"


# The keys of a line's JSON value.
HANDOFF_KEY_LANGUAGE = "language"
HANDOFF_KEY_PATH = "path"
HANDOFF_KEY_FILE = "file"
HANDOFF_KEY_PACKAGE = "package"
HANDOFF_KEY_BINDING = "binding"
