# C stores functions in function pointers to build callbacks, vtables and ops
# tables (issue #2529). A function used only that way has no call site the
# graph can see, so without a REFERENCES edge from the scope that stores it,
# dead-code reports every callback, allocator hook and dispatch-table entry.


from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_relationships, run_updater

PROJECT = "cfp"


REFERENCES = cs.RelationshipType.REFERENCES


HOOKS_C = (
    "#include <stdlib.h>\n"
    "typedef struct { void *(*alloc)(size_t); void (*release)(void *); } hooks_t;\n"
    "static void *my_alloc(size_t n) { return malloc(n); }\n"
    "static void my_release(void *p) { free(p); }\n"
    "static void *my_alloc2(size_t n) { return malloc(n); }\n"
    "static void my_release2(void *p) { free(p); }\n"
    "static hooks_t positional = { my_alloc, my_release };\n"
    "static hooks_t designated = { .alloc = my_alloc2, .release = my_release2 };\n"
)


def _index(temp_repo: Path, mock_ingestor: MagicMock, files: dict[str, str]) -> None:
    project = temp_repo / PROJECT
    project.mkdir()
    for rel, source in files.items():
        (project / rel).parent.mkdir(parents=True, exist_ok=True)
        (project / rel).write_text(source, encoding="utf-8")
    run_updater(project, mock_ingestor, skip_if_missing="c")


def _edges(mock_ingestor: MagicMock, rel_type: str) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2]) for c in get_relationships(mock_ingestor, rel_type)
    }


def _qn(module: str, name: str) -> str:
    return f"{PROJECT}.{module}.{name}"


def _into(edges: set[tuple[str, str]], target: str) -> set[str]:
    return {source for source, callee in edges if callee == target}


class TestFunctionPointerValuesAreReferenced:
    def test_file_scope_designated_initializer(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(temp_repo, mock_ingestor, {"hooks.c": HOOKS_C})
        refs = _edges(mock_ingestor, REFERENCES)
        module = f"{PROJECT}.hooks"
        assert (module, _qn("hooks", "my_alloc2")) in refs, refs
        assert (module, _qn("hooks", "my_release2")) in refs, refs

    def test_dispatch_table_initializer(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            temp_repo,
            mock_ingestor,
            {
                "table.c": (
                    "static int op_neg(int x) { return -x; }\n"
                    "static int op_abs(int x) { return x < 0 ? -x : x; }\n"
                    "static int op_sq(int x) { return x * x; }\n"
                    "static int (*table[])(int) = { op_neg, &op_abs, (op_sq) };\n"
                )
            },
        )
        refs = _edges(mock_ingestor, REFERENCES)
        module = f"{PROJECT}.table"
        for name in ("op_neg", "op_abs", "op_sq"):
            assert (module, _qn("table", name)) in refs, (name, refs)

    def test_arrow_field_assignment_and_address_of(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            temp_repo,
            mock_ingestor,
            {
                "wire.c": (
                    "typedef struct { void (*on_read)(int); } ops_t;\n"
                    "static void on_read(int fd) { (void)fd; }\n"
                    "static void on_write(int fd) { (void)fd; }\n"
                    "static int on_close(int fd) { return fd; }\n"
                    "void wire(ops_t *ops) {\n"
                    "    int (*closer)(int) = &on_close;\n"
                    "    ops->on_read = &on_read;\n"
                    "    ops->on_read = (void (*)(int))on_write;\n"
                    "    closer(3);\n"
                    "}\n"
                )
            },
        )
        refs = _edges(mock_ingestor, REFERENCES)
        wire = _qn("wire", "wire")
        for name in ("on_read", "on_write", "on_close"):
            assert (wire, _qn("wire", name)) in refs, (name, refs)

    def test_function_passed_as_argument(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            temp_repo,
            mock_ingestor,
            {
                "sig.c": (
                    "#include <signal.h>\n"
                    "#include <stdlib.h>\n"
                    "static int by_value(const void *a, const void *b) { return 0; }\n"
                    "static void on_sigint(int sig) { (void)sig; }\n"
                    "static void on_exit_hook(void) {}\n"
                    "static void each(void (*cb)(void)) { cb(); }\n"
                    "void setup(int *xs, int n) {\n"
                    "    qsort(xs, n, sizeof *xs, by_value);\n"
                    "    signal(SIGINT, on_sigint);\n"
                    "    each(&on_exit_hook);\n"
                    "}\n"
                )
            },
        )
        refs = _edges(mock_ingestor, REFERENCES)
        setup = _qn("sig", "setup")
        for name in ("by_value", "on_sigint", "on_exit_hook"):
            assert (setup, _qn("sig", name)) in refs, (name, refs)

    def test_extern_function_in_other_translation_unit(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # The usual libuv/driver shape: callbacks live in their own source
        # file, declared in a header, and are wired up from another one.
        _index(
            temp_repo,
            mock_ingestor,
            {
                "callbacks.h": "void on_data(int fd);\n",
                "callbacks.c": "void on_data(int fd) { (void)fd; }\n",
                "loop.c": (
                    '#include "callbacks.h"\n'
                    "typedef struct { void (*cb)(int); } watcher_t;\n"
                    "static watcher_t watcher = { on_data };\n"
                ),
            },
        )
        refs = _edges(mock_ingestor, REFERENCES)
        assert (f"{PROJECT}.loop", _qn("callbacks", "on_data")) in refs, refs


class TestNotAFunctionReference:
    def test_local_variable_named_like_function(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # A local shadows only from its declaration to the end of its block:
        # `outside` uses the name after the block closed, so it IS the
        # function there.
        _index(
            temp_repo,
            mock_ingestor,
            {
                "local.c": (
                    "#include <stdlib.h>\n"
                    "static int cmp(const void *a, const void *b) { return 0; }\n"
                    "void shadowed(int *xs, int n) {\n"
                    "    int (*cmp)(const void *, const void *) = 0;\n"
                    "    qsort(xs, n, sizeof *xs, cmp);\n"
                    "}\n"
                    "void inner(int *xs, int n) {\n"
                    "    if (n) {\n"
                    "        int (*cmp)(const void *, const void *) = 0;\n"
                    "        qsort(xs, n, sizeof *xs, cmp);\n"
                    "    }\n"
                    "}\n"
                    "void outside(int *xs, int n) {\n"
                    "    if (n) {\n"
                    "        int (*cmp)(const void *, const void *) = 0;\n"
                    "        (void)cmp;\n"
                    "    }\n"
                    "    qsort(xs, n, sizeof *xs, cmp);\n"
                    "}\n"
                )
            },
        )
        refs = _edges(mock_ingestor, REFERENCES)
        assert _into(refs, _qn("local", "cmp")) == {_qn("local", "outside")}, refs

    def test_static_function_of_other_translation_unit(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # `static` gives a function internal linkage: a same-named function
        # in another source file can never be what this file's name denotes.
        _index(
            temp_repo,
            mock_ingestor,
            {
                "a.c": (
                    "#include <stdlib.h>\n"
                    '#include "util.h"\n'
                    "static int cmp(const void *x, const void *y) { return 0; }\n"
                    "typedef struct { int (*fn)(int); } slot_t;\n"
                    "static slot_t slot = { helper };\n"
                    "void sort(int *xs, int n) { qsort(xs, n, sizeof *xs, cmp); }\n"
                ),
                "b.c": (
                    "static int cmp(const void *x, const void *y) { return 1; }\n"
                    "static int helper(int x) { return -x; }\n"
                ),
                "util.h": "int helper(int x);\n",
                "util.c": "int helper(int x) { return x; }\n",
            },
        )
        refs = _edges(mock_ingestor, REFERENCES)
        assert _into(refs, _qn("a", "cmp")) == {_qn("a", "sort")}, refs
        assert _into(refs, _qn("b", "cmp")) == set(), refs
        assert _into(refs, _qn("util", "helper")) == {f"{PROJECT}.a"}, refs
        assert _into(refs, _qn("b", "helper")) == set(), refs


RETURNS_C = (
    "typedef void (*handler_t)(int);\n"
    "static void handler(int sig) { (void)sig; }\n"
    "static void on_a(int sig) { (void)sig; }\n"
    "static void on_b(int sig) { (void)sig; }\n"
    "static void on_c(int sig) { (void)sig; }\n"
    "static handler_t pick(void) { return handler; }\n"
    "static handler_t pick_addr(void) { return &on_a; }\n"
    "static handler_t pick_either(int f) { return f ? on_b : (handler_t)on_c; }\n"
    "int main(void) {\n"
    "    pick()(1);\n"
    "    pick_addr()(2);\n"
    "    pick_either(0)(3);\n"
    "    return 0;\n"
    "}\n"
)


class TestReturnedFunctionValues:
    def test_returned_callback_is_referenced(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(temp_repo, mock_ingestor, {"ret.c": RETURNS_C})
        refs = _edges(mock_ingestor, REFERENCES)
        assert (_qn("ret", "pick"), _qn("ret", "handler")) in refs, refs
        assert (_qn("ret", "pick_addr"), _qn("ret", "on_a")) in refs, refs
        assert (_qn("ret", "pick_either"), _qn("ret", "on_b")) in refs, refs
        assert (_qn("ret", "pick_either"), _qn("ret", "on_c")) in refs, refs


class TestEnumeratorsAreNotFunctions:
    def test_file_scope_enumerator_is_not_another_files_function(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            temp_repo,
            mock_ingestor,
            {
                "state.c": (
                    "enum state { READY, DONE };\n"
                    "typedef enum { IDLE } mode_t;\n"
                    "static int initial[] = { READY, IDLE };\n"
                    "int current(void) { int s = DONE; return s; }\n"
                ),
                "other.c": (
                    "int READY(void) { return 0; }\n"
                    "int DONE(void) { return 1; }\n"
                    "int IDLE(void) { return 2; }\n"
                ),
            },
        )
        refs = _edges(mock_ingestor, REFERENCES)
        for name in ("READY", "DONE", "IDLE"):
            assert _into(refs, _qn("other", name)) == set(), (name, refs)


class TestHeaderInlineNeedsInclude:
    def test_static_inline_in_an_included_header_is_referenced(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: a header the file includes, directly or through another
        # header, compiles its `static inline` into this file.
        _index(
            temp_repo,
            mock_ingestor,
            {
                "inline.h": "static inline int twice(int x) { return 2 * x; }\n",
                "outer.h": '#include "inline.h"\n',
                "direct.c": (
                    '#include "inline.h"\n'
                    "typedef struct { int (*fn)(int); } slot_t;\n"
                    "static slot_t slot = { twice };\n"
                ),
                "chained.c": (
                    '#include "outer.h"\n'
                    "typedef struct { int (*fn)(int); } slot_t;\n"
                    "static slot_t slot = { twice };\n"
                ),
            },
        )
        refs = _edges(mock_ingestor, REFERENCES)
        assert _into(refs, _qn("inline", "twice")) == {
            f"{PROJECT}.direct",
            f"{PROJECT}.chained",
        }, refs
