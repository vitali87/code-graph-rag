"""C identifiers which the C++ grammar reads as keywords in .h files (#2696)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers


def _index(
    root: Path, files: dict[str, str], *, evict: bool = False
) -> set[tuple[str, str]]:
    parsers, queries = load_parsers()
    if not {cs.SupportedLanguage.C, cs.SupportedLanguage.CPP} <= parsers.keys():
        pytest.skip("C and C++ parsers required")
    for name, body in files.items():
        (root / name).write_text(body, encoding="utf-8")
    store = MagicMock()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    )
    if evict:
        updater.ast_cache.max_entries = 1
    updater.run()
    return {
        (call.args[0][2], call.args[2][2])
        for call in store.ensure_relationship_batch.call_args_list
        if call.args[1] == cs.RelationshipType.CALLS
    }


@pytest.mark.parametrize("keyword", ["new", "delete", "requires"])
@pytest.mark.parametrize("evict", [False, True])
def test_header_calls_survive_keyword_arguments(
    tmp_path: Path, keyword: str, evict: bool
) -> None:
    calls = _index(
        tmp_path,
        {
            "list.h": f"""
struct list_head {{ struct list_head *next; }};
static inline void __list_add(struct list_head *item, struct list_head *head) {{
    item->next = head->next;
    head->next = item;
}}
static inline void list_add(struct list_head *{keyword}, struct list_head *head) {{
    __list_add({keyword}, head);
}}
""",
            "main.c": """
#include "list.h"
int main(void) { struct list_head item, head = {0}; list_add(&item, &head); }
""",
            "z.h": """
namespace nodes {
struct Node {};
inline Node *create() { return new Node(); }
inline void drop() { auto *node = create(); delete node; }
}
""",
        },
        evict=evict,
    )
    assert ("proj.main.main", "proj.list.list_add") in calls
    assert ("proj.list.list_add", "proj.list.__list_add") in calls
    assert any(
        caller.endswith(".drop") and target.endswith(".create")
        for caller, target in calls
    )


def test_pointer_local_keeps_all_four_calls(tmp_path: Path) -> None:
    calls = _index(
        tmp_path,
        {
            "stack.h": """
struct node { struct node *next; };
static struct node *node_alloc(int v) { return 0; }
static void node_init(struct node *n) {}
static void trace_push(int v) {}
static struct node *node_commit(struct node *n) { return n; }
static inline struct node *push(struct node *head, int v) {
    struct node *new = node_alloc(v);
    if (!new) return head;
    node_init(new);
    new->next = head;
    trace_push(v);
    return node_commit(new);
}
"""
        },
    )
    assert {target for caller, target in calls if caller == "proj.stack.push"} == {
        f"proj.stack.{name}"
        for name in ("node_alloc", "node_init", "trace_push", "node_commit")
    }


def test_single_argument_can_look_like_a_valid_cpp_declaration(tmp_path: Path) -> None:
    calls = _index(
        tmp_path,
        {
            "one.h": """
static void link_node(int value) {}
static void attach(int new) { link_node(new); }
"""
        },
    )
    assert ("proj.one.attach", "proj.one.link_node") in calls


@pytest.mark.parametrize(
    ("filename", "body"),
    [
        ("one.hpp", b"static void attach(int new) { link_node(new); }"),
        ("one.h", b"/* int new; */ static void attach(int n) { link_node(n); }"),
        ("one.h", b'const char *s = "int delete;";'),
        ("one.h", b"void free_node(int *p) { delete(p); }"),
        ("one.h", b"template<class T> T *create() { return new T; }"),
    ],
)
def test_cpp_headers_retain_their_grammar(
    tmp_path: Path, filename: str, body: bytes
) -> None:
    parsers, queries = load_parsers()
    if not {cs.SupportedLanguage.C, cs.SupportedLanguage.CPP} <= parsers.keys():
        pytest.skip("C and C++ parsers required")
    updater = GraphUpdater(
        ingestor=MagicMock(), repo_path=tmp_path, parsers=parsers, queries=queries
    )
    assert (
        updater._c_header_root(tmp_path / filename, cs.SupportedLanguage.CPP, body)
        is None
    )


def test_c_header_keeps_callback_tracing(tmp_path: Path) -> None:
    # Greptile P1, PR #4207: switching a .h file to the C tree because of a C++
    # keyword declaration must preserve callback tracing in the same header.
    calls = _index(
        tmp_path,
        {
            "cb.h": """
static void target(void) {}
static void invoke(void (*cb)(void)) { cb(); }
static void run(void) { invoke(target); }
static int new;
"""
        },
    )
    assert ("proj.cb.run", "proj.cb.invoke") in calls
    assert ("proj.cb.invoke", "proj.cb.target") in calls


def test_c_shadowed_local_does_not_emit_false_callback_calls(tmp_path: Path) -> None:
    # Greptile P1, PR #4207: enabling C in is_flow_lang must not resolve a
    # local variable or enumerator shadowing a same-named function into a CALLS
    # edge when passed to qsort or a callback-invoking function.
    calls = _index(
        tmp_path,
        {
            "local.c": """
static int cmp(const void *a, const void *b) { return 0; }
static void invoke(int (*cb)(const void *, const void *)) { cb(0, 0); }
static void invoke_shadowed(int (*cb)(const void *, const void *)) { cb(0, 0); }
void shadowed(int *xs, int n) {
    int (*cmp)(const void *, const void *) = 0;
    qsort(xs, n, sizeof *xs, cmp);
    invoke_shadowed(cmp);
}
void inner(int *xs, int n) {
    if (n) {
        int (*cmp)(const void *, const void *) = 0;
        qsort(xs, n, sizeof *xs, cmp);
        invoke_shadowed(cmp);
    }
}
void outside(int *xs, int n) {
    if (n) {
        int (*cmp)(const void *, const void *) = 0;
        (void)cmp;
    }
    invoke(cmp);
}
"""
        },
    )
    assert ("proj.local.shadowed", "proj.local.cmp") not in calls
    assert ("proj.local.inner", "proj.local.cmp") not in calls
    assert ("proj.local.invoke_shadowed", "proj.local.cmp") not in calls
    assert ("proj.local.invoke", "proj.local.cmp") in calls


def test_c_local_function_prototype_preserves_callback_edge(tmp_path: Path) -> None:
    # Greptile P1, PR #4207: a block-scope function prototype (`void target(void);`)
    # declares a function, not a local object, so passing `target` to a callback
    # invoker must keep the `invoke -> target` edge while a local function pointer
    # variable of the same name still shadows it.
    calls = _index(
        tmp_path,
        {
            "proto.c": """
void target(void) {}
static void invoke(void (*cb)(void)) { cb(); }
static void invoke_inner(void (*cb)(void)) { cb(); }
void run(void) {
    void target(void);
    invoke(target);
}
void nested_proto(void) {
    int target = 0;
    (void)target;
    {
        void target(void);
        invoke_inner(target);
    }
}
"""
        },
    )
    assert ("proj.proto.invoke", "proj.proto.target") in calls
    assert ("proj.proto.invoke_inner", "proj.proto.target") in calls


def test_c_shadowed_callback_parameter_does_not_add_false_call(tmp_path: Path) -> None:
    # Greptile P1, PR #4207: calling a block-local shadowing function pointer
    # inside a C/C++ callback wrapper must not attribute the call to the outer
    # parameter, while unshadowed calls outside the block still resolve.
    calls = _index(
        tmp_path,
        {
            "shadow_param.c": """
static void never(void) {}
static void actual(void) {}
static void real_target(void) {}
static void invoke_shadowed(void (*cb)(void)) {
    {
        void (*cb)(void) = actual;
        cb();
    }
}
static void invoke_after_block(void (*cb)(void)) {
    {
        void (*cb)(void) = actual;
        cb();
    }
    cb();
}
void run(void) {
    invoke_shadowed(never);
    invoke_after_block(real_target);
}
"""
        },
    )
    assert ("proj.shadow_param.invoke_shadowed", "proj.shadow_param.never") not in calls
    assert (
        "proj.shadow_param.invoke_after_block",
        "proj.shadow_param.real_target",
    ) in calls


def test_c_recovered_header_restores_includes_with_c_language(tmp_path: Path) -> None:
    # CodeRabbit Major, PR #4207: unchanged C-recovered .h files must restore
    # their #include imports using the C language returned by ast_cache rather
    # than the default CPP language from _imports_language.
    parsers, queries = load_parsers()
    if not {cs.SupportedLanguage.C, cs.SupportedLanguage.CPP} <= parsers.keys():
        pytest.skip("C and C++ parsers required")
    proj = tmp_path / "proj"
    proj.mkdir()
    dep = proj / "dep.h"
    hdr = proj / "api.h"
    dep.write_text("void helper(void);\n", encoding="utf-8")
    hdr.write_text(
        '#include "dep.h"\nstatic int new;\nstatic void run(void) { helper(); }\n',
        encoding="utf-8",
    )
    updater = GraphUpdater(
        ingestor=MagicMock(), repo_path=proj, parsers=parsers, queries=queries
    )
    dp = updater.factory.definition_processor
    dp.module_qn_to_file_path["proj.dep"] = dep
    dp.module_qn_to_file_path["proj.api"] = hdr
    assert updater._restore_module_imports("proj.api", hdr) is True
    assert updater.factory.import_processor.import_mapping.get("proj.api")

    # Also verify _project_index_import_state restores from the peeked C entry.
    updater.factory.import_processor.import_mapping.clear()
    updater._is_full_build = False
    detached = updater._project_index_import_state(
        {"proj.dep": "dep.h", "proj.api": "api.h"}
    )
    assert detached.import_mapping.get("proj.api")


def test_cpp_for_range_loop_callback_shadowing(tmp_path: Path) -> None:
    # Greptile P1, PR #4207: in `for (auto cb : cb()) {}`, the range expression
    # calls the outer parameter while the loop variable only shadows `cb` inside
    # the loop body (and a C++20 init-statement still shadows the range expr).
    calls = _index(
        tmp_path,
        {
            "range.cpp": """
struct Seq { int *begin(); int *end(); };
struct Fn { void operator()() const; };
struct FnSeq { Fn *begin(); Fn *end(); };
static Seq make_range() { return {}; }
static Seq never_range() { return {}; }
static void never_body() {}
static void wrapper_range(Seq (*cb)()) {
    for (auto cb : cb()) {
        (void)cb;
    }
}
static void wrapper_body_only(void (*cb)(), FnSeq items) {
    for (auto cb : items) {
        cb();
    }
}
static void wrapper_init_shadow(Seq (*cb)()) {
    for (auto cb = make_range; auto x : cb()) {
        (void)x;
    }
}
void run(FnSeq items) {
    wrapper_range(make_range);
    wrapper_body_only(never_body, items);
    wrapper_init_shadow(never_range);
}
"""
        },
    )
    assert ("proj.range.wrapper_range", "proj.range.make_range") in calls
    assert ("proj.range.wrapper_body_only", "proj.range.never_body") not in calls
    assert ("proj.range.wrapper_init_shadow", "proj.range.never_range") not in calls


def test_cpp_lambda_init_capture_callback_shadowing(tmp_path: Path) -> None:
    # CodeRabbit Minor, PR #4207: in `[cb = cb()] {}`, the init-capture
    # initializer invokes the enclosing parameter while the capture name only
    # shadows `cb` inside the lambda body.
    calls = _index(
        tmp_path,
        {
            "capture.cpp": """
static int real_target() { return 1; }
static void actual() {}
static void never_target() {}
static void invoke_init_capture(int (*cb)()) {
    auto l = [cb = cb()] { return cb; };
    (void)l;
}
static void invoke_body_shadowed(void (*cb)()) {
    auto l = [cb = actual] { cb(); };
    l();
}
void run() {
    invoke_init_capture(real_target);
    invoke_body_shadowed(never_target);
}
"""
        },
    )
    assert ("proj.capture.invoke_init_capture", "proj.capture.real_target") in calls
    assert (
        "proj.capture.invoke_body_shadowed",
        "proj.capture.never_target",
    ) not in calls
