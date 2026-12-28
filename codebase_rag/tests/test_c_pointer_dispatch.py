"""Indirect calls use the stored targets and keep their dispatch sites."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.cpp.pointer_calls import code_digest
from codebase_rag.tests.conftest import (
    force_mtime_after_cache,
    get_relationships,
    run_updater,
)
from evals.cgr_graph import _StatefulIngestor

OPS = {
    "ops.h": """struct file_ops {
    int (*open)(const char *);
    int (*close)(int);
};
typedef int (*handler_fn)(int);
extern const struct file_ops disk_ops, mem_ops;
""",
    "disk.c": """#include "ops.h"
static int disk_open(const char *p) { return p[0]; }
static int disk_close(int fd) { return fd; }
const struct file_ops disk_ops = { .open = disk_open, .close = disk_close };
""",
    "mem.c": """#include "ops.h"
static int mem_open(const char *p) { return p[0]; }
static int mem_close(int fd) { return fd; }
const struct file_ops mem_ops = { mem_open, mem_close };
""",
    "main.c": """#include "ops.h"
static int run_ops(const struct file_ops *ops) {
    int fd = ops->open("x");
    return ops->close(fd);
}
static int apply(handler_fn h, int v) { return h(v); }
static int twice(int x) { return 2*x; }
int main(void) {
    int (*fp)(int) = twice;
    int x = apply(twice, 3);
    return fp(1) + x + run_ops(&disk_ops) + run_ops(&mem_ops) == 248 ? 0 : 1;
}
""",
}

CPP = {
    "dispatch.cpp": """#include <functional>
int bump(int x) { return x+1; }
int twice(int x) { return x*2; }
int identity(int x) { return x; }
using Handler = int (*)(int);
struct Ops { int tag; Handler run; std::function<int(int)> close; };
struct Other { int (*run)(int); };
int dispatch(Ops& ops) { return ops.run(2) + ops.close(3); }
int other(Other *ops) { return (*ops->run)(2); }
int call(int (*handler)(int)) { return (*handler)(3); }
int main() {
    Ops ops{0,bump,{}};
    ops.close = &twice;
    Other alt;
    alt.run = identity;
    int (*fp)(int) = &bump;
    Handler ptr = &twice;
    return dispatch(ops) + other(&alt) + call(identity) + fp(1) + ptr(1) == 18 ? 0 : 1;
}
""",
}


def _index(temp_repo: Path, ingestor: MagicMock, files: dict[str, str]) -> None:
    for name, src in files.items():
        (temp_repo / name).write_text(src, encoding="utf-8")
    run_updater(temp_repo, ingestor)


def _targets(ingestor: MagicMock, caller: str, line: int) -> set[tuple[str, str]]:
    edges = get_relationships(ingestor, cs.RelationshipType.CALLS)
    return {
        (c.args[2][2].split(".", 1)[1], c.kwargs["properties"][cs.KEY_RESOLUTION])
        for c in edges
        if c.args[0][2].endswith(f".{caller}")
        and c.kwargs.get("properties", {}).get(cs.KEY_LINE) == line
    }


def test_dispatch_uses_the_correct_slot_from_both_tables(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, OPS)
    for line, field in ((3, "open"), (4, "close")):
        assert _targets(mock_ingestor, "main.run_ops", line) == {
            (f"{unit}.{unit}_{field}", "heuristic") for unit in ("disk", "mem")
        }
    assert _targets(mock_ingestor, "main.apply", 6) == {("main.twice", "heuristic")}
    assert _targets(mock_ingestor, "main.main", 11) == {
        ("main.twice", "heuristic"),
        ("main.run_ops", "exact"),
    }
    assert _targets(mock_ingestor, "main.main", 10) == {("main.apply", "exact")}


def test_cpp_separates_owners_and_follows_pointer_and_wrapper_assignments(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, CPP)
    assert _targets(mock_ingestor, "dispatch.dispatch", 8) == {
        ("dispatch.bump", "heuristic"),
        ("dispatch.twice", "heuristic"),
    }
    assert _targets(mock_ingestor, "dispatch.other", 9) == {
        ("dispatch.identity", "heuristic")
    }
    assert _targets(mock_ingestor, "dispatch.call", 10) == {
        ("dispatch.identity", "heuristic")
    }
    assert _targets(mock_ingestor, "dispatch.main", 18) == {
        (f"dispatch.{name}", "exact") for name in ("dispatch", "other", "call")
    } | {("dispatch.bump", "heuristic"), ("dispatch.twice", "heuristic")}


def test_range_for_binds_the_item_after_the_range_and_restores_the_outer_pointer(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "range.cpp": """using Hook = void (*)();
struct Hooks { Hook *begin(); Hook *end(); };
Hooks source() { return {}; }
void outer() {}
void inner() {}
void visit() {
    using Factory = Hooks (*)();
    Factory item = source;
    for (auto item : item())
        item();
    Hook cb = outer;
    for (Hook cb = inner; auto h : item())
        cb();
    cb();
}
""",
        },
    )
    for line in (9, 12):
        assert _targets(mock_ingestor, "range.visit", line) == {
            ("range.source", "heuristic")
        }
    assert not _targets(mock_ingestor, "range.visit", 10)
    assert _targets(mock_ingestor, "range.visit", 13) == {("range.inner", "heuristic")}
    assert _targets(mock_ingestor, "range.visit", 14) == {("range.outer", "heuristic")}


def test_callback_forwarding_and_nested_fields_respect_declaration_scope(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "ops.c": """
        typedef int handler(int);
        typedef struct { int id; handler *fire; } Hooks;
        typedef struct { Hooks *hooks; } Container;
        int a(int v) { return v; }
        int b(int v) { return v; }
        int fire(int v) { return v; }
        static Hooks first = {0, a};
        void set(Hooks *h) { h->fire = &b; }
        int send(Container *ctx) { return ctx->hooks->fire(4); }
        int forward(handler *h) { return h(3); }
        int chain(handler *f) { return forward(f); }
        int sample(void) {
            handler *fp;
            fp = &a;
            int v = fp(1);
            { handler *fp = b; v += (*fp)(2); }
            return v + fp(3) + chain(b);
        }
    """
        },
    )
    a, b = ("ops.a", "heuristic"), ("ops.b", "heuristic")
    assert _targets(mock_ingestor, "ops.send", 10) == {a, b}
    assert _targets(mock_ingestor, "ops.forward", 11) == {b}
    assert _targets(mock_ingestor, "ops.sample", 16) == {a}
    assert _targets(mock_ingestor, "ops.sample", 17) == {b}
    assert _targets(mock_ingestor, "ops.sample", 18) == {a, ("ops.chain", "exact")}


@pytest.mark.parametrize("scoped", [False, True])
def test_pointer_stores_survive_cold_updates(tmp_path: Path, scoped: bool) -> None:
    root = tmp_path / "ops"
    root.mkdir()
    for name, src in OPS.items():
        (root / name).write_text(src, encoding="utf-8")
    (root / "unrelated.c").write_text(
        "int unrelated(void) { return 0; }", encoding="utf-8"
    )
    parsers, queries = load_parsers()
    store = _StatefulIngestor()

    def sync(path: Path | None = None) -> set[str]:
        updater = GraphUpdater(
            ingestor=store, repo_path=root, parsers=parsers, queries=queries
        )
        if path is None:
            updater.run(force=True)
        elif scoped:
            updater.reingest([path])
        else:
            if path.exists():
                force_mtime_after_cache(root, path)
            updater.run()
        if path is not None:
            assert root / "unrelated.c" not in {p for p, _lang in updater._parsed_files}
        return {
            str(dst)
            for _, src, kind, _, dst in store.edges
            if src == "ops.main.run_ops" and kind == cs.RelationshipType.CALLS
        }

    mem = {"ops.mem.mem_open", "ops.mem.mem_close"}
    initial = mem | {"ops.disk.disk_open", "ops.disk.disk_close"}
    assert sync() == initial
    caller = root / "main.c"
    caller.write_text(OPS["main.c"] + "// edit\n", encoding="utf-8")
    assert sync(caller) == initial
    disk = root / "disk.c"
    disk.write_text("// moved\n\n" + OPS["disk.c"], encoding="utf-8")
    assert sync(disk) == initial
    disk.write_text(OPS["disk.c"].replace("disk_open", "new_open"), encoding="utf-8")
    assert sync(disk) == mem | {"ops.disk.new_open", "ops.disk.disk_close"}
    disk.unlink()
    assert sync(disk) == mem
    disk.write_text(OPS["disk.c"], encoding="utf-8")
    assert sync(disk) == initial == sync()


def test_designator_resets_position_and_indexed_calls_follow_the_array(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "sample.c": """typedef int (*cb)(int);
typedef struct { int tag; cb first; cb last; } T;
static int f(int i) { return i; }
static int g(int i) { return i; }
T mixed = { .first = f, g };
int a(void) { return mixed.first(0); }
int b(void) { return mixed.last(0); }
cb handlers[] = {f,g};
int table(int i) { return handlers[i](3); }
"""
        },
    )
    f, g = ("sample.f", "heuristic"), ("sample.g", "heuristic")
    assert _targets(mock_ingestor, "sample.a", 6) == {f}
    assert _targets(mock_ingestor, "sample.b", 7) == {g}
    assert _targets(mock_ingestor, "sample.table", 9) == {f, g}


def test_cpp_default_targets_and_callback_pass_agree_on_confidence(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "foo.cpp": """#include <functional>
int some(int i) { return i; }
struct Ops { std::function<int(int)> handler = some; int (*other)(int) = some; };
int run(Ops o) { return o.handler(1) + o.other(2); }
int pass(std::function<int(int)> f) { return f(0); }
int main() { return run(Ops{}) + pass(some) == 3 ? 0 : 1; }
"""
        },
    )
    assert _targets(mock_ingestor, "foo.run", 4) == {("foo.some", "heuristic")}
    assert _targets(mock_ingestor, "foo.pass", 5) == {("foo.some", "heuristic")}
    calls = get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
    assert sum(c.args[2][2].endswith(".foo.some") for c in calls) == 3


def test_user_file_named_like_the_pointer_cache_is_preserved(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    content = '{"source": "tracked"}'
    _index(
        temp_repo,
        mock_ingestor,
        {cs.C_POINTER_FILES_FILENAME: content, "foo.c": "int foo(void) {return 1;}"},
    )
    assert (temp_repo / cs.C_POINTER_FILES_FILENAME).read_text() == content


def test_lambda_init_capture_only_rebinds_the_pointer_inside_the_body(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "capture.cpp": """using Hook = void (*)();
void outer() {}
void inner() {}
void visit() {
    Hook cb = outer;
    auto call = [cb = inner] { cb(); };
    auto param = [](Hook cb) { cb(); };
    auto copy = [cb = cb] { cb(); };
    cb();
}
""",
        },
    )
    assert _targets(mock_ingestor, "capture.lambda_5_16", 6) == {
        ("capture.inner", "heuristic")
    }
    assert not _targets(mock_ingestor, "capture.lambda_6_17", 7)
    for caller, line in (("lambda_7_16", 8), ("visit", 9)):
        assert _targets(mock_ingestor, f"capture.{caller}", line) == {
            ("capture.outer", "heuristic")
        }
    for line in (6, 7, 8):
        assert not _targets(mock_ingestor, "capture.visit", line)


@pytest.mark.parametrize(
    ("before", "after", "same"),
    [
        (b"f();\n", b"// why\n\n  f();\r\n", True),
        (b"f();\n", b"g();\n", False),
        (b"/* a\n// b */\nf();\n", b"/* a\n// b\nf();\n", False),
        (b"// a\nf();\n", b"// a \\\nf();\n", False),
    ],
    ids=["comment-lines", "code", "comment-end", "comment-goes-on"],
)
def test_a_code_digest_ignores_only_comment_lines(
    before: bytes, after: bytes, same: bool
) -> None:
    assert (code_digest(before) == code_digest(after)) is same


def test_a_call_through_a_pointer_hands_on_its_callbacks(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """static void handler(void) {}
static void invoke(void (*cb)(void)) { cb(); }
void start(void) {
    void (*run)(void (*)(void)) = invoke;
    run(handler);
}
"""
    _index(temp_repo, mock_ingestor, {"one.c": source, "two.cpp": source})
    for unit in ("one", "two"):
        assert _targets(mock_ingestor, f"{unit}.invoke", 2) == {
            (f"{unit}.handler", "heuristic")
        }
        kinds = (cs.RelationshipType.CALLS, cs.RelationshipType.REFERENCES)
        assert any(
            edge.args[0][2].endswith(f".{unit}.start")
            and edge.args[2][2].endswith(f".{unit}.handler")
            for kind in kinds
            for edge in get_relationships(mock_ingestor, kind)
        )


def test_a_statement_header_declares_for_its_own_branches(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "header.cpp": """int good(int v) { return v; }
int bad(int v) { return v; }
int choose() {
    int (*fp)(int) = good;
    if (int (*fp)(int) = bad; fp) { fp(1); }
    return fp(2);
}
int empty() { return 0; }
int nothing() { return 0; }
int repeat() {
    int (*fp)() = empty;
    while (int (*fp)() = nothing) { fp(); }
    return fp();
}
"""
        },
    )
    for caller, line, target in (
        ("choose", 5, "bad"),
        ("choose", 6, "good"),
        ("repeat", 12, "nothing"),
        ("repeat", 13, "empty"),
    ):
        assert _targets(mock_ingestor, f"header.{caller}", line) == {
            (f"header.{target}", "heuristic")
        }


def test_only_a_functions_own_variable_is_set_in_source_order(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "order.c": """static void (*hook)(void);
static void early(void) {}
static void late(void) {}
void dispatch(void) { hook(); }
void setup(void) { hook = late; }
void own(void) { void (*fp)(void) = early; fp(); fp = late; }
void kept(void) { static void (*fp)(void) = early; fp(); fp = late; }
"""
        },
    )
    early, late = ("order.early", "heuristic"), ("order.late", "heuristic")
    assert _targets(mock_ingestor, "order.dispatch", 4) == {late}
    assert _targets(mock_ingestor, "order.own", 6) == {early}
    assert _targets(mock_ingestor, "order.kept", 7) == {early, late}


def test_each_overload_receives_its_own_callbacks(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "overload.cpp": """void a() {}
void b() {}
void apply(void (*hook)()) {
    hook();
}
void apply(void (*hook)(), int) {
    hook();
}
void run() { apply(a); apply(b, 0); }
"""
        },
    )
    # The argument pass links a callback to the first overload whatever the
    # call, exactly; what the pointer itself holds is the inferred half.
    for caller, line, target in (("apply", 4, "a"), ("apply@6", 7, "b")):
        assert {
            found
            for found, how in _targets(mock_ingestor, f"overload.{caller}", line)
            if how == cs.EdgeResolution.HEURISTIC
        } == {f"overload.{target}"}


def test_records_of_one_name_keep_their_own_targets(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "ops.h": """int one(); int two(); int three(); int four();
namespace first { struct Ops { int (*run)(); }; }
namespace second { struct Ops { int (*run)(); }; int call(Ops &ops); }
struct Pool { struct Ops { int (*run)(); }; int call(); };
""",
            "ops.cpp": """#include "ops.h"
int one() { return 1; }
int two() { return 2; }
int three() { return 3; }
int four() { return 4; }
namespace first {
int call() { Ops ops = {one}; return ops.run(); }
}
first::Ops ready{two};
int written() { return ready.run(); }
int second::call(Ops &ops) { ops.run = three; return ops.run(); }
int Pool::call() { Ops ops = {four}; return ops.run(); }
""",
        },
    )
    for caller, line, targets in (
        ("ops.first.call", 7, {"one", "two"}),
        ("ops.written", 10, {"one", "two"}),
        ("ops.second.call", 11, {"three"}),
        ("Pool.call", 12, {"four"}),
    ):
        assert _targets(mock_ingestor, caller, line) == {
            (f"ops.{target}", "heuristic") for target in targets
        }, caller


@pytest.mark.parametrize("shared", [True, False], ids=["field", "variable"])
def test_a_crowded_pointer_links_nothing(
    temp_repo: Path, mock_ingestor: MagicMock, shared: bool
) -> None:
    # Every store times every call would be 160,000 edges from 20 kB.
    count = 400
    handlers = [f"static void h{n}(void) {{}}" for n in range(count)]
    place = "ops.run" if shared else "run"
    declared = "" if shared else "void (*run)(void) = h0;"
    body = [f"{place} = h{n}; {place}();" for n in range(count)]
    _index(
        temp_repo,
        mock_ingestor,
        {
            "crowd.c": "\n".join(
                [
                    "struct Ops { void (*run)(void); };",
                    "static struct Ops ops;",
                    *handlers,
                    f"void drive(void) {{ {declared}",
                    *body,
                    "}",
                    "static void quiet(void) {}",
                    "void calm(void) { void (*fp)(void) = quiet; fp(); }",
                ]
            )
        },
    )
    calls = get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
    assert {edge.args[2][2].rsplit(".", 1)[1] for edge in calls} == {"quiet"}
